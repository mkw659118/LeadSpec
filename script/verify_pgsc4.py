"""Re-evaluate all predictions with original metric functions in a clean process."""
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import importlib.util
import os
import sys
import numpy as np
from verify_datp_main import EXPECTED,digest

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("DATP_ROOT","D:/DATP-Net"))
OUT = ROOT/"results/pgsc4_full"
REF = ROOT/"results/pgsc6_full"
sys.path.insert(0,str(SRC))
from exp import exp_base,exp_metrics


def read(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def verify():
    for rel,val in EXPECTED.items():
        assert digest(SRC/rel)==val
    water_path = ROOT/"exp/exp_metrics_water.py"
    assert digest(water_path)==json.loads((REF/"verification.json").read_text())["water_evaluator"]
    module = importlib.util.spec_from_file_location("water_orig",water_path)
    water = importlib.util.module_from_spec(module)
    module.loader.exec_module(water)
    evidence = json.loads((OUT/"evaluation.json").read_text())
    assert digest(OUT/"fit.json")==evidence["fit"]
    for name,value in evidence["files"].items():
        assert digest(OUT/name)==value
    rows = read("per_seed.csv")
    def tag(r):
        return r["dataset"],int(r["horizon"]),int(r["seed"])
    items = read("manifest.csv")
    assert len(items)==len(set(map(tag,items)))==100 and len(rows)==4400
    err = []
    for j,r in enumerate(items):
        ds,h,seed = tag(r)
        network = ds in ("abilene","geant")
        job = [s for s in rows if tag(s)==tag(r)]
        assert len(set((s["variant"],s["condition"]) for s in job))==len(job)==44
        path = OUT/"windows"/r["file"]
        src = REF/"runs"/("%s_H%d"%(ds,h))/("seed%d.npz"%seed)
        assert digest(path)==r["sha256"] and digest(src)==r["pgsc6_sha256"]
        with np.load(path,allow_pickle=False) as ar,np.load(src,allow_pickle=False) as ref:
            y,idx = ar["truth"],ar["indices"]
            np.testing.assert_array_equal(y,ref["truth"])
            np.testing.assert_array_equal(idx,ref["indices"])
            def forecast(s):
                pre = "" if s["condition"]=="clean" else "block_"
                v = s["variant"]
                return ref[pre+v[2:]] if v.startswith("6_") else ar[pre+v]
            forecasts = np.stack([forecast(s) for s in job],-1)
            assert np.isfinite(forecasts).all() and forecasts.min()>=0
            cfg = SimpleNamespace(seq_len=96 if network else 360,pred_len=h)
            if network:
                assert len(idx)==601-h
                # Channels are independent in the evaluator. Stack to aggregate only once.
                ya,pa,t = exp_base.BasicModel.aggregate_series_by_time(
                    SimpleNamespace(config=cfg),np.broadcast_to(y[:,:,None],forecasts.shape),
                    forecasts,idx-96)
                np.testing.assert_array_equal(t,np.arange(2400,3000))
            else:
                np.testing.assert_array_equal(idx,236665+np.arange((8760-h)//h)*h)
            for i,s in enumerate(job):
                if network:
                    actual = exp_metrics.ErrorMetrics(ya[:,i:i+1],pa[:,i:i+1],cfg,"test")
                else:
                    actual = water.ErrorMetrics(y[:,:,None],forecasts[:,:,i:i+1],cfg,"test")
                for m in ["NMAE","NRMSE","COS"]:
                    err.append(abs(float(s[m])-actual[m]))
        if (j+1)%20==0:
            print(j+1,len(err),max(err),flush=True)
    assert len(err)==13200 and np.isfinite(err).all() and max(err)<1.e-12
    out = dict(status="pass",replicates=len(items),rows=len(rows),metrics=len(err),max_error=max(err),
               scores=digest(OUT/"per_seed.csv"),fit=evidence["fit"],network=EXPECTED,water=digest(water_path))
    (OUT/"verified.json").write_text(json.dumps(out,indent=2),encoding="utf8")


if __name__=="__main__":
    verify()
