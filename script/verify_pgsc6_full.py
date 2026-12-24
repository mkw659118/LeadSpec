"""Independent rescoring in the original network and water evaluators, no training."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from verify_datp_main import EXPECTED,digest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/pgsc6_full"
SRC = Path(os.environ.get("DATP_ROOT","D:/DATP-Net"))
sys.path.insert(0,str(SRC))
from exp import exp_base,exp_metrics

def rows(stem):
    with (OUT/(stem+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["dataset"],int(r["horizon"]),int(r["seed"])


def verify():
    for rel,sha in EXPECTED.items():
        assert digest(SRC/rel)==sha
    water = ROOT/"exp/exp_metrics_water.py"
    assert digest(water)=="46707123904e578904c31f86f8387aecfc81fb82af5f2c56c3e1cb00fc314bb2"
    spec = importlib.util.spec_from_file_location("water_score",water)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    jobs = rows("checks")
    assert len(jobs)==len(set(map(key,jobs)))==100
    points = rows("per_seed")
    scores = []
    for i,r in enumerate(jobs):
        ds,h,seed = key(r)
        source = OUT/"runs"/("%s_H%d"%(ds,h))/r["windows"]
        assert digest(source)==r["sha256"]
        section = [x for x in points if key(x)==key(r)]
        assert len(section)==len(set((s["condition"],s["variant"]) for s in section))==34
        net = ds in ("abilene","geant")
        cfg = SimpleNamespace(seq_len=96 if net else 360,pred_len=h)
        with np.load(source,allow_pickle=False) as ar:
            y,ix = ar["truth"],ar["indices"]
            if net:
                np.testing.assert_array_equal(ix,np.arange(2400,3001-h))
                name = "Abilene" if ds=="abilene" else "Geant"
                v = np.loadtxt(SRC/"datasets"/name/(name+"_single.csv"),delimiter=",").ravel()
                np.testing.assert_array_equal(y,v[ix[:,None]+np.arange(h)].astype("f"))
            else:
                np.testing.assert_array_equal(ix,236665+np.arange((8760-h)//h)*h)
                assert y.shape==((1094,8) if h==8 else (120,72))
            for rec in section:
                typ = rec["condition"]
                z = ar[("" if typ=="clean" else typ+"_")+rec["variant"]]
                assert np.isfinite(z).all() and z.min()>=0
                if net:
                    yt,pt,t = exp_base.BasicModel.aggregate_series_by_time(SimpleNamespace(config=cfg),y,z,ix-96)
                    np.testing.assert_array_equal(t,np.arange(2400,3000))
                    stats = exp_metrics.ErrorMetrics(yt,pt,cfg,"test")
                else:
                    stats = scorer.ErrorMetrics(y[:,:,None],z[:,:,None],cfg,"test")
                for name in ("NMAE","NRMSE","COS"):
                    scores.append(abs(float(rec[name])-stats[name]))
        if (i+1)%10==0:
            print(i+1,len(scores),max(scores),flush=True)
    assert len(scores)==10200 and np.isfinite(scores).all() and max(scores)<1.e-12
    ref = json.loads((OUT/"baseline_source.json").read_text(encoding="utf8"))
    assert digest(OUT/"baselines.csv")==ref["file_sha256"]
    for name,count in (("main_tables",120),("robustness_tables",48)):
        table = rows(name)
        assert len(table)==count and all('datp' not in r['model'].lower() for r in table)
        for r in table:
            for k in ("NMAE","NRMSE","COS"):
                peers = {float("%.4f"%float(x[k])) for x in table if x["panel"]==r["panel"] and x["dataset"]==r["dataset"]}
                rank = 1+sorted(peers,reverse=k=="COS").index(float("%.4f"%float(r[k])))
                assert int(r[k+"_rank"])==rank
    report = dict(status="pass",scored_jobs=len(jobs),water_fits=len(rows("water_training")),scores=len(scores),
            max_difference=max(scores),network_evaluator=EXPECTED,water_evaluator=digest(water),baseline_source=ref,
            outputs={p.name:digest(p) for p in OUT.glob("*.csv")},
            scripts={str(p.relative_to(ROOT)):digest(p) for p in [ROOT/"layers/PGSCCompact.py",
             ROOT/"layers/TemporalQueryDecoder.py",*sorted((ROOT/"exp").glob("exp_pgsc6*.py")),Path(__file__).resolve()]})
    (OUT/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    verify()
