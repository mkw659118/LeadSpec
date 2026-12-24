"""Post-hoc diagnostic: same readouts, force the agreement gate to one without refitting."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp import exp_datp_main as main
from exp.exp_datp_main_report import aggregate, PAIRS, KEYS
from exp.exp_pgsc_main import OUT, frozen, locked, restore, rows, time_grid
from exp.exp_pgsc_folds import block
from script.compare_selective_lasc import metrics


@torch.no_grad()
def diagnostic():
    torch.set_num_threads(1)
    choice = locked()
    verified = json.loads((OUT/"verified.json").read_text(encoding="utf8"))
    if verified["status"]!="passed" or verified["selection"]!=main.signature(OUT/"selection.json"):
        raise ValueError("Verify the locked result before running this diagnostic")
    details = []
    for item in rows(OUT/"manifest.csv"):
        ds,h,seed = item["dataset"],int(item["horizon"]),int(item["seed"])
        job = ds,h,seed
        model = restore(job,choice)
        w,net,_ = frozen(job)
        x,s,y,m = block(w,2400,3000,w.factor)
        starts,q = time_grid(2400,len(x),h)
        base = main.predict(net,x,s,q).double()
        out = model(x,s,base,starts,q)
        opened = ((base+out["delta"]).clamp_min(0.).numpy()*w.factor).astype("f")
        path = OUT/"windows"/item["predictions"]
        assert main.signature(path)==item["sha256"] and m.all()
        with np.load(path) as a:
            np.testing.assert_array_equal(a["PGSC"],(out["prediction"].numpy()*w.factor).astype("f"))
            for name,z in (("force_open",opened),("PGSC",a["PGSC"])):
                for mode,op in (("aggregate",aggregate),("direct",np.ravel)):
                    result = metrics(op(a["truth"]),op(z))
                    details.append(dict(dataset=ds,horizon=h,seed=seed,model=name,level=mode,mean_gate=1.
                        if name=="force_open" else float(out["gate"].mean()),**dict(zip(KEYS,result))))
    folder = OUT/"diagnostic"
    folder.mkdir(exist_ok=True)
    with (folder/"gate.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=details[0].keys())
        wr.writeheader()
        wr.writerows(details)
    for ds,h in PAIRS:
        for level in ("aggregate","direct"):
            r = [a for a in details if (a["dataset"],a["horizon"],a["level"])==(ds,h,level)]
            x = np.array([[a[k] for k in KEYS] for a in r]).reshape(10,2,3)
            print(ds,h,level,"mean gate",round(np.mean([a["mean_gate"] for a in r[1::2]]),3),
                  "open",x[:,0].mean(0).round(6),"gated",x[:,1].mean(0).round(6),
                  "wins",(((x[:,0]-x[:,1])*np.array([1,1,-1]))>0).sum(0))


if __name__=="__main__":
    diagnostic()
