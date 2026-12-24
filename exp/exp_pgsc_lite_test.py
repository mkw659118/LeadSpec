"""Test the locked PGSC-Lite fit and re-score three verified reference models."""
import subprocess
import sys

import numpy as np
import torch

from exp.exp_datp_main_report import aggregate, PAIRS, KEYS
from exp.exp_pgsc_lite import OUT, LITE, sign, rows, save, main, previous, restore, block
from exp.exp_pgsc_report import measure

MODELS = ("TQD","LASC","PGSC",LITE)


def key(r):
    return r["dataset"],int(r["horizon"]),int(r["seed"])


@torch.no_grad()
def predict(job,spec,ref):
    data,net,_ = previous.frozen(job)
    model = restore(job,spec)
    x,s,y,mask = block(data,2400,3000,data.factor)
    if mask.shape!=(601-job[1],job[1]) or not mask.all():
        raise ValueError("Unexpected test coverage")
    t = main.predict(net,x,s,previous.time_grid(2400,len(x),job[1])[1]).double()
    z = model(x,s,t)
    file = previous.OUT/"windows"/ref["predictions"]
    if sign(file)!=ref["sha256"]:
        raise ValueError("Original test predictions changed")
    with np.load(file,allow_pickle=False) as a:
        raw = {k:a[k] for k in ("truth",*MODELS[:-1])}
    np.testing.assert_array_equal(raw["truth"],(y*data.factor).astype("f"))
    np.testing.assert_array_equal(raw["TQD"],(t.numpy()*data.factor).astype("f"))
    raw[LITE] = (z.numpy()*data.factor).astype("f")
    if not np.isfinite(raw[LITE]).all() or raw[LITE].min()<0:
        raise ValueError("Invalid calibrated forecast")
    dest = OUT/"windows"/file.name
    np.savez_compressed(dest,**raw)
    return raw,dest


def summarize(records,leads):
    table,comparisons,profile = [],[],[]
    for ds,h in PAIRS:
        prefix = dict(dataset=ds,horizon=h)
        for level in ("aggregate","direct"):
            matrix = {}
            for model in MODELS:
                subset = [r for r in records if (r["dataset"],r["horizon"],r["level"],r["model"])==
                          (ds,h,level,model)]
                subset.sort(key=lambda r:r["seed"])
                if [r["seed"] for r in subset]!=list(main.SEEDS):
                    raise ValueError("Incomplete paired cohort")
                matrix[model] = v = np.array([[r[k] for k in KEYS] for r in subset])
                table.append(dict(**prefix,level=level,model=model,**dict(zip(KEYS,v.mean(0))),
                                  **{k+"_std":s for k,s in zip(KEYS,v.std(0,ddof=1))}))
                if level=="aggregate":
                    print(ds,h,model,*v.mean(0).round(7),flush=True)
            for ref in MODELS[:-1]:
                old,new = matrix[ref],matrix[LITE]
                d = (old-new)*np.array([1.,1.,-1.])
                pct = 100*(1-new.mean(0)[:2]/old.mean(0)[:2])
                comparisons.append(dict(**prefix,level=level,reference=ref,NMAE_reduction_pct=pct[0],
                    NRMSE_reduction_pct=pct[1],COS_gain=d[:,2].mean(),
                    NMAE_wins=int((d[:,0]>0).sum()),NRMSE_wins=int((d[:,1]>0).sum()),
                    both_error_wins=int((d[:,:2]>0).all(1).sum()),COS_wins=int((d[:,2]>0).sum())))
        for j in range(1,h+1):
            for model in MODELS:
                items = [r for r in leads if (r["dataset"],r["horizon"],r["lead"],r["model"])==(ds,h,j,model)]
                assert len(items)==len(main.SEEDS)
                profile.append(dict(**prefix,lead=j,model=model,**{k:np.mean([r[k] for r in items]) for k in KEYS}))
    save("summary",table)
    save("comparisons",comparisons)
    save("by_lead",profile)


def evaluate(spec,original):
    (OUT/"windows").mkdir(exist_ok=True)
    (OUT/"verified.json").write_text('{"status":"pending"}',encoding="utf8")
    archive = {(*key(r),r["level"],r["model"]):r for r in rows(previous.OUT/"per_seed.csv")}
    records,leads,points,manifest = [],[],[],[]
    for job in main.JOBS:
        ds,h,seed = job
        raw,file = predict(job,spec,original[job])
        ag = {k:aggregate(v) for k,v in raw.items()}
        prefix = dict(dataset=ds,horizon=h,seed=seed)
        manifest.append(dict(**prefix,windows=len(raw["truth"]),targets=len(ag["truth"]),
                             tqd_sha256=original[job]["tqd_sha256"],predictions=file.name,sha256=sign(file)))
        for model in MODELS:
            for level,values in (("aggregate",ag),("direct",raw)):
                score = measure(values["truth"],values[model])
                if model!=LITE:
                    old = archive[(*job,level,model)]
                    np.testing.assert_allclose([float(old[k]) for k in KEYS],list(score.values()),rtol=0.,atol=1.e-12)
                records.append(dict(**prefix,model=model,level=level,**score))
            for j in range(h):
                leads.append(dict(**prefix,lead=j+1,model=model,**measure(raw["truth"][:,j],raw[model][:,j])))
        for t in range(600):
            points.append(dict(**prefix,time=t+2400,**{k:float(v[t]) for k,v in ag.items()}))
    save("manifest",manifest)
    save("predictions",points)
    save("per_seed",records)
    save("lead_per_seed",leads)
    summarize(records,leads)
    subprocess.run([sys.executable,"-B","-X","utf8",str(main.ROOT/"script/verify_pgsc.py"),
                    str(main.DATP.resolve()),"--lite"],check=True)
