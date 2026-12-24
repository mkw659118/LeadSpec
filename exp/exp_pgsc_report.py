"""Paired test from immutable TQD, LASC and PGSC checkpoints."""
import json
import subprocess
import sys

import numpy as np
import torch

from exp import exp_datp_main as main
from exp.exp_datp_main_report import aggregate, KEYS, OURS, PAIRS, reference
from exp.exp_pgsc_folds import OUT, block
from exp.exp_pgsc_main import emit, frozen, restore, rows, sign, time_grid, LOCK
from layers.LASCSingleGate import LASCSingleGate
from script.compare_selective_lasc import metrics

MODELS = ("TQD", "LASC", "PGSC")
TARGETS = 600


def measure(actual, prediction):
    values = metrics(actual, prediction)
    if not np.isfinite(values).all():
        raise ValueError("Invalid test score")
    return dict(zip(KEYS, values))


@torch.no_grad()
def inference(job, choice, source):
    ds,h,seed = job
    w,net,saved = frozen(job)
    model = restore(job,choice)
    x,s,y,mask = block(w,2400,3000,w.factor)
    if mask.shape!=(601-h,h) or not mask.all():
        raise ValueError("Incomplete test grid")
    idx,q = time_grid(2400,len(x),h)
    t = main.predict(net,x,s,q).double()
    result = model(x,s,t,idx,q)
    prev = LASCSingleGate().eval()
    prev.load_state_dict(saved["gate"])
    phase = main.fit_phase(w,ds,2100)
    args,_,_ = main.branches(w,net,phase,"test")
    torch.testing.assert_close(args[0], t, rtol=0.,atol=0.)
    old = prev(*args)["prediction"]
    raw = dict(truth=(y*w.factor).astype("f"), TQD=(t.numpy()*w.factor).astype("f"),
               LASC=(old.numpy()*w.factor).astype("f"), PGSC=(result["prediction"].numpy()*w.factor).astype("f"))
    prior = main.OUT/"windows"/(main.path_for(job).stem+".npz")
    if sign(prior)!=source["predictions_sha256"]:
        raise ValueError("Historical prediction file changed")
    with np.load(prior) as archive:
        for key,origin in (("truth","truth"),("TQD","tqd"),("LASC","single_gate")):
            np.testing.assert_array_equal(raw[key],archive[origin])
    for model_name,arr in raw.items():
        if not np.isfinite(arr).all() or arr.min()<0:
            raise ValueError("Invalid output: "+model_name)
    gate = result["gate"].numpy()
    file = OUT/"windows"/prior.name
    np.savez_compressed(file,**raw,gate=gate,delta=result["delta"].numpy()*w.factor)
    combined = {key:aggregate(arr) for key,arr in raw.items()}
    np.testing.assert_array_equal(combined["truth"],w.values[2400:,0].astype("f"))
    return raw,combined,gate,file


def summarize(records, leads):
    tables,comparisons,by_lead = [],[],[]
    _,history = reference()
    for ds,h in PAIRS:
        mainrow = dict(dataset=ds,horizon=h)
        raw = [r for r in records if r["dataset"]==ds and r["horizon"]==h]
        for level in ("aggregate","direct"):
            groups = {}
            for model in MODELS:
                part = sorted([r for r in raw if r["model"]==model and r["level"]==level], key=lambda r:r["seed"])
                if [r["seed"] for r in part]!=list(main.SEEDS):
                    raise ValueError("Incomplete or unpaired results")
                groups[model] = v = np.array([[r[k] for k in KEYS] for r in part])
                tables.append(dict(**mainrow,level=level,model=model,**dict(zip(KEYS,v.mean(0))),
                                   **{k+"_std":s for k,s in zip(KEYS,v.std(0,ddof=1))}))
                if level=="aggregate":
                    print(ds,h,model,*np.round(v.mean(0),6),flush=True)
            for ref in ("TQD","LASC","DATP-Net"):
                if ref=="DATP-Net" and level=="direct":
                    continue
                a = groups["PGSC"]
                b = groups[ref] if ref in groups else history[ds,h,ref][None,:]
                mean_a, mean_b = a.mean(0),b.mean(0)
                wins = (a-b)*np.array([-1.,-1.,1.])>0
                comparisons.append(dict(**mainrow,level=level,reference=ref,
                    NMAE_reduction_pct=100*(1-mean_a[0]/mean_b[0]),
                    NRMSE_reduction_pct=100*(1-mean_a[1]/mean_b[1]),
                    COS_gain=mean_a[2]-mean_b[2],
                    NMAE_wins=int(wins[:,0].sum()) if ref in groups else "",
                    NRMSE_wins=int(wins[:,1].sum()) if ref in groups else "",
                    COS_wins=int(wins[:,2].sum()) if ref in groups else "",
                    both_error_wins=int(wins[:,:2].all(axis=1).sum()) if ref in groups else ""))
        for lead in range(1,h+1):
            for model in MODELS:
                rr = [r for r in leads if (r["dataset"],r["horizon"],r["lead"],r["model"])==(ds,h,lead,model)]
                assert len(rr)==10
                by_lead.append(dict(**mainrow,lead=lead,model=model,
                                    **{k:np.mean([r[k] for r in rr]) for k in KEYS}))
    emit("summary",tables)
    emit("comparisons",comparisons)
    emit("by_lead",by_lead)


def evaluate(choice,original):
    (OUT/"windows").mkdir(exist_ok=True,parents=True)
    (OUT/"verified.json").write_text('{"status":"pending"}',encoding="utf8")
    prior = {(r["dataset"],int(r["horizon"]),int(r["seed"]),r["model"]):r
             for r in rows(main.OUT/"per_seed.csv")}
    records,leads,points,manifest = [],[],[],[]
    for job in main.JOBS:
        ds,h,seed = job
        common = dict(dataset=ds,horizon=h,seed=seed)
        raw,combined,gate,path = inference(job,choice,original[job])
        for model in MODELS:
            m = measure(combined["truth"],combined[model])
            if model!="PGSC":
                ref = prior[(*job,"TQD" if model=="TQD" else OURS)]
                np.testing.assert_allclose(list(m.values()),[float(ref[k]) for k in KEYS],atol=1.e-12,rtol=0.)
            records.append(dict(**common,model=model,level="aggregate",**m))
            records.append(dict(**common,model=model,level="direct",**measure(raw["truth"],raw[model])))
            for j in range(h):
                leads.append(dict(**common,lead=j+1,model=model,**measure(raw["truth"][:,j],raw[model][:,j])))
        for j in range(TARGETS):
            points.append(dict(**common,time=2400+j,**{k:float(v[j]) for k,v in combined.items()}))
        manifest.append(dict(**common,windows=len(gate),targets=TARGETS,gate_mean=gate.mean(),
                             tqd_sha256=original[job]["sha256"],pgsc_sha256=choice["calibrators"][path.stem+".pt"],
                             predictions=path.name,sha256=sign(path)))
    emit("per_seed",records)
    emit("predictions",points)
    emit("manifest",manifest)
    emit("lead_per_seed",leads)
    summarize(records,leads)
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(main.ROOT/"script/verify_pgsc.py"),
                    str(main.DATP.resolve())],check=True)
