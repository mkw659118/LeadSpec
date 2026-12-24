"""Controlled reductions of the original PGSC. Use one coefficient matrix, no gate."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from exp import exp_pgsc_lite as lite
from exp import exp_pgsc_main as old
from exp.exp_datp_main_report import aggregate, PAIRS, KEYS
from exp.exp_lasc_fusion import PERIOD
from exp.exp_pgsc_folds import block, cache, load_fold, FOLDS
from exp.exp_pgsc_report import measure
from layers.PGSCCompact import PGSCCompact

main,sign,rows = old.main,old.sign,old.rows
OUT = main.ROOT/"results/pgsc_compact_datp_main"
LOCK = OUT/"selection.json"
MODELS = ("TQD","LASC","PGSC",lite.LITE,"PGSC-9","PGSC-6")


def save(stem, entries):
    path = OUT/(stem+".csv")
    tmp = path.with_suffix(".partial")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        wr = csv.DictWriter(f, fieldnames=entries[0].keys())
        wr.writeheader()
        wr.writerows(entries)
    tmp.replace(path)


def fingerprint():
    return {**old.sources(), **{p.name:sign(p) for p in (Path(__file__),main.ROOT/"layers/PGSCCompact.py",
            main.ROOT/"exp/exp_pgsc_main.py",old.LOCK,main.ROOT/"script/verify_pgsc.py")}}


def key(r):
    return r["dataset"],int(r["horizon"]),int(r["seed"])


@torch.no_grad()
def fit():
    choice = old.locked()
    evidence = {(*key(r),int(r["first_target"])):r["checksum"] for r in rows(old.OUT/"rolling.csv")}
    states = {}
    for job in main.JOBS:
        ds,h,seed = job
        data = main.dataset(ds,h)
        prev = old.restore(job,choice)
        model = PGSCCompact(PERIOD[ds]).eval()
        model.season.fitted.fill_(True)
        estimates = []
        for cut,end in FOLDS:
            if sign(cache(job,cut))!=evidence[(*job,cut)]:
                raise ValueError("Modified rolling cache")
            part = load_fold(job,cut)
            model.season.coef.copy_(part["phase"])
            x,s,y,mask = block(data,cut,end,part["scale"])
            base = part["pred"].double()
            i,q = old.time_grid(cut,len(x),h)
            cues,leads,_ = model.bands(x,s,base,i,q)
            features = torch.cat((cues,cues/leads[:,None]),-1)
            estimates.append(old.fit_gain(features.numpy(),y,base.numpy(),mask))
        # No validation or test-dependent switches. Both compact variants use unit strength.
        states[lite.name(job)] = dict(tqd=sign(main.path_for(job)),phase=prev.season.coef.tolist(),
                                      six=torch.stack(estimates).mean(0).reshape(2,3).tolist(),
                                      nine=prev.readout.mean(0).reshape(3,3).tolist())
    protocol = dict(variants=["PGSC-6: retain the three cues, drop energy ratio and agreement",
                              "PGSC-9: exact single projection of the prior always-open control"],
                    history=96, horizons=main.HORIZONS,seeds=main.SEEDS,split=[2100,300,600],
                    folds=FOLDS,source=fingerprint(),models=states,
                    note="Exploratory controls specified after observing the two-coefficient test. No per-task selection.")
    LOCK.write_text(json.dumps(protocol,indent=2),encoding="utf8")
    print("Frozen",len(states),"six- and nine-coefficient pairs",flush=True)


def restore(spec,job,kind):
    state = spec["models"][lite.name(job)]
    if state["tqd"]!=sign(main.path_for(job)):
        raise ValueError("Frozen TQD changed")
    model = PGSCCompact(PERIOD[job[0]],with_share=kind=="nine").eval()
    model.season.fitted.fill_(True)
    model.season.coef.copy_(torch.tensor(state["phase"],dtype=torch.float64))
    model.coef.copy_(torch.tensor(state[kind],dtype=torch.float64))
    return model


def summarize(records,leads):
    table,compare,profile = [],[],[]
    for ds,h in PAIRS:
        for level in ("aggregate","direct"):
            tag = dict(dataset=ds,horizon=h,level=level)
            values = {}
            for model in MODELS:
                part = [r for r in records if (r["dataset"],r["horizon"],r["level"],r["model"])==(ds,h,level,model)]
                assert [r["seed"] for r in part]==list(main.SEEDS)
                values[model] = v = np.array([[r[k] for k in KEYS] for r in part])
                table.append(dict(**tag,model=model,**dict(zip(KEYS,v.mean(0))),
                                  **{k+"_std":s for k,s in zip(KEYS,v.std(0,ddof=1))}))
                if level=="aggregate":
                    print(ds,h,model,*v.mean(0).round(7),flush=True)
            for model in MODELS[3:]:
                for ref in MODELS[:3]:
                    base,new = values[ref],values[model]
                    win = (base-new)*np.array([1,1,-1])>0
                    rel = 100*(1-new.mean(0)[:2]/base.mean(0)[:2])
                    compare.append(dict(**tag,model=model,reference=ref,NMAE_reduction_pct=rel[0],
                          NRMSE_reduction_pct=rel[1],COS_gain=(new[:,2]-base[:,2]).mean(),
                          NMAE_wins=int(win[:,0].sum()),NRMSE_wins=int(win[:,1].sum()),
                          both_error_wins=int(win[:,:2].all(axis=1).sum()),COS_wins=int(win[:,2].sum())))
        for j in range(1,h+1):
            for model in MODELS:
                a = [r for r in leads if (r["dataset"],r["horizon"],r["model"],r["lead"])==(ds,h,model,j)]
                assert len(a)==10
                profile.append(dict(dataset=ds,horizon=h,lead=j,model=model,
                                    **{k:np.mean([r[k] for r in a]) for k in KEYS}))
    save("summary",table)
    save("comparisons",compare)
    save("by_lead",profile)


@torch.no_grad()
def evaluate():
    spec = json.loads(LOCK.read_text(encoding="utf8"))
    check = json.loads((lite.OUT/"verified.json").read_text(encoding="utf8"))
    if spec["source"]!=fingerprint() or check["status"]!="passed" or check["selection"]!=sign(lite.LOCK):
        raise ValueError("Study or archived reference changed")
    for f,digest in check["files"].items():
        if sign(lite.OUT/f)!=digest:
            raise ValueError("Modified reference: "+f)
    manifest = {key(r):r for r in rows(lite.OUT/"manifest.csv")}
    prior = {(*key(r),r["level"]):r for r in rows(old.OUT/"diagnostic/gate.csv") if r["model"]=="force_open"}
    (OUT/"windows").mkdir(exist_ok=True)
    (OUT/"verified.json").write_text('{"status":"pending"}',encoding="utf8")
    results,leads,points,files = [],[],[],[]
    for job in main.JOBS:
        ds,h,seed = job
        tag = dict(dataset=ds,horizon=h,seed=seed)
        src = lite.OUT/"windows"/manifest[job]["predictions"]
        if sign(src)!=manifest[job]["sha256"]:
            raise ValueError("Modified reference forecasts")
        with np.load(src,allow_pickle=False) as ar:
            raw = {n:ar[n] for n in ("truth",*MODELS[:4])}
        w,net,_ = old.frozen(job)
        x,s,y,mask = block(w,2400,3000,w.factor)
        assert mask.all() and len(mask)==601-h
        i,q = old.time_grid(2400,len(x),h)
        t = main.predict(net,x,s,q).double()
        np.testing.assert_array_equal(raw["TQD"],(t.numpy()*w.factor).astype("f"))
        np.testing.assert_array_equal(raw["truth"],(y*w.factor).astype("f"))
        for kind,label in (("nine","PGSC-9"),("six","PGSC-6")):
            model = restore(spec,job,kind)
            pred = model(x,s,t,i,q)
            raw[label] = (pred.numpy()*w.factor).astype("f")
        dest = OUT/"windows"/src.name
        np.savez_compressed(dest,**raw)
        ag = {k:aggregate(v) for k,v in raw.items()}
        files.append(dict(**tag,predictions=dest.name,sha256=sign(dest),tqd_sha256=manifest[job]["tqd_sha256"],
                          targets=600,windows=len(t)))
        for model in MODELS:
            for mode,a in (("aggregate",ag),("direct",raw)):
                scores = measure(a["truth"],a[model])
                if model=="PGSC-9":
                    exp = prior[(*job,mode)]
                    np.testing.assert_allclose([scores[k] for k in KEYS],[float(exp[k]) for k in KEYS],
                                               atol=1.e-9,rtol=0.)
                results.append(dict(**tag,model=model,level=mode,**scores))
            for j in range(h):
                leads.append(dict(**tag,model=model,lead=j+1,**measure(raw["truth"][:,j],raw[model][:,j])))
        for j in range(600):
            points.append(dict(**tag,time=2400+j,**{k:float(v[j]) for k,v in ag.items()}))
    save("per_seed",results)
    save("predictions",points)
    save("manifest",files)
    save("lead_per_seed",leads)
    summarize(results,leads)
    subprocess.run([sys.executable,"-B","-X","utf8",str(main.ROOT/"script/verify_pgsc.py"),
                    str(main.DATP.resolve()),"--compact"],check=True)


def run(stage,shard="0/1"):
    if shard!="0/1":
        raise ValueError("Use the complete paired cohort")
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    lite.archived()
    lite.locked()
    if stage=="pgsc-compact-fit" or (stage=="pgsc-compact" and not LOCK.exists()):
        fit()
    if stage!="pgsc-compact-fit":
        evaluate()
