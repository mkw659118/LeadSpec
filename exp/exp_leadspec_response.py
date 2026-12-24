"""Explore response functions with validation-only model selection. Reuse frozen TQD outputs."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch

from exp import exp_leadspec_arc as arc
from exp.exp_leadspec_arc_report import save
from exp.exp_pgsc6_variants import fit_readouts
from layers.LeadSpecResponse import TrialCalibration
from modules.LeadSpecARC import assemble
from configs.LeadSpecARCConfig import OUT as RELEASED

old, TASKS, SEEDS = arc.old, arc.TASKS, arc.SEEDS
MET = list(arc.KEYS)
CS = (1, 2, 4, 8, 16)
LAM = (.003, .01, .03, .1, .3)
FAMILIES = ("arc", "local", "dual", "dual_sqrt", "sqrt")
ADDED = ("geometric", "harmonic", "arithmetic", "geo_local")
PLAN = dict(families=FAMILIES, c=CS, ridge=LAM, seeds=SEEDS, tasks=TASKS,
            folds=old.FOLDS, steps=3,
            selection="One c and lambda shared across the four tasks per family and per fixed control. "
            "Minimize mean of validation NMAE and NRMSE ratios to released ARC, with equal "
            "weight for tasks, metrics and seeds. COS is reported separately. No test selection.")
CONFIG = ["family", "fixed", "c", "ridge"]


def stamp(out):
    out.mkdir(parents=True, exist_ok=True)
    p = out/"protocol.json"
    if not p.exists():
        if list(out.iterdir()):
            raise FileExistsError(out)
        old.write_json(p, PLAN)
    if arc.read(p) != json.loads(json.dumps(PLAN)):
        raise ValueError("Changed selection protocol")


    ext = out/"supplement.json"
    addition=dict(reason="Exploratory extension after inspecting validation only: combine lead with horizon "
                         "through three standard means, plus the previous local attenuation on the geometric scale.",
                  families=ADDED, c=CS, ridge=LAM, selection=PLAN["selection"],
                  selection_rule="Among the dynamic responses choose the lowest objective. "
                  "Compare to its matched frozen response, the best fixed response overall, "
                  "independently tuned original ARC fixed and dynamic, and the released rows. "
                  "No test-based ranking to select a configuration.")
    if not ext.exists():
        old.write_json(ext, addition)
    if arc.read(ext)!=json.loads(json.dumps(addition)):
        raise ValueError("Changed supplementary protocol")


def rec(ds, h, s, f, fix, c, r):
    return dict(dataset=ds, horizon=h, seed=s, family=f, fixed=bool(fix), c=c, ridge=r)


def name(ds,h,s):
    return old.code(ds,h,s)


def inputs(ds, h, ctx, data):
    folds = []
    for i,(cut,end) in enumerate(old.FOLDS):
        factor = ctx["jobs"][name(ds,h,SEEDS[0])]["folds"][i]["factor"]
        x,seen,y,mask = old.block(data, cut,end,factor)
        ts = {}
        for s in SEEDS:
            p = arc.fold_path((ds,h,s),cut)
            arc.assert_hash(p,ctx["fold_inputs"])
            ck = torch.load(p,map_location="cpu",weights_only=True)
            if ck["key"][:2]!=((ds,h,s),cut) or ck["scale"]!=factor:
                raise ValueError("Unexpected TQD output")
            ts[s] = ck["pred"].double()
        folds.append((x,seen,y,mask,ts))
    return folds


def design(seen, base, signals, q):
    u = TrialCalibration.pair(seen,base,*signals)
    return torch.cat([u,u/q[:,None]],2).numpy()


def fit_pair(z,y,t,m,lam,levels=None,variant="full"):
    if variant=="last":
        mat = z[:,:,0::2]+z[:,:,1::2]
    elif variant=="local_only":
        mat = z[:,:,1::2]
    elif variant=="flat":
        mat = z[:,:,:2]
    else:
        mat = z
    if not lam:
        return []
    joint = fit_readouts(mat,y,t,m,True,lam)
    if variant in ("last", "local_only", "joint"):
        return joint
    if levels is None:
        levels = fit_readouts(mat[:,:,::2],y,t,m,True,lam)
    return [assemble(a,j) for a,j in zip(levels,joint)]


def regression(folds,q,f,fixed,c,original,ds,h):
    # Load each available ARC solution, solve only the remaining regressions.
    cache = {}
    if f=="arc" and c==4:
        cache[.03] = "fixed_band" if fixed else arc.NAME
        if not fixed:
            cache.update({v:k for k,v in arc.RIDGE_GRID.items()})
    elif f=="arc" and not fixed:
        cache[.03] = "c"+str(c)
    for s in SEEDS:
        for r,k in cache.items():
            yield s,r,np.array(original[name(ds,h,s)]["weights"][k]),"archive"
    rest = [r for r in LAM if r not in cache]
    if not rest:
        return
    layer=TrialCalibration(f,c,fixed)
    estimates = {s:[] for s in SEEDS}
    for x,seen,y,m,ts in folds:
        signals = layer.signals(x,q)
        for s,base in ts.items():
            z = design(seen,base,signals,q)
            estimates[s].append(fit_pair(z,y,base.numpy(),m,rest))
    for s in SEEDS:
        for r,w in zip(rest,np.mean(estimates[s],0)):
            yield s,r,w,"training_folds"


def predict(z,base,w,scale):
    return (np.maximum(0.,base.numpy()+z@w)*scale).astype("f")


def validate(out):
    arc.check_files(RELEASED)
    ctx = arc.context()
    original = arc.read(RELEASED/"fit.json")["jobs"]
    reference = {(r['dataset'],int(r['horizon']),int(r['seed']),r['variant']): np.array([float(r[k]) for k in MET])
                 for r in arc.table(RELEASED/'per_seed.csv') if r['condition']=='validation'}
    for ds,h in TASKS:
        sub=out/(ds+"_H"+str(h))
        sub.mkdir(exist_ok=True)
        t0=time.time()
        q=torch.arange(1,h+1).float()
        data=old.backbone.dataset(ds,h)
        folds=inputs(ds,h,ctx,data)
        x,seen,y,m=old.block(data,2100,2400,data.factor)
        cache_path=sub/'valid_tqd.npz'
        if not cache_path.exists():
            preds = {str(s):arc.head(ds,h,s,ctx).tqd(x,seen,q)[0].double().numpy() for s in SEEDS}
            np.savez_compressed(cache_path,**preds)
        with np.load(cache_path,allow_pickle=False) as ar:
            base={s:torch.from_numpy(ar[str(s)]) for s in SEEDS}
        *_,avg=arc.alignment(m,h,h)
        actual = avg((y*data.factor).astype('f')).astype("f")
        for f in FAMILIES+ADDED:
            dst = sub/(f+'.csv')
            if dst.exists():
                continue
            scores=[]
            for fixed in (False,True):
                for c in CS:
                    sig = TrialCalibration(f,c,fixed).signals(x,q)
                    val = {s:design(seen,t,sig,q) for s,t in base.items()}
                    for s,r,w,source in regression(folds,q,f,fixed,c,original,ds,h):
                        est=predict(val[s],base[s],w,data.factor)
                        a=np.array(old.prior.metrics(actual,avg(est).astype('f')))
                        if f=="arc" and not fixed and c==4 and r==.03:
                            np.testing.assert_allclose(a,reference[ds,h,s,arc.NAME],rtol=0,atol=2e-6)
                        baseline=reference[ds,h,s,arc.NAME]
                        scores.append(dict(**rec(ds,h,s,f,fixed,c,r),fit=source,
                            objective=float((a[:2]/baseline[:2]).mean()),**dict(zip(MET,a)),
                            **{'w'+str(j):v for j,v in enumerate(w)}))
            assert len(scores)==2*len(CS)*len(LAM)*len(SEEDS)
            arc.write(dst.with_suffix('.partial'),scores)
            dst.with_suffix('.partial').replace(dst)
            print(ds,h,f,round(time.time()-t0,2),'seconds',flush=True)
    combine(out)


def pool(out):
    files=[out/(ds+"_H"+str(h))/(f+'.csv') for ds,h in TASKS for f in FAMILIES+ADDED]
    all_scores=pd.concat([pd.read_csv(file,float_precision="round_trip") for file in files],ignore_index=True)
    assert len(all_scores)==len(files)*len(SEEDS)*len(CS)*len(LAM)*2
    assert not all_scores.duplicated(CONFIG+['dataset','horizon','seed']).any()
    assert np.isfinite(all_scores[MET+['objective']].values).all()
    return all_scores


def combine(out):
    df=pool(out)
    rank=df.groupby(CONFIG,as_index=False,sort=False)[['objective']].mean().sort_values('objective')
    best=rank.drop_duplicates(['family','fixed'])
    save(rank,out/'validation_grid.csv')
    save(best,out/'validation_selected.csv')
    vals=df.merge(best[CONFIG],on=CONFIG,validate="many_to_one").groupby(CONFIG+['horizon'],as_index=False)[MET].mean()
    save(vals,out/'validation_means.csv')
    print(best.to_string(index=False))
    print(vals.round(6).to_string(index=False))


@torch.no_grad()
def run(config):
    torch.set_num_threads(1)
    if config.study_stage=="plan":
        print(json.dumps(dict(PLAN,added=ADDED),indent=2))
        return
    out=Path(config.output_dir).resolve()
    stamp(out)
    if config.study_stage=="validate":
        return validate(out)
    from exp.exp_leadspec_response_eval import execute
    return execute(out,config.study_stage)

