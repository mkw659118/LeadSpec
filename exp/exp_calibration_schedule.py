"""Exploratory, capacity-matched readout controls. Do not refit any primary model.

Change only the 1/h feature of the two readout weights. Keep all DCT leads and
per-lead projections in the original order. The linear feature is matched in
mean and standard deviation to 1/h to preserve column scale under ridge.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from configs.LeadSpecConfig import DATASETS,HORIZONS
from exp.exp_calibration_study import (ARCHIVE,DEFAULTS,MAIN,SEEDS,TASKS,ref,load,pair,average,
                                       fold_path,reference_index)
from exp.exp_calibration_report import check_hash,save,read,KEY,ERR,_aggregate,_metrics,_summaries
from exp.exp_calibration_analysis import boot,counts,INTERVALS

MODELS = ("LeadSpec",*MAIN)
BASES = ("reverse","linear")
NEW = tuple(m+"_"+b+"_weight" for m in MODELS for b in BASES)


def schedules(h):
    q = np.arange(1.,h+1)
    f = 1./q
    vec = {"reverse": f[::-1], "linear": f.mean()-(q-q.mean())*f.std()/q.std()}
    for x in vec.values():
        np.testing.assert_allclose([x.mean(),x.std()],[f.mean(),f.std()],rtol=1e-13)
    return vec


def fit_basis(f, t, y, valid, d, r, local, rho):
    # Explicit design: the linear feature may cross 0, so never use a reciprocal index.
    def fit(base,*columns):
        z = np.stack(columns,-1)
        z = np.concatenate([z,z*f[:,None]],axis=-1)
        return ref.six.fit_readouts(z,y,base,valid,True,(DEFAULTS.ridge,))[0]
    u = fit(t,d)
    local_stage = (u[0]+u[1]*f)*d
    v = fit(t+local_stage,r-local_stage)
    return {"hier":pair(u,v), "LeadSpec":fit(t,r,local),"incr":fit(t,d,r-rho*d)}


def predict(w, m, f, t, d, r, local, rho):
    u,v = np.asarray(w).reshape(2,2).T @ np.stack((np.ones_like(f),f))
    if m=="LeadSpec":
        pred = t+u*r+v*local
    elif m=="hier":
        pred = t+u*d+v*(r-u*d)
    else:
        pred = t+u*d+v*(r-rho*d)
    return np.maximum(pred,0.)


def inputs(x,s,b,end):
    z = ref.LeadSpecCalibration.features(x,s,b,end).numpy()
    return z.sum(-1),z[...,0],z[...,1]


def fit_task(ds,h,jobs):
    q = torch.arange(1,h+1).float()
    estimates = {s:[] for s in SEEDS}
    for i,(start,stop) in enumerate(ref.FOLDS):
        x,s,y,mask,idx,_,_,saved = ref.get_block(ds,h,i)
        if int(idx[0])!=start or int(idx[-1])+h!=stop or stop>2100:
            raise ValueError("Unexpected training fold")
        end = ref.LeadSpecCalibration().smooth(x,q)
        for seed,ck in zip(SEEDS,saved):
            record = jobs[ref.code(ds,h,seed)]["folds"][i]
            check_hash(fold_path((ds,h,seed),start),record["source_sha256"])
            b = ck["pred"].double()
            d,r,local = inputs(x,s,b,end)
            rho = np.array(record["rho"]["dynamic"])
            w = {}
            for name,f in schedules(h).items():
                for m,vec in fit_basis(f,b.numpy(),y,mask,d,r,local,rho).items():
                    w[m+"_"+name+"_weight"] = vec.tolist()
            estimates[seed].append(dict(weights=w))
    return {ref.code(ds,h,seed):dict(folds=folds,weights=average(folds,"weights"))
            for seed,folds in estimates.items()}


def test(out,folder,index,jobs,records,manifest):
    rows = []
    for ds,h in TASKS:
        x,s,y,mask,idx,nets,scale,_ = ref.get_block(ds,h,DEFAULTS.folds)
        q = torch.arange(1,h+1).float()
        for seed,net in zip(SEEDS,nets):
            name = ref.code(ds,h,seed)
            row = manifest.loc[ds,h,seed]
            check_hash(ref.backbone.path_for((ds,h,seed)),row.tqd_sha256)
            check_hash(out/"windows"/row.file,row.sha256)
            w = records[name]["weights"]
            rho = np.array(jobs[name]["rho"]["dynamic"])
            data = {}
            with np.load(index[name]) as old:
                y0 = old["truth"]
                np.testing.assert_array_equal(y0,(y*scale).astype("f"))
                np.testing.assert_array_equal(old["indices"],idx.numpy())
                for cond in ref.CONDITIONS:
                    prefix = "" if cond=="clean" else "block_"
                    xx,ss = (x,s) if not prefix else ref.six.missing(x,s,idx,cond,seed)
                    b = net(xx,ss,q)[0].double()
                    np.testing.assert_array_equal((b.numpy()*scale).astype("f"),old[prefix+"TQD"])
                    end = ref.LeadSpecCalibration().smooth(xx,q)
                    d,r,local = inputs(xx,ss,b,end)
                    for key,f in schedules(h).items():
                        for m in MODELS:
                            k = m+"_"+key+"_weight"
                            a = predict(w[k],m,f,b.numpy(),d,r,local,rho)
                            p = (a*scale).astype("f")
                            score = ref.prior.score(ds,y0,p)
                            np.testing.assert_allclose(score,_metrics(_aggregate(y0),_aggregate(p)),
                                                       atol=1.e-11,rtol=1.e-10)
                            data[prefix+k] = p
                            rows.append(dict(dataset=ds,horizon=h,seed=seed,condition=cond,
                                             variant=k,**ref.prior.vals(score)))
            np.savez_compressed(folder/"windows"/row.file,**data)
        print("extra controls",ds,h,flush=True)
    save(folder,"per_seed",pd.DataFrame(rows))


def matched(out,folder):
    new = read(folder,"per_seed")
    prior = read(out,"per_seed")
    all_scores = pd.concat([new,prior[prior.variant.isin(MODELS)]],ignore_index=True)
    if len(all_scores)!=ref.JOBS*len(ref.CONDITIONS)*(len(MODELS)+len(NEW)):
        raise ValueError("Incomplete schedule comparison")
    save(folder,"summary",pd.DataFrame(_summaries(all_scores)))
    paired = []
    for (h,c),part in all_scores.groupby(["horizon","condition"]):
        for ds,data in [*part.groupby("dataset"),("mean",part)]:
            scores = {k:g.set_index(KEY).sort_index()[ERR] for k,g in data.groupby("variant")}
            for m in MODELS:
                for k in BASES:
                    control = scores[m+"_"+k+"_weight"]
                    drop = 100*(1-scores[m].mean()/control.mean())
                    paired.append(dict(dataset=ds,horizon=h,condition=c,model=m,basis=k,
                                       NMAE_pct=drop.NMAE,NRMSE_pct=drop.NRMSE,
                                       both=int((scores[m]<control).all(1).sum()),pairs=len(control)))
    paired = pd.DataFrame(paired)
    save(folder,"comparison",paired)
    # Paired timestamp bootstrap with all seeds and both schedules aligned.
    rows = []
    names = (*MODELS,*NEW)
    for h in HORIZONS:
        cache = {}
        for ds in DATASETS:
            a = []
            for seed in SEEDS:
                name = ref.code(ds,h,seed)+".npz"
                with np.load(folder/"windows"/name) as extra,np.load(out/"windows"/name) as old, \
                     np.load(ARCHIVE/"windows"/name) as orig:
                    y = _aggregate(old["truth"])
                    z = [orig["LeadSpec"],old["hier"],old["incr"]]+[extra[k] for k in NEW]
                    a.append(np.stack([_aggregate(v) for v in z]))
            cache[ds] = y.astype(float)[:,None],np.stack(a,axis=1).astype(float)[:,:,:,None]
        for block in INTERVALS:
            stats = {ds:boot(*args,counts(600,block,ds,h)) for ds,args in cache.items()}
            for ds,sc in [*stats.items(),("mean",np.mean(list(stats.values()),axis=0))]:
                for m in MODELS:
                    for k in BASES:
                        delta = 100*(1-sc[:,names.index(m)]/sc[:,names.index(m+"_"+k+"_weight")])
                        lower,upper = np.quantile(delta[1:],[.025,.975],axis=0)
                        v = paired.query("dataset==@ds and horizon==@h and model==@m and basis==@k and condition=='clean'")
                        np.testing.assert_allclose(delta[0],v.iloc[0][["NMAE_pct","NRMSE_pct"]].to_numpy(float),atol=1.e-9)
                        rows.append(dict(dataset=ds,horizon=h,model=m,basis=k,block=block,
                                         NMAE_pct=delta[0,0],NMAE_lo=lower[0],NMAE_hi=upper[0],
                                         NRMSE_pct=delta[0,1],NRMSE_lo=lower[1],NRMSE_hi=upper[1]))
    save(folder,"intervals",pd.DataFrame(rows))


@torch.no_grad()
def run(out):
    torch.set_num_threads(1)
    check_hash(out/"evaluation.json",load(out,"verified")["evaluation_sha256"])
    for k,digest in load(out,"evaluation").items():
        check_hash(out/k,digest)
    check_hash(out/"per_seed.csv",load(out,"analysis")["metrics"]["per_seed.csv"])
    index = reference_index()
    jobs = load(out,"fit")["jobs"]
    manifest = read(out,"manifest").set_index(KEY)
    folder = out/"schedule"
    if folder.exists():
        raise FileExistsError("Preserving existing exploratory controls")
    (folder/"windows").mkdir(parents=True)
    ref.write_json(folder/"plan.json",dict(stage="post-hoc equal-coefficient controls",
                   source=ref.sign(Path(__file__)),original=ref.sign(out/"evaluation.json"),
                   variants=NEW,unchanged=["TQD","spectral response","rho for incr","ridge","masks"],
                   functions={str(h):{k:v.tolist() for k,v in schedules(h).items()} for h in HORIZONS}))
    records = {}
    for ds,h in TASKS:
        records.update(fit_task(ds,h,jobs))
    ref.write_json(folder/"fit.json",records)
    test(out,folder,index,jobs,records,manifest)
    matched(out,folder)
    files = {str(f.relative_to(folder)):ref.sign(f) for f in folder.rglob("*") if f.is_file()}
    ref.write_json(folder/"verified.json",dict(status="pass",jobs=len(jobs),scores=len(read(folder,"per_seed")),files=files))
    print("matched controls complete",flush=True)
