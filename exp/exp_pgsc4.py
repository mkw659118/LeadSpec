"""PGSC-4 paired prediction, refitted ablations and one-coordinate sweeps."""
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from layers.PGSC4 import PGSC4
from exp import exp_pgsc6_eval as prior
from exp import exp_pgsc6_variants as six
from exp import exp_pgsc6_water as water
from exp.exp_pgsc_main import sign
from exp.exp_datp_main_report import KEYS

ROOT = water.ROOT
OUT = ROOT/"results/pgsc4_full"
SEEDS,TASKS = prior.SEEDS,prior.TASKS
LABEL = "PGSC-4"
BASE = ("TQD","PGSC-6",LABEL)
COLS = {"no_inverse":[0,1],"fixed_no_inverse":[0,1],"no_level":[1,3],"no_anchor":[0,2]}
SCALE = {"c1":1.,"c2":2.,"c8":8.,"c16":16.}
CONTROL = (LABEL,"fixed_band",*COLS,"last_only","time_mean")
SWEEP = (*SCALE,*six.RIDGE,"last1","last2")
NAMES = CONTROL+SWEEP
CONDITIONS = ("clean","block")
LOCK = OUT/"fit.json"


def read(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write_json(path,obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def fingerprint():
    return {str(f.relative_to(ROOT)):sign(f) for f in (
        Path(__file__).resolve(),ROOT/"layers/PGSC4.py",ROOT/"layers/TemporalQueryDecoder.py",
        ROOT/"exp/exp_pgsc6_water.py",ROOT/"exp/exp_pgsc6_eval.py",ROOT/"exp/exp_pgsc6_variants.py",
        prior.OUT/"verification.json")}


def verify_reference():
    check = json.loads((prior.OUT/"verification.json").read_text(encoding="utf8"))
    if check["status"]!="pass" or check["scored_jobs"]!=100:
        raise ValueError("A verified PGSC-6 full reference is required")
    for name,digest in check["scripts"].items():
        if sign(ROOT/name)!=digest:
            raise ValueError("Changed PGSC-6 code: "+name)
    for name,digest in check["outputs"].items():
        if sign(prior.OUT/name)!=digest:
            raise ValueError("Changed archived file: "+name)
    return {(r["dataset"],int(r["horizon"]),int(r["seed"])):r["sha256"] for r in read(prior.OUT/"checks.csv")}


def get_block(ds,h,k,values):
    if ds in prior.PERIOD:
        x,s,y,mask,idx,nets,_,factor,ck = prior.net_data(ds,h,k)
        return x,s,y,mask,idx,nets,factor,ck
    stop,cut,end = water.SPLITS[k]
    saved = water.load(ds,h,k)
    factor = saved["scale"]
    assert factor==float(values[:stop].mean()) and stop<cut<end
    i = water.grid(cut,end,h,test=k==3)
    x,s,y = water.windows(values,i,h,factor)
    return x,s,y,np.ones_like(y,dtype=bool),torch.from_numpy(i),[water.decode(p) for p in saved["params"]],factor,None


def candidates(x,q,model,sweep=True):
    # The time-mean control uses the last min(L,4h) log-levels with the same two
    # cues and four fitted coefficients as PGSC-4. No DCT or phase in that control.
    L = x.shape[1]
    widths = (4*q).long().clamp(1,L)
    sums = x.double().log1p().flip(1).cumsum(1)
    data = {LABEL:model.smooth(x,q),"fixed_band":model.smooth(x,q,fixed=True),
            "time_mean":(sums[:,widths-1]/widths).expm1().clamp_min(0.)}
    if sweep:
        data.update({name:PGSC4(L,c).smooth(x,q) for name,c in SCALE.items()})
    return data


def designs(x,s,b,q,cache):
    out = {}
    for name,slow in cache.items():
        u = PGSC4.features(x,s,b,slow)
        out[name] = torch.cat((u,u/q[:,None]),2).numpy()
    for name,columns in COLS.items():
        key = "fixed_band" if name=="fixed_no_inverse" else LABEL
        out[name] = out[key][:,:,columns]
    # Setting both cue weights equal cancels S exactly. Fit the resulting 2-D model.
    u = out[LABEL]
    out["last_only"] = u[:,:,[0,2]]+u[:,:,[1,3]]
    return out


def estimate(z,y,b,mask,network):
    fitted = {}
    for key,features in z.items():
        penalties = (.03,*six.RIDGE.values()) if key==LABEL else (.03,)
        vals = six.fit_readouts(features,y,b.numpy(),mask,network,penalties)
        fitted[key] = vals[0]
        if key==LABEL:
            fitted.update(zip(six.RIDGE,vals[1:]))
    return fitted


def combine(folds):
    if len(folds)!=3:
        raise ValueError("Expected 3 forward training folds")
    coef = {k:np.mean([row[k] for row in folds],axis=0) for k in folds[0]}
    for m in [1,2]:
        coef["last%d"%m] = np.mean([row[LABEL] for row in folds[-m:]],axis=0)
    assert set(coef)==set(NAMES)
    return coef


def code(ds,h,seed):
    return "%s_H%d_seed%d"%(ds,h,seed)


def data_all():
    raw = {}
    for ds,h in TASKS:
        if ds not in prior.PERIOD and ds not in raw:
            raw[ds] = water.read_water(ds)
        yield ds,h,raw.get(ds)


@torch.no_grad()
def fit():
    """Resolve every coefficient using only inner predictions, then seal before scoring."""
    meta = dict(version=1,sources=fingerprint(),default=dict(c=4,ridge=.03,folds=3),
                variants=NAMES,coef_order=["a1","a2","b1","b2"],jobs={})
    for ds,h,raw in data_all():
        start = time.perf_counter()
        q = torch.arange(1,h+1).float()
        by_seed = [[] for _ in SEEDS]
        fold_info = []
        for k in range(3):
            x,s,y,mask,idx,nets,factor,ck = get_block(ds,h,k,raw)
            assert int(idx[-1])+h<=(2100 if raw is None else water.TRAIN)
            cache = candidates(x,q,PGSC4(x.shape[1]))
            fold_info.append(dict(begin=int(idx[0]),end_exclusive=int(idx[-1])+h,windows=len(x),factor=factor))
            for j,(net,seed) in enumerate(zip(nets,SEEDS)):
                b = net(x,s,q)[0].double()
                if raw is None:
                    torch.testing.assert_close(b,ck[j]["pred"].double(),rtol=0.,atol=0.)
                z = designs(x,s,b,q,cache)
                by_seed[j].append(estimate(z,y,b,mask,raw is None))
        for seed,folds in zip(SEEDS,by_seed):
            values = combine(folds)
            meta["jobs"][code(ds,h,seed)] = dict(folds=fold_info,
                estimates=[{k:b.tolist() for k,b in rec.items()} for rec in folds],
                weights={k:values[k].tolist() for k in NAMES})
        print("fit",ds,h,len(SEEDS),"seeds",round(time.perf_counter()-start,1),"s",flush=True)
    assert len(meta["jobs"])==100
    write_json(LOCK,meta)


def predict(x,s,b,q,model,coefs,cache,clean):
    z = designs(x,s,b,q,cache)
    pred = {}
    for k in (NAMES if clean else CONTROL):
        pred[k] = np.maximum(0.,b.numpy()+z.get(k,z[LABEL])@np.asarray(coefs[k]))
    model.coef.copy_(torch.tensor(coefs[LABEL],dtype=torch.float64).reshape(2,2))
    live = model(x,s,b,q).numpy()
    np.testing.assert_allclose(pred[LABEL],live,rtol=1.e-10,atol=1.e-11)
    pred[LABEL] = live
    return pred


@torch.no_grad()
def test(checks):
    cfg = json.loads(LOCK.read_text(encoding="utf8"))
    if cfg["sources"]!=fingerprint():
        raise ValueError("PGSC-4 code changed. Refit the four-coefficient study.")
    folder = OUT/"windows"
    folder.mkdir(exist_ok=True,parents=True)
    scores,direct,leads,manifest = [],[],[],[]
    for ds,h,raw in data_all():
        x,s,y,mask,idx,nets,scale,_ = get_block(ds,h,3,raw)
        assert mask.all()
        q = torch.arange(1,h+1).float()
        model = PGSC4(x.shape[1])
        clean_cache = candidates(x,q,model)
        dtype = "f" if raw is None else "d"
        truth = (y*scale).astype(dtype)
        for seed,net in zip(SEEDS,nets):
            tag = dict(dataset=ds,horizon=h,seed=seed)
            name = code(ds,h,seed)
            coefs = cfg["jobs"][name]["weights"]
            src = prior.paths(ds,h)/("seed%d.npz"%seed)
            reference = checks[ds,h,seed]
            if sign(src)!=reference:
                raise ValueError("Historical predictions changed: "+name)
            keep = {"truth":truth,"indices":idx.numpy()}
            with np.load(src,allow_pickle=False) as ar:
                np.testing.assert_array_equal(ar["truth"],truth)
                np.testing.assert_array_equal(ar["indices"],idx.numpy())
                for condition in CONDITIONS:
                    clean = condition=="clean"
                    prefix = "" if clean else "block_"
                    xx,ss = (x,s) if clean else six.missing(x,s,idx,"block",seed)
                    b = net(xx,ss,q)[0].double()
                    np.testing.assert_array_equal(ar[prefix+"TQD"],(b.numpy()*scale).astype(dtype))
                    cache = clean_cache if clean else candidates(xx,q,model,False)
                    variants = predict(xx,ss,b,q,model,coefs,cache,clean)
                    data = {k:ar[prefix+k] for k in (("TQD","PGSC-6","no_phase","no_energy")+(SWEEP if clean else ()))}
                    data = {("6_"+k if k not in BASE else k):p for k,p in data.items()}
                    data.update({k:(p*scale).astype(dtype) for k,p in variants.items()})
                    for k,p in data.items():
                        if not np.isfinite(p).all() or p.min()<0:
                            raise ValueError("Invalid output "+name+" "+k)
                        if not k.startswith("6_"):
                            keep[prefix+k] = p
                        scores.append(dict(**tag,condition=condition,variant=k,windows=len(y),
                            targets=600 if raw is None else y.size,**prior.vals(prior.score(ds,truth,p))))
                        if clean and k in BASE:
                            direct.append(dict(**tag,variant=k,**prior.vals(prior.metrics(truth,p))))
                            for i in range(h):
                                leads.append(dict(**tag,variant=k,lead=i+1,**prior.vals(prior.metrics(truth[:,i],p[:,i]))))
            dest = folder/(name+".npz")
            np.savez_compressed(dest,**keep)
            manifest.append(dict(**tag,file=dest.name,sha256=sign(dest),pgsc6_sha256=reference))
        for kind in BASE:
            part = np.array([[r[m] for m in KEYS] for r in scores if r["dataset"]==ds and r["horizon"]==h
                             and r["condition"]=="clean" and r["variant"]==kind])
            assert part.shape==(10,3)
            print(ds,h,kind,part.mean(0).round(7),flush=True)
    for stem,rows in (("per_seed",scores),("direct",direct),("lead",leads),("manifest",manifest)):
        prior.save(OUT/(stem+".csv"),rows)
    write_json(OUT/"evaluation.json",dict(fit=sign(LOCK),files={s:sign(OUT/s) for s in
                  ("per_seed.csv","direct.csv","lead.csv","manifest.csv")}))


def run(stage,shard):
    if shard!="0/1":
        raise ValueError("PGSC-4 uses all ten paired seeds together")
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    checks = verify_reference()
    if stage in ("pgsc4-fit","pgsc4-full"):
        fit()
    if stage in ("pgsc4-test","pgsc4-full"):
        test(checks)
    if stage in ("pgsc4-full","pgsc4-collect"):
        from exp.exp_pgsc4_collect import collect
        collect()
