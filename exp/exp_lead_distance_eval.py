"""LeadSpec diagnostics with fixed time-index alignment and disjoint calibration leads."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from configs.LeadWeightConfig import SCHEDULE
from configs.SASCConfig import ARCHIVE
from exp.exp_lead_distance import (TASKS,ARCHIVED,EXTRA,SEEDS,ref,read_job,protocol,path,WEIGHT_DIR,
                                   archives,check_hash,load,rolling,DEFAULTS)
from exp.exp_sasc_report import _metrics,_aggregate,KEY,METRICS,save,read
from layers.LeadWeight import bases

CORE = ("TQD","inverse","constant","fixed","static","linear","sqrt","reverse","vary_bg","vary_loc")
FROZEN = ("reverse_frozen","bg_reversed","loc_reversed")
HOLD = ("interpolate","extrapolate")
FAMILIES = ("constant","inverse","linear","sqrt")
RAW = {ARCHIVE:dict(TQD="TQD",inverse="LeadSpec",constant="no_inverse",fixed="fixed_band",static="fixed_no_inverse"),
       SCHEDULE:dict(linear="LeadSpec_linear_weight",reverse="LeadSpec_reverse_weight"),
       WEIGHT_DIR:dict(sqrt="sqrt",vary_bg="vary_bg_inverse",vary_loc="vary_loc_inverse")}
HERE = Path(__file__)


def variants(h):
    return (*CORE,*FROZEN,*[f"{p}_{j}" for p in ("fit","frozen") for j in range(1,h)])


def split_leads(h,mode):
    q = np.arange(1,h+1)
    if mode=="interpolate":
        train = (q%2==1)|(q==h)
    elif mode=="extrapolate":
        train = q<=(h+1)//2
    else:
        raise ValueError("Unknown lead split")
    return train,~train


def subset_fit(z,y,t,valid,columns):
    """Same IRLS as ref.six.fit_readouts, grouped on the true timestamps of selected leads.
    No excluded residual enters the objective, relative weights or normalization."""
    n,h = valid.shape
    idx = np.flatnonzero(columns)
    m = valid[:,idx]
    if len(idx)<2 or not m.any(0).all():
        raise ValueError("Insufficient observed leads")
    e = np.where(m,y[:,idx]-t[:,idx],0.)
    features = z[:,idx,:]
    target = (np.arange(n)[:,None]+idx)[m]
    count = np.bincount(target)
    used = count>0
    def mean(a):
        return np.bincount(target,weights=a[m],minlength=len(count))[used]/count[used]
    avg = mean(e)
    X = np.vstack([np.stack([mean(a) for a in features.transpose(2,0,1)],1),features[m]])
    response = np.r_[avg,e[m]]
    def weights(cost):
        first = .5/max(cost(avg).sum(),1.e-10)
        second = .5/(len(idx)*cost(e).sum(0).clip(1.e-10))
        return np.r_[np.full_like(avg,first),np.broadcast_to(second,m.shape)[m]]
    wa,ws = weights(np.abs),weights(np.square)
    coef = np.zeros(X.shape[1])
    for _ in range(10):
        err = response-X@coef
        g = X.T*(.5*wa/np.sqrt(err**2+.04**2)+.5*ws)
        coef = np.linalg.solve(g@X+DEFAULTS.ridge*np.eye(len(coef)),g@response)
    return coef


def setup(h):
    bank = {k:v for k,v in bases(h).items() if k in ("inverse","linear","sqrt")}
    inv = bank["inverse"]
    bank.update(constant=inv,static=inv,fixed=inv,reverse=inv[::-1],vary_bg=inv,vary_loc=inv)
    bank.update({f"fit_{i}":np.roll(inv,i) for i in range(1,h)})
    return bank


def design(z,f,k):
    cols = {"constant":(0,1),"static":(0,1),"vary_bg":(0,1,2),
            "vary_loc":(0,1,3)}.get(k,(0,1,2,3))
    return np.concatenate([z,z*f[:,None]],axis=2)[:,:,list(cols)],cols


def train_readouts(job,h):
    bank = setup(h)
    records = []
    for b,z,fixed,y,mask in job:
        estimates = {}
        for k,f in bank.items():
            if h in ARCHIVED and not k.startswith("fit_"):
                continue
            x,cols = design(fixed if k in ("static","fixed") else z,f,k)
            a, = ref.six.fit_readouts(x,y,b,mask,True,(DEFAULTS.ridge,))
            w = np.zeros(4)
            w[list(cols)] = a
            estimates[k] = w.tolist()
        for mode in HOLD:
            observed,_ = split_leads(h,mode)
            for k in FAMILIES:
                x,cols = design(z,bank[k],k)
                w = np.zeros(4)
                w[list(cols)] = subset_fit(x,y,b,mask,observed)
                estimates[mode+"_"+k] = w.tolist()
        records.append(estimates)
    mean = {key:np.mean([r[key] for r in records],axis=0).tolist() for key in records[0]}
    return dict(folds=records,weights=mean)


def fit_task(out,ds,h,prior):
    blocks = {s:[] for s in SEEDS}
    q = torch.arange(1,h+1).float()
    w = ref.backbone.dataset(ds,h)
    layer = ref.LeadSpecCalibration()
    new = [] if h in ARCHIVED else [read_job(out,(ds,h,s)) for s in SEEDS]
    for i,(cut,end) in enumerate(ref.FOLDS):
        if end>2100:
            raise ValueError("Training fold overlaps validation")
        folds = ([ref.load_fold((ds,h,s),cut) for s in SEEDS] if not new else [j["folds"][i] for j in new])
        scale = folds[0]["scale"]
        if any(a["scale"]!=scale for a in folds) or scale!=rolling.prefix(w,cut).factor:
            raise ValueError("Invalid training normalization")
        x,s,y,mask = ref.block(w,cut,end,scale)
        dynamic,fixed = layer.smooth(x,q),layer.smooth(x,q,fixed=True)
        for seed,ck in zip(SEEDS,folds):
            b = ck["pred"].double()
            if b.shape!=y.shape:
                raise ValueError("Invalid saved rolling predictions")
            blocks[seed].append((b.numpy(),layer.features(x,s,b,dynamic).numpy(),
                                 layer.features(x,s,b,fixed).numpy(),y,mask))
    task = {}
    for seed in SEEDS:
        tag = ref.code(ds,h,seed)
        record = train_readouts(blocks[seed],h)
        if h in ARCHIVED:
            record["weights"]["inverse"] = prior[tag]["weights"]["LeadSpec"]
        task[tag] = record
    return task


def predict(t,z,coef,f,g=None):
    a,b,c,d = coef
    return np.maximum(0.,t+z[:,:,0]*(a+c*f)+z[:,:,1]*(b+d*(f if g is None else g)))


def interventions(t,z,weights,h):
    bank = setup(h)
    f = bank["inverse"]
    coef = weights["inverse"]
    out = dict(reverse_frozen=predict(t,z,coef,f[::-1]),
               bg_reversed=predict(t,z,coef,f[::-1],f),
               loc_reversed=predict(t,z,coef,f,f[::-1]))
    for j in range(1,h):
        out[f"frozen_{j}"] = predict(t,z,coef,np.roll(f,j))
        out[f"fit_{j}"] = predict(t,z,weights[f"fit_{j}"],np.roll(f,j))
    for mode in HOLD:
        for k in FAMILIES:
            key = mode+"_"+k
            out[key] = predict(t,z,weights[key],bank[k])
    return out


def prior_files(ds,h,seed):
    file = ref.code(ds,h,seed)+".npz"
    return {root:root/"windows"/file for root in RAW}


def read_archive(ds,h,seed,y,idx):
    data = {}
    for root,file in prior_files(ds,h,seed).items():
        with np.load(file) as old:
            for k,name in RAW[root].items():
                data[k] = old[name]
            if root!=SCHEDULE:
                np.testing.assert_array_equal(old["truth"],y)
                np.testing.assert_array_equal(old["indices"],idx)
    return data


def test_task(out,ds,h,jobs):
    w = ref.backbone.dataset(ds,h)
    x,s,y,valid = ref.block(w,2400,3000,w.factor)
    idx = np.arange(2400,3001-h)
    if len(x)!=len(idx) or not valid.all():
        raise ValueError("Nonmatching test targets")
    q = torch.arange(1,h+1).float()
    layer = ref.LeadSpecCalibration()
    dyn = layer.smooth(x,q)
    fx = layer.smooth(x,q,fixed=True)
    truth = (y*w.factor).astype("f")
    bank = setup(h)
    for seed in SEEDS:
        info = dict(dataset=ds,horizon=h,seed=seed)
        key = ds,h,seed
        tag = ref.code(*key)
        weights = jobs[tag]["weights"]
        ck = ref.backbone.load(key) if h in ARCHIVED else read_job(out,key)
        net = ref.backbone.newnet("TQD").eval().requires_grad_(False)
        net.load_state_dict(ck["tqd"])
        base = net(x,s,q)[0].double()
        t = base.numpy()
        z = layer.features(x,s,base,dyn).numpy()
        zfixed = layer.features(x,s,base,fx).numpy()
        pred = interventions(t,z,weights,h)
        if h in EXTRA:
            pred["TQD"] = t
            for k in CORE[1:]:
                pred[k] = predict(t,zfixed if k in ("fixed","static") else z,weights[k],bank[k])
        keep = {k:(v*w.factor).astype("f") for k,v in pred.items()}
        if h in ARCHIVED:
            old = read_archive(ds,h,seed,truth,idx)
            np.testing.assert_array_equal(old["TQD"],(t*w.factor).astype("f"))
            keep.update(old)
        # Independent forward check of the inverse model for both archived and new lengths.
        layer.coef.copy_(torch.tensor(weights["inverse"],dtype=torch.float64).reshape(2,2))
        live = layer(x,s,base,q)
        np.testing.assert_allclose(keep["inverse"],(live.numpy()*w.factor).astype("f"),rtol=2.e-7,atol=0.)
        if h in EXTRA:
            keep["inverse"] = (live.numpy()*w.factor).astype("f")
        keep.update(truth=truth,indices=idx)
        output = out/"windows"/(tag+".npz")
        np.savez_compressed(output,**keep)
        yield dict(**info,file=output.name,sha256=ref.sign(output),origin="archive" if h in ARCHIVED else "new",
                   tqd_sha256=ref.sign(ref.backbone.path_for(key) if h in ARCHIVED else path(out,key)))


def check_inputs(out):
    if load(out,"plan")!=json.loads(json.dumps(protocol())):
        raise ValueError("Plan mismatch")
    check_hash(out/"plan.json",load(out,"training")["plan"])
    for name,digest in load(out,"training")["files"].items():
        check_hash(out/"checkpoints"/name,digest)
    archives()
    for name,digest in load(WEIGHT_DIR,"evaluation").items():
        check_hash(WEIGHT_DIR/name,digest)
    check_hash(WEIGHT_DIR/"evaluation.json",load(WEIGHT_DIR,"verified")["evaluation"])
    for row in read(WEIGHT_DIR,"manifest").itertuples():
        check_hash(WEIGHT_DIR/"windows"/row.file,row.sha256)


def all_names(h):
    return (*variants(h),*[m+"_"+k for m in HOLD for k in FAMILIES])


def scores_for(truth,z,h,info):
    for name in all_names(h):
        p = z[name]
        mode = name.split("_")[0]
        if mode in HOLD:
            test = split_leads(h,mode)[1]
            yield dict(**info,variant=name,scope=mode,**ref.prior.vals(ref.prior.metrics(truth[:,test],p[:,test])))
        else:
            yield dict(**info,variant=name,scope="aggregate",**ref.prior.vals(ref.prior.score(info["dataset"],truth,p)))
            yield dict(**info,variant=name,scope="direct",**ref.prior.vals(ref.prior.metrics(truth,p)))


@torch.no_grad()
def evaluate(out):
    check_inputs(out)
    if (out/"evaluation.json").exists():
        print("Preserving completed measurements")
        return
    (out/"windows").mkdir(exist_ok=True)
    prior = ref.load_fit(ARCHIVE)["jobs"]
    jobs = {}
    for ds,h in TASKS:
        checkpoint = out/("calibration_"+ds+"_"+str(h)+".json")
        if not checkpoint.exists():
            saved = fit_task(out,ds,h,prior)
            ref.write_json(checkpoint,dict(source=ref.sign(HERE),training=ref.sign(out/"training.json"),jobs=saved))
        doc = load(out,checkpoint.stem)
        check_hash(HERE,doc["source"])
        check_hash(out/"training.json",doc["training"])
        jobs.update(doc["jobs"])
        print("calibration",ds,h,flush=True)
    ref.write_json(out/"fit.json",dict(jobs=jobs))
    jobs = load(out,"fit")["jobs"]
    manifest,rows = [],[]
    for ds,h in TASKS:
        for row in test_task(out,ds,h,jobs):
            manifest.append(row)
            with np.load(out/"windows"/row["file"]) as z:
                rows.extend(scores_for(z["truth"],z,h,{k:row[k] for k in KEY}))
        print("scored",ds,h,flush=True)
    save(out,"per_seed",pd.DataFrame(rows))
    save(out,"manifest",pd.DataFrame(manifest))
    names = ["fit.json","training.json","plan.json","per_seed.csv","manifest.csv"]
    names.extend(f.name for f in out.glob("calibration_*.json"))
    ref.write_json(out/"evaluation.json",dict(source=ref.sign(HERE),files={k:ref.sign(out/k) for k in names}))


def verify(out):
    check_inputs(out)
    ev = load(out,"evaluation")
    check_hash(HERE,ev["source"])
    for name,digest in ev["files"].items():
        check_hash(out/name,digest)
    index = read(out,"manifest").set_index(KEY)
    table = read(out,"per_seed").set_index(KEY+["scope","variant"]).sort_index()
    old = read(WEIGHT_DIR,"per_seed").query("condition=='clean'").set_index(KEY+["variant"]).sort_index()
    if not table.index.is_unique or not index.index.is_unique or set(index.index)!={(a,b,s) for a,b in TASKS for s in SEEDS}:
        raise ValueError("Bad evaluation grid")
    max_error = 0.
    checked,matched = 0,0
    for (ds,h,s),row in index.iterrows():
        f = out/"windows"/row.file
        check_hash(f,row.sha256)
        job = (ds,h,s)
        check_hash(ref.backbone.path_for(job) if h in ARCHIVED else path(out,job),row.tqd_sha256)
        with np.load(f) as z:
            np.testing.assert_array_equal(z["indices"],np.arange(2400,3001-h))
            truth = z["truth"]
            if h in ARCHIVED:
                for k,v in read_archive(ds,h,s,truth,z["indices"]).items():
                    np.testing.assert_array_equal(z[k],v)
            values = table.loc[job][METRICS]
            for k in all_names(h):
                p = z[k]
                if p.shape!=(601-h,h) or np.min(p)<0 or not np.isfinite(p).all():
                    raise ValueError("Invalid predictions")
                mode = k.split("_")[0]
                if mode in HOLD:
                    u,v = split_leads(h,mode)
                    if (u&v).any() or not (u|v).all():
                        raise ValueError("Lead overlap")
                    checks = {mode:_metrics(truth[:,v],p[:,v])}
                else:
                    checks = dict(aggregate=_metrics(_aggregate(truth),_aggregate(p)),direct=_metrics(truth,p))
                for scope,score in checks.items():
                    err = abs(score-values.loc[(scope,k)].to_numpy(float)).max()
                    max_error = max(max_error,float(err))
                    checked += 1
                    if h in ARCHIVED and scope=="aggregate" and k in (*CORE[:3],"linear","sqrt","reverse"):
                        np.testing.assert_allclose(score,old.loc[(*job,k),METRICS].to_numpy(float),atol=1.e-11,rtol=1.e-10)
                        matched += 1
    if max_error>1.e-10 or checked!=len(table):
        raise ValueError("Score mismatch")
    status = dict(status="pass",jobs=len(index),archived_primary_checks=matched,
                  windows_source=ref.sign(out/"evaluation.json"),checked=checked,max_difference=max_error)
    if (out/"verified.json").exists() and load(out,"verified")!=status:
        raise ValueError("Changed audit results")
    ref.write_json(out/"verified.json",status)
    print(status,flush=True)
