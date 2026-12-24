"""PGSC-6 full tables, paired ablations, missing histories, lead and SLA diagnostics."""
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from exp import exp_pgsc6_water as w
from exp import exp_pgsc6_variants as v
from exp import exp_pgsc_compact as compact
from exp import exp_pgsc_main as old
from exp.exp_datp_main_report import aggregate, KEYS
from exp.exp_lasc_fusion import PERIOD
from exp.exp_pgsc_folds import block, FOLDS, load_fold
from layers.LASCFusion import LASCFusion
from script.compare_selective_lasc import metrics

OUT = w.OUT
TASKS = [(ds,h) for h in (5,20) for ds in PERIOD]+[(ds,h) for h in (8,72) for ds in w.WATER]
SEEDS = w.SEEDS
LABEL = v.LABEL


def save(file,rows):
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp = file.with_suffix(".partial")
    with tmp.open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def water_metrics(y,p):
    y,p = y.astype(float),p.astype(float)
    u = y-y.mean(1,keepdims=True)
    z = p-p.mean(1,keepdims=True)
    cos = (u*z).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(z,axis=1)+1.e-8)
    return np.abs(y-p).sum()/np.abs(y).sum(),np.linalg.norm(y-p)/np.linalg.norm(y),cos.mean()


def score(ds,y,p):
    return metrics(aggregate(y),aggregate(p)) if ds in PERIOD else water_metrics(y,p)


def vals(pair):
    if not np.isfinite(pair).all():
        raise ValueError("Nonfinite metric")
    return dict(zip(KEYS,pair))


def sla(y,p):
    a = np.arange(301)/100
    d = (a[:,None]+1)*p.astype("d")-y
    return np.array([a,(d<0).mean(1),d.clip(min=0).sum(1)/y.sum(dtype=float)]).T


def net_data(ds,h,k):
    data = old.main.dataset(ds,h)
    if k<3:
        cut,end = FOLDS[k]
        ck = [load_fold((ds,h,seed),cut) for seed in SEEDS]
        scale = ck[0]["scale"]
    else:
        cut,end,scale = 2400,3000,data.factor
        ck = [old.main.load((ds,h,seed)) for seed in SEEDS]
    x,s,y,mask = block(data,cut,end,scale)
    idx = torch.arange(cut,cut+len(x))
    nets = []
    for record in ck:
        torch.testing.assert_close(record["phase"],ck[0]["phase"])
        net = old.main.newnet("TQD").eval().requires_grad_(False)
        net.load_state_dict(record["state" if k<3 else "tqd"])
        nets.append(net)
    model = v.model_for(ck[0]["phase"],PERIOD[ds],96)
    return x,s,y,mask,idx,nets,model,scale,ck


def water_data(ds,h,k,raw):
    stop,cut,end = w.SPLITS[k]
    saved = w.load(ds,h,k)
    scale = float(raw[:stop].mean())
    assert saved["scale"]==scale and stop<cut<end
    starts = w.grid(cut,end,h,test=k==3)
    assert starts[-1]+h<=end and starts[0]>=cut
    nets = [w.decode(p) for p in saved["params"]]
    x,s,y = w.windows(raw,starts,h,scale)
    phase = LASCFusion(24).fit(raw[:stop]/scale,np.ones(stop,dtype=bool))
    model = v.model_for(phase.coef,24,w.L)
    return x,s,y,np.ones_like(y,dtype=bool),torch.from_numpy(starts),nets,model,scale,None


def checkpoint_check(ds,h,seed,coef,raw,arch):
    job = (ds,h,seed)
    reference = compact.restore(arch,job,"six")
    np.testing.assert_allclose(coef[LABEL],reference.coef.numpy().reshape(-1),rtol=1.e-8,atol=1.e-10)
    path = compact.OUT/"windows"/(old.main.path_for(job).stem+".npz")
    with np.load(path) as prior:
        for k in ("truth","TQD",LABEL):
            np.testing.assert_array_equal(raw[k],prior[k])


def time_inference(model,net,x,s,idx,q):
    x,s,idx = x[:32],s[:32],idx[:32]
    def call(with_cal):
        b = net(x,s,q)[0].double()
        return model(x,s,b,idx,q) if with_cal else b
    result = []
    for cal in (False,True):
        for _ in range(12):
            call(cal)
        trials = []
        for _ in range(11):
            t = time.perf_counter()
            for _ in range(30):
                call(cal)
            trials.append((time.perf_counter()-t)*1000/30.)
        result.append(float(np.median(trials)))
    return result


def diagnostics(tag,y,raw,model,x,s,idx,q,base,scale,buffers):
    ds,h = tag["dataset"],tag["horizon"]
    for name in ("TQD",LABEL):
        p = raw[name]
        buffers["direct"].append(dict(**tag,variant=name,**vals(metrics(y,p))))
        for a in range(h):
            buffers["lead"].append(dict(**tag,lead=a+1,variant=name,**vals(metrics(y[:,a],p[:,a]))))
        if ds in PERIOD:
            for alpha,violation,cost in sla(aggregate(y),aggregate(p)):
                buffers["sla"].append(dict(**tag,variant=name,alpha=alpha,violation=violation,cost=cost))
    u,q,_ = model.bands(x,s,base,idx,q)
    weights = model.coef[0]+model.coef[1]/q[:,None]
    parts = (u*weights).numpy()*scale
    for a in range(h):
        p = parts[:,a]
        before = np.abs(y[:,a]-raw["TQD"][:,a])
        after = np.abs(y[:,a]-raw[LABEL][:,a])
        m = float(np.abs(y[:,a]).mean())
        buffers["contributions"].append(dict(**tag,lead=a+1,level_abs=np.abs(p[:,0]).mean()/m,
             anchor_abs=np.abs(p[:,1]).mean()/m,energy_abs=np.abs(p[:,2]).mean()/m,
             total_abs=np.abs(p.sum(1)).mean()/m,corrected_fraction=float(np.mean(after<before)),
             absolute_gain=(before-after).mean()/m))


def paths(ds,h):
    return OUT/"runs"/("%s_H%d"%(ds,h))


@torch.no_grad()
def job(ds,h):
    start = time.perf_counter()
    net_task = ds in PERIOD
    water = None if net_task else w.read_water(ds)
    dest = paths(ds,h)
    dest.mkdir(exist_ok=True,parents=True)
    buffers = {s:[] for s in ("results","direct","lead","coefficients","contributions","timing","checks")}
    if net_task:
        buffers["sla"] = []
    q = torch.arange(1,h+1).float()
    folds = [[] for _ in SEEDS]
    if net_task:
        arch = json.loads(compact.LOCK.read_text(encoding="utf8"))
        assert arch["source"]==compact.fingerprint()
    for k in range(4):
        data = net_data(ds,h,k) if net_task else water_data(ds,h,k,water)
        x,s,y,mask,idx,nets,model,scale,ck = data
        cached = v.bands(model,x,s,idx,h)
        for j,(seed,net) in enumerate(zip(SEEDS,nets)):
            tag = dict(dataset=ds,horizon=h,seed=seed)
            base = net(x,s,q)[0].double()
            if k<3:
                if net_task:
                    torch.testing.assert_close(base,ck[j]["pred"].double(),rtol=0.,atol=0.)
                estimates = v.fit(cached,base.numpy(),s,y,mask,net_task)
                folds[j].append(estimates)
                continue
            assert mask.all()
            coefs = v.combine(folds[j])
            for kind,row in coefs.items():
                buffers["coefficients"].append(dict(**tag,variant=kind,
                   coefficients=json.dumps(row.tolist()),season=json.dumps(model.season.coef.tolist()),
                   fold_estimates=json.dumps([d[kind].tolist() for d in folds[j]]) if kind in folds[j][0] else "[]"))
            raw = {"truth":(y*scale).astype("f") if net_task else y*scale}
            yr = raw["truth"]
            for condition in ("clean","random","block"):
                if condition=="clean":
                    xx,ss,c = x,s,cached
                else:
                    xx,ss = v.missing(x,s,idx,condition,seed)
                    c = v.bands(model,xx,ss,idx,h)
                pred = v.infer(model,coefs,net,xx,ss,idx,h,c,condition=="clean")
                if condition=="clean":
                    assert set(pred)==set(v.ALL)
                for name,p in pred.items():
                    value = (p*scale).astype("f" if net_task else "d")
                    raw[(condition+"_" if condition!="clean" else "")+name] = value
                    buffers["results"].append(dict(**tag,condition=condition,variant=name,windows=len(y),
                        targets=600 if net_task else y.size,missing_rate=1-float(ss.double().mean()),
                        **vals(score(ds,yr,value))))
            if net_task:
                checkpoint_check(ds,h,seed,coefs,raw,arch)
            if j==0:
                timing = time_inference(model,net,x,s,idx,q)
                buffers["timing"].append(dict(**tag,threads=torch.get_num_threads(),batch=32,
                 TQD_ms=timing[0],PGSC6_ms=timing[1],TQD_params=sum(p.numel() for p in net.parameters()),
                 phase=6,readout=6))
            diagnostics(tag,yr,raw,model,x,s,idx,q,base,scale,buffers)
            file = dest/("seed%d.npz"%seed)
            np.savez_compressed(file,indices=idx.numpy(),**raw)
            buffers["checks"].append(dict(**tag,windows=file.name,sha256=w.signature(file)))
        del cached
        print(ds,h,"done",k,round(time.perf_counter()-start,2),"s",flush=True)
    for name,rows in buffers.items():
        save(dest/(name+".csv"),rows)
    print(ds,h,"scores",np.mean([[r[m] for m in KEYS] for r in buffers["results"]
                                  if r["condition"]=="clean" and r["variant"]==LABEL],0),flush=True)


def study(stage):
    if stage in ("pgsc6-full-net","pgsc6-full","pgsc6-full-test"):
        for ds,h in TASKS[:4]:
            job(ds,h)
    if stage in ("pgsc6-full-water","pgsc6-full","pgsc6-full-test"):
        for ds,h in TASKS[4:]:
            job(ds,h)
    if stage in ("pgsc6-full-collect","pgsc6-full","pgsc6-full-test"):
        from exp.exp_pgsc6_collect import collect
        collect()
    elif stage not in ("pgsc6-full-net","pgsc6-full-water"):
        raise ValueError("Unknown PGSC-6 study stage "+stage)
