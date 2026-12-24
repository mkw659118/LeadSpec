"""Paired temporal uncertainty, lead-by-lead checks and calibration diagnostics.
No model fitting. All experimental inputs are read from the signed prediction files.
"""
import numpy as np
import pandas as pd

from configs.LeadSpecConfig import DATASETS, HORIZONS
from exp.exp_calibration_report import (ALL, ARCHIVE, CORE, ERR, GRID, KEY, MAIN, METRICS, NEW,
                                        SEEDS, _aggregate, _metrics, load, read, ref, save)
from exp.exp_calibration_study import weight

REPS = 3000
STATES = ("low","medium","high")
INTERVALS = (96,48)


def counts(n, block, ds, h):
    rng = np.random.default_rng([2026, DATASETS.index(ds), h, n, block])
    start = rng.integers(0,n,(REPS,(n+block-1)//block))
    indices = ((start[:,:,None]+np.arange(block)) % n).reshape(REPS,-1)[:,:n]
    return np.vstack([np.ones(n),np.array([np.bincount(a,minlength=n) for a in indices])])


def boot(y,p,w):
    # [models,seeds,origins,leads]. Retain every seed and lead in each time block.
    nmod,nseed,n,h = p.shape
    e = (p-y).reshape(nmod*nseed,n,h)
    a = (w@abs(e).sum(-1).T)/((w@abs(y).sum(-1))[:,None]+1e-8)
    b = np.sqrt(w@(e**2).sum(-1).T)/(np.sqrt(w@(y**2).sum(-1))[:,None]+1e-8)
    score = np.stack([a,b],-1).reshape(len(w),nmod,nseed,2).mean(2)
    score[w.sum(1)==0] = np.nan
    return score


def intervals(rows, dataset_scores, h, block, scope):
    for ds,sc in [*dataset_scores.items(), ("mean",np.mean(list(dataset_scores.values()),axis=0))]:
        for m in MAIN:
            for k in ALL:
                if k == m:
                    continue
                diff = 100*(1-sc[:,ALL.index(m)]/sc[:,ALL.index(k)])
                valid = np.isfinite(diff[1:]).all(1)
                lower,upper = np.quantile(diff[1:][valid],[.025,.975],axis=0)
                row = dict(dataset=ds,horizon=h,scope=scope,block=block,model=m,control=k,
                           core=k in CORE[m],usable=int(valid.sum()))
                for j,label in enumerate(ERR):
                    row[label+"_pct"] = diff[0,j]
                    row[label+"_lo"] = lower[j]
                    row[label+"_hi"] = upper[j]
                rows.append(row)


def volatility(ds,h):
    """Replicate the previous full-history origin split. The latest training input ends at 2099."""
    raw = ref.backbone.dataset(ds,h)
    v,obs = raw.values[:,0],raw.observed[:,0].astype(bool)
    def histories(origins):
        idx = origins[:,None]-np.arange(96,0,-1)
        seen = obs[idx]
        last = np.maximum.accumulate(np.where(seen,np.arange(96),-1),axis=1)
        x = np.where(last>=0,np.take_along_axis(v[idx]/raw.factor,last.clip(0),axis=1),0.)
        return x.astype("f").astype(float),seen
    train,seen = histories(np.arange(96,2101))
    test,ok = histories(np.arange(2400,3001-h))
    if not ok.all():
        raise ValueError("Missing testing histories")
    train = train[seen[:,-1] & (seen.sum(1)>=2)]
    cuts = np.quantile(np.log1p(train).std(1),[1/3,2/3])
    vv = np.log1p(test).std(1)
    labels = np.asarray(STATES)[np.searchsorted(cuts,vv,side="left")]
    return test,raw.factor,labels,vv,cuts


def batches(out, ds, h, prefix=""):
    arrays = []
    for seed in SEEDS:
        file = ref.code(ds,h,seed)+".npz"
        with np.load(ARCHIVE/"windows"/file) as a, np.load(out/"windows"/file) as b:
            if arrays:
                np.testing.assert_array_equal(y,a["truth"])
            y = a["truth"]
            arrays.append(np.stack([(b if k in NEW else a)[prefix+k] for k in ALL]))
    return y.astype(float),np.stack(arrays,axis=1).astype(float)


def paired_seed(out):
    scores = read(out,"per_seed")
    rows = []
    for (ds,h,seed,c),data in scores.groupby(KEY+["condition"]):
        a = data.set_index("variant")[ERR]
        for m in MAIN:
            win = (a.loc[m] < a).all(axis=1)
            components = ["last_only","no_anchor" if m=="hier" else "incr_only"]
            rows.append(dict(dataset=ds,horizon=h,seed=seed,condition=c,model=m,
                             both_vs_LeadSpec=int(win["LeadSpec"]),both_vs_TQD=int(win["TQD"]),
                             both_vs_two_single=int(win[components].all()),
                             both_vs_core=int(win[list(CORE[m])].all()),
                             both_vs_core_and_LeadSpec=int(win[list(CORE[m])+["LeadSpec"]].all())))
    data = pd.DataFrame(rows)
    save(out,"joint_seed",data)
    cols = list(data.columns[5:])
    data["pairs"] = 1
    save(out,"joint",pd.concat([g.groupby(["dataset","horizon","condition","model"])[["pairs"]+cols]
                                .sum().reset_index() for g in (data,data.assign(dataset="mean"))]))


def coefficients(rows,jobs,old,ds,h,x,scale):
    q = np.arange(1,h+1,dtype=float)
    for seed in SEEDS:
        tag = ref.code(ds,h,seed)
        rec = jobs[tag]
        u,v = rec["weights"]["hier"][::2],rec["weights"]["hier"][1::2]
        a,b = rec["weights"]["incr"][::2],rec["weights"]["incr"][1::2]
        orig = old[tag]["weights"]["LeadSpec"]
        rho = np.array(rec["rho"]["dynamic"])
        alpha,beta = weight(orig[::2],q),weight(orig[1::2],q)
        effective = {"hier":(weight(u,q)*(1-weight(v,q)),weight(v,q)),
                     "incr":(weight(a,q)-weight(b,q)*rho,weight(b,q)),
                     "LeadSpec":(beta,alpha-beta)}
        with np.load(ARCHIVE/"windows"/(tag+".npz")) as z:
            t = z["TQD"].astype(float)/scale
        # Independent DCT endpoint reconstruction for test-set projection diagnostics only.
        k = np.arange(1,97)
        omega = np.pi*k[:-1]/96
        basis = np.cos((k[:,None]-.5)*omega)*np.sqrt(2/96)
        logx = np.log1p(x)
        mu = logx.mean(1,keepdims=True)
        slow = np.expm1(mu+(logx-mu)@((basis*basis[-1])@(1/(1+(4*omega[:,None]*q)**2)))).clip(0)
        d,r = x[:,-1:]-t,slow-t
        new = r-d*rho
        def cosine(p):
            return (d*p).sum(0)/(np.sqrt((d*d).sum(0)*(p*p).sum(0))+1e-12)
        before,after = cosine(r),cosine(new)
        for i in range(h):
            row = dict(dataset=ds,horizon=h,seed=seed,lead=i+1,rho=rho[i],
                       test_cos_DR=before[i],test_cos_DI=after[i],
                       hier_first=weight(u,q)[i],incr_explicit=weight(a,q)[i])
            for m,(wd,wr) in effective.items():
                row[m+"_D"],row[m+"_R"] = wd[i],wr[i]
            rows.append(row)


def analyze(out):
    paired_seed(out)
    jobs = load(out,"fit")["jobs"]
    old = load(ARCHIVE,"fit")["jobs"]
    split,events,scores,curves,stats = [],[],[],[],[]
    for h in HORIZONS:
        bundles = {}
        for ds in DATASETS:
            x,scale,state,vv,cuts = volatility(ds,h)
            for i,g in enumerate(state):
                split.append(dict(dataset=ds,horizon=h,first_target=2400+i,volatility=vv[i],state=g,
                                  low=cuts[0],high=cuts[1]))
            coefficients(stats,jobs,old,ds,h,x,scale)
            y,p = batches(out,ds,h)
            _,bp = batches(out,ds,h,"block_")
            def clock(arr):
                return np.array([[_aggregate(v) for v in a] for a in arr],float)[:,:,:,None]
            bundles[ds] = y,p,state,_aggregate(y).astype(float)[:,None],clock(p),clock(bp)
            for i,name in enumerate(ALL):
                for j,seed in enumerate(SEEDS):
                    tag = dict(dataset=ds,horizon=h,seed=seed,variant=name)
                    def item(mask):
                        return dict(zip(METRICS,_metrics(y[mask],p[i,j][mask])))
                    scores.append(dict(**tag,scope="direct",origins=len(y),**item(slice(None))))
                    for st in STATES:
                        mask = state==st
                        scores.append(dict(**tag,scope=st,origins=int(mask.sum()),**item(mask)))
                    for step in range(h):
                        values = _metrics(y[:,step],p[i,j,:,step])
                        curves.append(dict(**tag,lead=step+1,origins=len(y),**dict(zip(METRICS,values))))
        for block in INTERVALS:
            groups = {k:{} for k in ("clean","block","direct",*STATES)}
            for ds,(y,p,state,ya,pa,pb) in bundles.items():
                wt = counts(600,block,ds,h)
                wo = counts(len(y),block,ds,h)
                groups["clean"][ds] = boot(ya,pa,wt)
                groups["block"][ds] = boot(ya,pb,wt)
                groups["direct"][ds] = boot(y,p,wo)
                for st in STATES:
                    mask = state==st
                    groups[st][ds] = boot(y[mask],p[:,:,mask],wo[:,mask])
            for scope,ds_scores in groups.items():
                intervals(events,ds_scores,h,block,scope)
            print("time blocks",h,block,flush=True)
    save(out,"state_labels",pd.DataFrame(split))
    frame = pd.DataFrame(events)
    # Row zero of each time bootstrap must recover the original pairwise results.
    a = frame.query("block==96 and scope in ['clean','block']").rename(columns={"scope":"condition"})
    keys = ["dataset","horizon","condition","model","control"]
    b = read(out,"comparison")
    for k in ("NMAE_pct","NRMSE_pct"):
        np.testing.assert_allclose(a.set_index(keys)[k].sort_index(),b.set_index(keys)[k].sort_index(),
                                   atol=1e-10, rtol=1e-10)
    save(out,"intervals",frame)
    for name,rows,key in (("state",scores,"scope"),("lead",curves,"lead")):
        f = pd.DataFrame(rows)
        save(out,name+"_seed",f)
        keys = ["dataset","horizon",key,"variant"]
        summary = pd.concat([d.groupby(keys,as_index=False)[METRICS].mean()
                             for d in (f,f.assign(dataset="mean"))],ignore_index=True)
        save(out,name+"_summary",summary)
        t = summary.set_index(keys[:-1]+["variant"])[ERR]
        drops = []
        for m in MAIN:
            for k in ALL:
                if k==m:
                    continue
                rel = 100*(1-t.xs(m,level="variant")/t.xs(k,level="variant"))
                rel = rel.add_suffix("_pct").reset_index()
                drops.append(rel.assign(model=m,control=k))
        save(out,name+"_comparison",pd.concat(drops,ignore_index=True))
    save(out,"effective_coefficients",pd.DataFrame(stats))
    base = ref.ROOT/"exp"
    hashes = {name: ref.sign(base/name) for name in ("exp_calibration_report.py","exp_calibration_analysis.py")}
    ref.write_json(out/"analysis.json",dict(analysis_code=hashes,study_verification=ref.sign(out/"verified.json"),
                   bootstrap_reps=REPS,block_lengths=INTERVALS,leads=len(curves),state_and_direct=len(scores),
                   metrics={path.name:ref.sign(path) for path in sorted(out.glob("*.csv"))}))
    print("completed",len(curves),"lead scores,",len(scores),"state/direct scores",flush=True)
