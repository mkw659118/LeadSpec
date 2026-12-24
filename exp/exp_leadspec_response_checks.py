"""Re-score all Table IV alternatives and a separate time range without tuning."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from exp import exp_leadspec_response_eval as e
from exp.exp_leadspec_arc_report import save

v, arc, old, MET = e.v, e.arc, e.old, e.MET
FILE_SHA = 'b6c4a9b5c1c60a98d08c5e7b85b4e404ddeafe60f9db95bd7c239dfbc75cec88'


def time_splits():
    fallback=Path.home()/"Documents"/"ChatGPT"/"网络流量时序预测"/"AbileneTM"/"derived"/"Abilene_realOD_24weeks.npz"
    source=Path(os.environ.get("ABILENE_FILE",str(fallback)))
    if arc.digest(source)!=FILE_SHA:
        raise ValueError("Unexpected weekly Abilene matrices")
    with np.load(source,allow_pickle=False) as ar:
        z=ar['real_od']
    baseline=old.backbone.dataset("abilene",5)
    np.testing.assert_allclose(z[:2].reshape(-1,12,12)[:3000,1,0]/3.e9,
                               baseline.values[:3000,0],atol=0.,rtol=1.e-6)
    keys=set()
    for ix in range(len(z)):
        seq=[x.tobytes() for x in z[ix]]
        matched=np.array([k in keys for k in seq])
        keys.update(seq)
        assert not matched[int(matched.sum()):].any() and len(set(seq))==len(seq)
        if ix<2:
            continue
        raw=z[ix,:,1,0]/3.e9
        yield "X%02d"%(ix+1),raw,max(96,int(matched.sum()))


def future(out,chosen):
    import csv
    ctx=arc.context()
    all_week=list(time_splits())
    weeks=[];scores=[]; totals=[]
    for h in (5,20):
        q=torch.arange(1,h+1).float()
        w=arc.read(out/('weights_abilene_H'+str(h)+'.json'))
        factor=old.backbone.dataset('abilene',h).factor
        heads=[arc.head('abilene',h,s,ctx) for s in v.SEEDS]
        true_parts=[];pred_parts={}
        for week,raw,start in all_week:
            data=SimpleNamespace(values=raw[:,None],observed=(np.isfinite(raw)&(raw>0))[:,None],
                                 history=96,horizon=h)
            x,seen,y,mask=old.block(data,start,len(raw),factor)
            if not mask.any():
                continue
            *_,used,avg=arc.alignment(mask,h,h)
            truth=raw[np.flatnonzero(used)+start].astype('f').astype('d')
            np.testing.assert_allclose(truth,avg(y*factor),atol=0.,rtol=2e-7)
            true_parts.append(truth)
            signals=e.matrices(x,seen,q,chosen)
            for i,net in enumerate(heads):
                prior,t=net(x,seen,q,return_base=True)
                preds=e.compute(t,seen,signals,q,w,i,factor)
                preds['published_config']=(prior.numpy()*factor).astype('f')
                preds['TQD']=(t.numpy()*factor).astype('f')
                for variant,pr in preds.items():
                    a=avg(pr)
                    pred_parts.setdefault((v.SEEDS[i],variant),[]).append(a)
                    weeks.append(dict(horizon=h,seed=v.SEEDS[i],week=week,variant=variant,
                              targets=len(truth),sa=float(abs(a-truth).sum()),ss=float(np.square(a-truth).sum()),
                              sya=float(abs(truth).sum()),sys=float(np.square(truth).sum())))
        truth=np.concatenate(true_parts)
        assert len(truth)==33882 and len(true_parts)==19
        for (s,k),ls in pred_parts.items():
            scores.append(dict(horizon=h,variant=k,seed=s,targets=len(truth),
                               **e.record(truth,np.concatenate(ls))))
        print('later Abilene',h,len(truth),'targets',flush=True)
    g=pd.DataFrame(scores)
    m=g.groupby(['horizon','variant'],as_index=False)[MET].mean()
    ref=e.get_df(arc.REFERENCE/'independent_summary.csv')
    for h in (5,20):
        a=ref[(ref.scope=='future')&(ref.H==h)&(ref.model=='asymmetric')].iloc[0]
        b=m[(m.horizon==h)&(m.variant=='published_config')].iloc[0]
        np.testing.assert_allclose(b[MET[:2]].values.astype(float),a[MET[:2]].values.astype(float),atol=2e-7,rtol=0.)
    save(pd.DataFrame(weeks),out/'weeks.csv')
    save(g,out/'future_per_seed.csv')
    save(m,out/'future.csv')

def by_time(x):
    a=np.zeros(len(x)+x.shape[1]-1,dtype=np.float64)
    d=np.zeros_like(a)
    for j,col in enumerate(x.T):
        a[j:j+len(x)] += col
        d[j:j+len(x)] += 1
    return (a/d).astype('f')


def pair_summary(out,ds):
    rows=[]
    for h in [5,20]:
        def arr(k):
            part=ds[(ds.horizon==h)&(ds.variant==k)]
            return part.groupby("seed")[MET].mean().sort_index().values
        a=arr("candidate")
        assert len(a)==10
        for k in ds.variant.unique():
            if k=='candidate':
                continue
            b=arr(k)
            gain=(1.-a.mean(0)[:2]/b.mean(0)[:2])*100
            wins=a[:,:2]<b[:,:2]
            rows.append(dict(horizon=h,control=k,NMAE_gain=gain[0],NRMSE_gain=gain[1],
                COS_delta=a[:,2].mean()-b[:,2].mean(),nmae_wins=wins[:,0].sum(),
                nrmse_wins=wins[:,1].sum(),both=wins.all(1).sum(),all_three=(wins.all(1)&(a[:,2]>b[:,2])).sum()))
    return pd.DataFrame(rows)


def check(out,chosen,grid):
    from layers.LeadSpecResponse import TrialCalibration
    ctx=arc.context()
    ds=e.get_df(out/"scores_per_seed.csv")
    sel=ds.set_index(["dataset","horizon","seed","variant"])
    assert sel.index.is_unique and len(ds)==40*(len(chosen)+len(e.EXTRAS)+len(e.ORIGINAL))
    count=0
    delta=0.
    for name,h in v.TASKS:
        d=old.backbone.dataset(name,h)
        x,seen,truth,mask=old.block(d,2400,3000,d.factor)
        assert mask.all()
        q=torch.arange(1,h+1).float()
        y=by_time((truth*d.factor).astype('f'))
        for i,s in enumerate(v.SEEDS):
            tag=old.code(name,h,s)
            with np.load(out/"predictions"/(tag+".npz"),allow_pickle=False) as ar:
                predictions={k:ar[k] for k in ar.files}
            with np.load(v.RELEASED/"windows"/(tag+".npz"),allow_pickle=False) as ar:
                predictions.update({k:ar[ref] for k,ref in e.ORIGINAL.items() if k!='TQD'})
            with arc.load_grid(name,h,s,ctx) as ar:
                predictions["TQD"]=ar["TQD"]
            for k,pr in predictions.items():
                row=sel.loc[(name,h,s,k),MET].values
                diff=np.abs(row-old.prior.metrics(y,by_time(pr)))
                delta=max(delta,np.max(diff))
                count+=len(MET)
            for k,(family,fix,c,r) in chosen.items():
                if family=="arc" and not fix and c==4 and r==.003:
                    np.testing.assert_allclose(predictions[k],predictions["arc_r003"],rtol=5e-6,atol=1e-10)
    if delta>1e-6:
        raise AssertionError(delta)
    for key in ['scores','direct','future']:
        per=e.get_df(out/(key+'_per_seed.csv'))
        summary=e.get_df(out/(key+'.csv'))
        np.testing.assert_allclose(per.groupby(['horizon','variant'])[MET].mean().values,
                                   summary.set_index(['horizon','variant']).sort_index()[MET].values,atol=1.e-9,rtol=0.)
        pair=pair_summary(out,per)
        save(pair,out/(key+"_contrasts.csv"))
    paths=[out/'locked.json',out/'scores.csv',out/'future.csv',out/'direct.csv',out/'lead.csv',
           Path(__file__),Path(e.__file__)]
    paths+=sorted((out/'predictions').glob('*.npz'))+sorted(out.glob('weights_*.json'))
    old.write_json(out/'verified.json',dict(status="pass",metrics=count,max_error=float(delta),
                         later_targets=33882,week_file=FILE_SHA,
                         hashes={str(p.relative_to(out) if out in p.parents else p.relative_to(arc.ROOT)):arc.digest(p) for p in paths}))
    print("verified",count,"max difference",delta)
    print(e.get_df(out/"scores.csv").round(6).to_string(index=False))

