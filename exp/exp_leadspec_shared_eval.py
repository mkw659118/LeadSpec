"""Matched shared-reference ablations and time transfer with the frozen grid choice."""
from pathlib import Path
from types import SimpleNamespace
import os

import torch
import numpy as np
import pandas as pd
from exp import exp_leadspec_shared as s
from exp import exp_leadspec_response_checks as checks
from exp.exp_leadspec_arc_report import save
from exp.exp_pgsc6_variants import fit_readouts
from modules.LeadSpecARC import assemble
from layers.LeadSpecResponse import TrialCalibration

v,e,arc,old,MET=s.v,s.e,s.arc,s.old,s.MET


def estimate(ds,h,chosen,grid,data,ctx):
    q=torch.arange(1,h+1).float()
    weights={}
    for variant,(reg,f,isfixed,c,r) in chosen.items():
        w=e.select_w(grid[grid.penalty==reg],ds,h,{variant:[f,isfixed,c,r]})
        weights.update(w)
    _,family,fixed,c,r=chosen['candidate']
    assert fixed
    saved=arc.read(v.RELEASED/'fit.json')['jobs']
    weights['old_fixed']=np.array([saved[old.code(ds,h,j)]['weights']['fixed_band'] for j in v.SEEDS])
    items={seed:[] for seed in v.SEEDS}
    for x,seen,y,mask,tt in v.inputs(ds,h,ctx,data):
        shared=TrialCalibration(family,c,True).signals(x,q)
        dyn=TrialCalibration(family,c,False).signals(x,q)
        mean=e.moving(x,q)
        for seed,t in tt.items():
            z=s.standard(v.design(seen,t,shared,q))
            m=s.standard(v.design(seen,t,mean,q))
            d=v.design(seen,t,dyn,q)
            def solve(mat):
                return fit_readouts(mat,y,t.numpy(),mask,True,[r])[0]
            def pair(mat):
                return assemble(solve(mat[:,:,::2]),solve(mat))
            level,local,joint=solve(z[:,:,::2]),solve(z[:,:,1::2]),solve(z)
            items[seed].append(dict(
                candidate=s.raw(assemble(level,joint),h),
                joint=s.raw(joint,h),
                level_only=s.raw(np.column_stack((level,np.zeros(2))).ravel(),h),
                local_only=s.raw(np.column_stack((np.zeros(2),local)).ravel(),h),
                separate=s.raw(np.column_stack((level,local)).ravel(),h),
                reverse=s.raw(np.column_stack((joint[::2],local)).ravel(),h),
                last=s.raw(np.repeat(solve(z[:,:,0::2]+z[:,:,1::2]),2),h),
                flat=np.r_[pair(z[:,:,:2]),0.,0.],
                fixed_flat=np.r_[pair(d[:,:,:2]),0.,0.],
                moving=s.raw(pair(m),h)))
    for k in ('candidate',*e.EXTRAS):
        coeffs=np.stack([np.mean([fw[k] for fw in items[seed]],axis=0) for seed in v.SEEDS])
        if k=='candidate':
            np.testing.assert_allclose(weights[k],coeffs,atol=1.e-10,rtol=0.)
        weights[k]=coeffs
    return {k:np.array(w).tolist() for k,w in weights.items()}


def filters(chosen):
    cfg={k:row[1:] for k,row in chosen.items()}
    # Reuse the same response helper as the initial study. Here "flat" has
    # a shared background. The second constant-weight row uses a dynamic one.
    cfg['fixed_flat']=cfg['dynamic']
    cfg['old_fixed']=['arc',True,4,.03]
    return cfg


def scores(out,chosen,grid):
    arc.check_files(v.RELEASED)
    ctx=arc.context()
    folder=out/'predictions'
    folder.mkdir(exist_ok=True)
    by_split={k:[] for k in ['scores','direct','lead']}
    for ds,h in v.TASKS:
        data=old.backbone.dataset(ds,h)
        q=torch.arange(1,h+1).float()
        f=out/('weights_'+ds+'_H'+str(h)+'.json')
        if not f.exists():
            old.write_json(f,estimate(ds,h,chosen,grid,data,ctx))
        weights=arc.read(f)
        x,seen,y,mask=old.block(data,2400,3000,data.factor)
        assert mask.all()
        sig=e.matrices(x,seen,q,filters(chosen))
        truth=(y*data.factor).astype('f')
        for i,seed in enumerate(v.SEEDS):
            tag=old.code(ds,h,seed)
            with arc.load_grid(ds,h,seed,ctx) as ar:
                np.testing.assert_array_equal(truth,ar['truth'])
                base=ar['TQD']
            with np.load(v.RELEASED/'windows'/(tag+'.npz'),allow_pickle=False) as ar:
                released=ar[arc.NAME]
                previous=ar["fixed_band"]
            t=torch.from_numpy(base.astype('d')/data.factor)
            dest=folder/(tag+'.npz')
            if not dest.exists():
                pred=e.compute(t,seen,sig,q,weights,i,data.factor)
                np.testing.assert_allclose(pred['old_fixed'],previous,rtol=1.e-5,atol=1.e-10)
                np.savez_compressed(dest,**pred)
            with np.load(dest,allow_pickle=False) as ar:
                pred={k:ar[k] for k in ar.files}
            pred.update(TQD=base,published_config=released)
            for k,p in pred.items():
                assert np.isfinite(p).all() and (p>=0).all()
                tagrow=dict(dataset=ds,horizon=h,seed=seed,variant=k)
                by_split["scores"].append(dict(**tagrow,**e.record(old.prior.aggregate(truth),old.prior.aggregate(p))))
                by_split["direct"].append(dict(**tagrow,**e.record(truth,p)))
                if k in ("candidate","dynamic","coef","old_fixed","TQD","published_config"):
                    for j in range(h):
                        by_split['lead'].append(dict(**tagrow,lead=j+1,**e.record(truth[:,j],p[:,j])))
        print('shared',ds,h,flush=True)
    for key,rows in by_split.items():
        df=pd.DataFrame(rows)
        save(df,out/(key+'_per_seed.csv'))
        by=['horizon','variant']+(['lead'] if key=='lead' else [])
        save(df.groupby(by,as_index=False)[MET].mean(),out/(key+'.csv'))
        if key=='scores':
            save(df.groupby(['dataset',*by],as_index=False)[MET].mean(),out/'per_dataset.csv')


def tail(out,chosen):
    # X02 never enters fitting, selection, or the X03+ comparison.
    fallback=Path.home()/"Documents"/"ChatGPT"/"网络流量时序预测"/"AbileneTM"/"derived"/"Abilene_realOD_24weeks.npz"
    p=Path(os.environ.get("ABILENE_FILE",str(fallback)))
    if arc.digest(p)!=checks.FILE_SHA:
        raise ValueError("Changed reference")
    with np.load(p,allow_pickle=False) as ar:
        z=ar["real_od"][:2]
    raw=z[1,:,1,0]/3.e9
    start=3000-z.shape[1]
    assert start>=96 and len(raw)-start==1032
    past={row.tobytes() for row in z.reshape(-1,12,12)[:3000]}
    assert all(row.tobytes() not in past for row in z[1,start:])
    ctx=arc.context()
    rows=[]
    for h in (5,20):
        q=torch.arange(1,h+1).float()
        factor=old.backbone.dataset('abilene',h).factor
        data=SimpleNamespace(values=raw[:,None],observed=(np.isfinite(raw)&(raw>0))[:,None],
                             history=96,horizon=h)
        x,seen,y,mask=old.block(data,start,len(raw),factor)
        if not mask.any():
            raise ValueError("No valid X02 targets")
        *_,used,avg=arc.alignment(mask,h,h)
        truth=raw[np.flatnonzero(used)+start].astype('f').astype('d')
        np.testing.assert_allclose(truth,avg(y*factor),rtol=2e-7,atol=0.)
        weights=arc.read(out/('weights_abilene_H'+str(h)+'.json'))
        sig=e.matrices(x,seen,q,filters(chosen))
        savepred={}
        for i,seed in enumerate(v.SEEDS):
            net=arc.head('abilene',h,seed,ctx)
            prior,t=net(x,seen,q,return_base=True)
            pred=e.compute(t,seen,sig,q,weights,i,factor)
            pred.update(TQD=(t.numpy()*factor).astype('f'),published_config=(prior.numpy()*factor).astype('f'))
            for k,prediction in pred.items():
                a=avg(prediction)
                savepred.setdefault(k,[]).append(a)
                rows.append(dict(horizon=h,seed=seed,variant=k,targets=len(truth),**e.record(truth,a)))
        np.savez_compressed(out/('tail_H'+str(h)+'.npz'),truth=truth,index=np.flatnonzero(used)+3000,**savepred)
        print('X02 tail H',h,len(truth),'valid targets',flush=True)
    df=pd.DataFrame(rows)
    save(df,out/'tail_per_seed.csv')
    save(df.groupby(['horizon','variant'],as_index=False)[MET].mean(),out/'tail.csv')


def verify(out,chosen,grid):
    ds=e.get_df(out/'scores_per_seed.csv')
    ref=ds.set_index(['dataset','horizon','seed','variant'])
    assert ref.index.is_unique
    delta=0.
    n=0
    ctx=arc.context()
    for net,h in v.TASKS:
        w=arc.read(out/('weights_'+net+'_H'+str(h)+'.json'))
        for k,(reg,f,fix,c,r) in chosen.items():
            z=e.select_w(grid[grid.penalty==reg],net,h,{k:[f,fix,c,r]})[k]
            np.testing.assert_allclose(w[k],z,rtol=0.,atol=1e-10)
        for i,seed in enumerate(v.SEEDS):
            name=old.code(net,h,seed)
            with arc.load_grid(net,h,seed,ctx) as ar:
                truth=checks.by_time(ar['truth'])
                pp={'TQD':ar['TQD']}
            with np.load(v.RELEASED/'windows'/(name+'.npz')) as ar:
                pp['published_config']=ar[arc.NAME]
            with np.load(out/'predictions'/(name+'.npz')) as ar:
                pp.update({k:ar[k] for k in ar.files})
            for variant,a in pp.items():
                p=checks.by_time(a)
                actual=np.array(old.prior.metrics(truth,p))
                current=ref.loc[(net,h,seed,variant),MET].values
                delta=max(delta,float(np.max(abs(current-actual))))
                n+=len(MET)
    assert delta<1.e-6 and n==len(ds)*3
    for src in ['scores','direct','future','tail']:
        raw=e.get_df(out/(src+'_per_seed.csv'))
        agg=e.get_df(out/(src+'.csv'))
        np.testing.assert_allclose(agg.set_index(['horizon','variant']).sort_index()[MET].values,
                                   raw.groupby(['horizon','variant'])[MET].mean().values,rtol=0.,atol=1e-10)
        save(checks.pair_summary(out,raw),out/(src+'_contrasts.csv'))
    paths=[Path(__file__),out/'locked.json',out/'scores.csv',out/'future.csv',out/'direct.csv',out/'lead.csv',out/'tail.csv']
    paths+=sorted((out/'predictions').glob('*.npz'))+sorted(out.glob('weights_*.json'))+sorted(out.glob('tail*.npz'))
    old.write_json(out/'verified.json',dict(status='pass',main_replayed_metrics=n,max_abs_diff=delta,
         hashes={str(j.relative_to(out) if out in j.parents else j.relative_to(arc.ROOT)):arc.digest(j) for j in paths}))
    print('Shared reference scores independently checked',n,delta)


def evaluate(out,chosen,grid,stage):
    if stage=='full':
        if not (out/'per_dataset.csv').exists() or not (out/'lead.csv').exists():
            scores(out,chosen,grid)
        if not (out/'future.csv').exists():
            checks.future(out,filters(chosen))
        if not (out/'tail.csv').exists():
            tail(out,chosen)
    verify(out,chosen,grid)

