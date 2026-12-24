"""Secondary diagnosis. Do the aggregation gains survive validation limits on early errors?"""
import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from exp import exp_leadspec_shared as study
from exp import exp_leadspec_response_checks as chk
from exp.exp_leadspec_arc_report import save
from layers.LeadSpecResponse import TrialCalibration

v,e,old,arc = study.v, study.e, study.old, study.arc
MET=['NMAE','NRMSE']
COL=['aggregate_a','aggregate_r','direct_a','direct_r','first_a','first_r']
CFG=study.CFG+['bounded']
PLAN=dict(
    purpose="Post-hoc sensitivity after observing large first-step errors. No change to the locked study.",
    choice="Within shared and dynamic responses, choose one configuration across tasks by validation only. "
    "Require both first-step and unaggregated errors no higher than released ARC in each horizon's "
    "mean across networks and seeds. Minimize the mean of validation aggregate error ratios to released ARC.",
    candidates="Use stored validation weights for all c, lambda, penalties and response schedules. "
    "Also test projections onto the per-window range of the temporal prediction, reference and latest value.",
    scope="Diagnostic in the previously used main splits only. No new fit or new independent evaluation.")


def forecast(x,seen,t,q,band,w,scale,bounded):
    z=v.design(seen,t,band,q)
    p=t.numpy()+z@w
    if bounded:
        a,b=t.numpy(),band[0].numpy()
        last=x[:,-1:].numpy()
        lo=np.minimum(np.minimum(a,b),last)
        hi=np.maximum(np.maximum(a,b),last)
        p=np.clip(p,lo,hi)
    return (np.maximum(p,0.)*scale).astype('f')


def multi(y,p,mask,avg):
    first=mask[:,0]
    return np.array([*old.prior.metrics(avg(y).astype('f'),avg(p).astype('f'))[:2],
                     *old.prior.metrics(y[mask],p[mask])[:2],
                     *old.prior.metrics(y[first,0],p[first,0])[:2]])


def validation(out,grid,ctx):
    tab=[]
    for ds,h in v.TASKS:
        data=old.backbone.dataset(ds,h)
        x,seen,y,m=old.block(data,2100,2400,data.factor)
        q=torch.arange(1,h+1).float()
        *_,avg=arc.alignment(m,h,h)
        truth=(y*data.factor).astype('f')
        tag=ds+'_H'+str(h)
        g=grid[(grid.dataset==ds)&(grid.horizon==h)]
        with np.load(study.RES/tag/'valid_tqd.npz') as tqd:
            ts={s:torch.from_numpy(tqd[str(s)]) for s in v.SEEDS}
        base_ref=TrialCalibration('arc',4,False).signals(x,q)
        ref={}
        for s,t in ts.items():
            p=forecast(x,seen,t,q,base_ref,ctx["reference"][ds,h,s],data.factor,False)
            ref[s]=multi(truth,p,m,avg)
        for (family,fixed,c),group in g.groupby(['family','fixed','c']):
            refband=TrialCalibration(family,c,fixed).signals(x,q)
            for row in group.itertuples():
                w=np.array([row.w0,row.w1,row.w2,row.w3])
                for bounded in (False,True):
                    p=forecast(x,seen,ts[row.seed],q,refband,w,data.factor,bounded)
                    vals=multi(truth,p,m,avg)
                    if not bounded:
                        if max(abs(vals[:2]-[row.NMAE,row.NRMSE]))>1.e-6:
                            raise ValueError("Mismatch with cached validation")
                    rec=dict(dataset=ds,horizon=h,seed=row.seed,penalty=row.penalty,family=family,
                        fixed=fixed,c=c,ridge=row.ridge,bounded=bounded,
                        objective=float(np.mean(vals[:2]/ref[row.seed][:2])))
                    rec.update(dict(zip(COL,vals)))
                    rec.update(dict(zip(['ref_'+k for k in COL],ref[row.seed])))
                    tab.append(rec)
        print("screened",ds,h,len(g)*2,flush=True)
    df=pd.DataFrame(tab)
    ref_names=['ref_'+k for k in COL]
    summary=df.groupby(CFG+['horizon'],as_index=False)[COL+ref_names+['objective']].mean()
    summary['passes']=(summary[COL[2:]].values<=summary[ref_names[2:]].values+1.e-10).all(1)
    save(summary,out/'screen.csv')


def select(out):
    d=e.get_df(out/'screen.csv')
    a=d.groupby(CFG,as_index=False).agg({'objective':'mean','passes':'all'}).sort_values('objective')
    feasible=a[a.passes]
    best=feasible.drop_duplicates(['fixed','bounded'])
    chosen={}
    for row in best.itertuples():
        label=('shared' if row.fixed else 'dynamic')+('_bounded' if row.bounded else '')
        chosen[label]=[row.penalty,row.family,row.fixed,row.c,row.ridge,row.bounded]
    first=next(iter(chosen),None)
    obj=dict(best=first,selected=chosen,screen_hash=arc.digest(out/'screen.csv'),code=arc.digest(Path(__file__)))
    if not (out/'selection.json').exists():
        old.write_json(out/'selection.json',obj)
    assert arc.read(out/'selection.json')==obj
    print('eligible',len(feasible),'of',len(a),json.dumps(obj))
    return chosen


def evaluate(out,grid,ctx,choices):
    rows=[]
    for ds,h in v.TASKS:
        q=torch.arange(1,h+1).float()
        data=old.backbone.dataset(ds,h)
        x,seen,y,m=old.block(data,2400,3000,data.factor)
        *_,avg=arc.alignment(m,h,h)
        truth=(y*data.factor).astype("f")
        refs={}
        for k,(penalty,family,fix,c,r,bound) in choices.items():
            w=e.select_w(grid[grid.penalty==penalty],ds,h,{k:[family,fix,c,r]})[k]
            refs[k]=TrialCalibration(family,c,fix).signals(x,q),w,bound
        for i,seed in enumerate(v.SEEDS):
            label=old.code(ds,h,seed)+".npz"
            with arc.load_grid(ds,h,seed,ctx) as base, np.load(v.RELEASED/'windows'/label) as oldarc, np.load(out.parent/'predictions'/label) as main:
                t=torch.from_numpy(base['TQD'].astype("d")/data.factor)
                pred={'TQD':base['TQD'],'published_config':oldarc[arc.NAME],
                      'old_fixed':oldarc['fixed_band'],'candidate':main['candidate']}
                pred.update({k:forecast(x,seen,t,q,band,w[i],data.factor,b) for k,(band,w,b) in refs.items()})
                for k,p in pred.items():
                    row=dict(dataset=ds,horizon=h,seed=seed,variant=k)
                    row['COS']=old.prior.metrics(chk.by_time(truth),chk.by_time(p))[2]
                    row.update(dict(zip(COL,multi(truth,p,m,avg))))
                    rows.append(row)
    df=pd.DataFrame(rows)
    save(df,out/'test_per_seed.csv')
    summ=df.groupby(['horizon','variant'],as_index=False)[COL+['COS']].mean()
    save(summ,out/'test.csv')
    print(summ.round(6).to_string(index=False))


@torch.no_grad()
def run(config):
    torch.set_num_threads(1)
    root=Path(config.output_dir).resolve()
    assert arc.read(root/'verified.json')['status']=='pass'
    out=root/'guard'
    out.mkdir(exist_ok=True)
    if not (out/'plan.json').exists():
        old.write_json(out/'plan.json',PLAN)
    assert arc.read(out/'plan.json')==PLAN
    grid,_=study.rank(root)
    ctx=arc.context()
    if not (out/'screen.csv').exists():
        validation(out,grid,ctx)
    choices=select(out)
    if not (out/'test.csv').exists():
        evaluate(out,grid,ctx,choices)
    else:
        print(e.get_df(out/'test.csv').round(6).to_string(index=False))

