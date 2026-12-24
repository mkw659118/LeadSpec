"""Follow-up to the frozen response study. Change the penalty on the 4 readout coefficients."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from exp import exp_leadspec_response as v
from exp import exp_leadspec_response_eval as e
from layers.LeadSpecResponse import TrialCalibration
from exp.exp_leadspec_arc_report import save

arc,old,MET = v.arc,v.old,v.MET
RES=arc.ROOT/'results/leadspec_response'
TASKS,SEEDS=v.TASKS,v.SEEDS
FAM=("arc","geometric")
RIDGE=(.0003,.001,*v.LAM)
CFG=["penalty",*v.CONFIG]
PLAN=dict(stage="Exploratory follow-up. The original test and X03+ ARC results were previously inspected.",
          primary="Shared frequency reference, asymmetric lead-dependent coefficients with mean-square weight penalty.",
          comparator="Same dynamic filters. Both coefficient and weight penalties use the identical grid.",
          selection=v.PLAN['selection'], c=v.CS,penalties=RIDGE,shapes=FAM,folds=old.FOLDS,
          tests="Report default test, direct windows, X03+ and additionally X02 positions 3000:4032 previously "
                "excluded, no crossing the week boundary. All three metrics on both horizons. No reselection.")


def standard(z):
    # Mean-square penalty on w(h) via the orthonormal basis 1, (1/h - mu)/sd.
    h=z.shape[1]
    inv=1./np.arange(1.,h+1.)
    if h<2:
        raise ValueError("Two or more leads required")
    return np.concatenate([z[:,:,:2],z[:,:,:2]*((inv-inv.mean())/inv.std())[None,:,None]],axis=2)


def raw(w,h):
    # Return to the original basis, so no new inference-time parameters appear.
    inv=1./np.arange(1.,h+1.)
    a,b=np.asarray(w).reshape(2,-1)
    return np.r_[a-inv.mean()*b/inv.std(),b/inv.std()]


def stamp(out):
    out.mkdir(exist_ok=True,parents=True)
    plan=out/'plan.json'
    if not plan.exists():
        if list(out.iterdir()):
            raise FileExistsError(out)
        old.write_json(plan,PLAN)
    if arc.read(plan)!=json.loads(json.dumps(PLAN)):
        raise ValueError("Changed design")
    if not (RES/'locked.json').exists():
        raise FileNotFoundError("First run the leadspec-response validation and lock stages.")


def validate(out):
    _,archive=e.lock(RES)
    ctx=arc.context()
    for ds,h in TASKS:
        q=torch.arange(1,h+1).float()
        tag=ds+'_H'+str(h)
        data=old.backbone.dataset(ds,h)
        blocks=v.inputs(ds,h,ctx,data)
        x,seen,y,m=old.block(data,2100,2400,data.factor)
        *_,avg=arc.alignment(m,h,h)
        truth=avg((y*data.factor).astype('f')).astype('f')
        with np.load(RES/tag/'valid_tqd.npz',allow_pickle=False) as f:
            baselines={s:torch.from_numpy(f[str(s)]) for s in SEEDS}
        d=archive[(archive.dataset==ds)&(archive.horizon==h)]
        refs=d[(d.family=='arc')&(~d.fixed)&(d.c==4)&(d.ridge==.03)]
        den=refs.set_index('seed')[MET[:2]].to_dict('index')
        for family in FAM:
            path=out/(tag+'_'+family+'.csv')
            if path.exists():
                continue
            buf=[]
            for fixed in [False,True]:
                for c in v.CS:
                    layer=TrialCalibration(family,c,fixed)
                    vf=layer.signals(x,q)
                    zs={s:v.design(seen,t,vf,q) for s,t in baselines.items()}
                    rawfits={s:[] for s in SEEDS}
                    newfits={s:[] for s in SEEDS}
                    for tx,ts,ty,tm,T in blocks:
                        sig=layer.signals(tx,q)
                        for s,t in T.items():
                            z=v.design(ts,t,sig,q)
                            rf=v.fit_pair(z,ty,t.numpy(),tm,RIDGE[:2])
                            cf=v.fit_pair(standard(z),ty,t.numpy(),tm,RIDGE)
                            rawfits[s].append(rf)
                            newfits[s].append([raw(w,h) for w in cf])
                    for s,t in baselines.items():
                        for pen,est,grid in [('coefficient',rawfits,RIDGE[:2]),('weight',newfits,RIDGE)]:
                            for r,w in zip(grid,np.mean(est[s],axis=0)):
                                pred=v.predict(zs[s],t,w,data.factor)
                                a=old.prior.metrics(truth,avg(pred).astype("f"))
                                cost=np.mean([a[i]/den[s][k] for i,k in enumerate(MET[:2])])
                                buf.append(dict(penalty=pen,**v.rec(ds,h,s,family,fixed,c,r),fit="forward",
                                                objective=cost,**dict(zip(MET,a)),**dict(zip(e.WEIGHTS,w))))
            reused=d[d.family==family].copy()
            reused['penalty']='coefficient'
            score=pd.concat([pd.DataFrame(buf),reused],ignore_index=True)
            save(score,path.with_suffix(".partial"))
            path.with_suffix(".partial").replace(path)
            print('validation',tag,family,len(score),flush=True)
    rank(out,True)


def rank(out,create=False):
    files=[out/(ds+"_H"+str(h)+"_"+f+".csv") for ds,h in TASKS for f in FAM]
    grid=pd.concat([e.get_df(p) for p in files],ignore_index=True)
    assert len(grid)==len(TASKS)*len(SEEDS)*len(RIDGE)*len(v.CS)*len(FAM)*4
    assert not grid.duplicated(CFG+['dataset','horizon','seed']).any()
    assert np.isfinite(grid[['objective',*MET,*e.WEIGHTS]].values).all()
    ranks=grid.groupby(CFG,as_index=False)[['objective']].mean().sort_values('objective')
    by=ranks.drop_duplicates(['penalty','fixed','family'])
    primary=by[(by.penalty=='weight')&by.fixed].iloc[0]
    f,c,r=primary.family,int(primary.c),float(primary.ridge)
    selected={'candidate':['weight',f,True,c,r],'dynamic':['weight',f,False,c,r],
              'coef':['coefficient',f,True,c,r],'dynamic_coef':['coefficient',f,False,c,r]}
    for _,row in by.iterrows():
        k='_'.join([row.penalty,row.family,'fixed' if row.fixed else 'dynamic'])
        selected[k]=[row.penalty,row.family,bool(row.fixed),int(row.c),float(row.ridge)]
    stamp=dict(chosen=selected,objective=float(primary.objective),
               files={p.name:arc.digest(p) for p in files+[out/'plan.json',Path(__file__),RES/'locked.json']})
    if create:
        save(ranks,out/'validation_grid.csv')
        save(by,out/'selected.csv')
        if not (out/'locked.json').exists():
            old.write_json(out/'locked.json',stamp)
    if arc.read(out/'locked.json')!=stamp:
        raise ValueError('Mismatched validation lock')
    print(by.round(7).to_string(index=False))
    print("Selected shared configuration",selected['candidate'])
    return grid,selected


@torch.no_grad()
def run(config):
    torch.set_num_threads(1)
    if config.study_stage=='plan':
        print(json.dumps(PLAN,indent=2))
        return
    out=Path(config.output_dir).resolve()
    stamp(out)
    if config.study_stage=='validate':
        return validate(out)
    grid,selected=rank(out)
    if config.study_stage=='lock':
        return
    from exp.exp_leadspec_shared_eval import evaluate
    evaluate(out,selected,grid,config.study_stage)

