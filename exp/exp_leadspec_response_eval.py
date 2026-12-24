"""Freeze the validation choice before opening any new test or future predictions."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from exp import exp_leadspec_response as v
from exp.exp_leadspec_arc_report import save
from layers.LeadSpecResponse import TrialCalibration
from modules.LeadSpecARC import assemble
from exp.exp_pgsc6_variants import fit_readouts

MET, CFG, old, arc = v.MET, v.CONFIG, v.old, v.arc
SEEDS, TASKS = v.SEEDS, v.TASKS
WEIGHTS = ["w0","w1","w2","w3"]
EXTRAS = ("local_only","level_only","last","moving","flat","fixed_flat","joint","separate","reverse")
ORIGINAL = {"TQD":"TQD","published_config":"LeadSpec-ARC","old_fixed":"fixed_band","arc_r003":"r003"}
# "published_config" identifies the prior manuscript's ARC settings, not a publication.

def get_df(path):
    return pd.read_csv(path,float_precision='round_trip')


def lock(out,create=False):
    df=v.pool(out)
    rank=df.groupby(CFG,as_index=False)[["objective"]].mean().sort_values("objective")
    best=rank.drop_duplicates(['family','fixed'])
    dyn=best[~best.fixed].iloc[0]
    f,c,r=dyn.family,int(dyn.c),float(dyn.ridge)
    first=lambda family,fixed: best[(best.family==family)&(best.fixed==fixed)].iloc[0]
    def config(row):
        return [row.family,bool(row.fixed),int(row.c),float(row.ridge)]
    chosen=dict(candidate=[f,False,c,r],fixed=[f,True,c,r],
                same_family_tuned_fixed=config(first(f,True)),
                best_tuned_fixed=config(best[best.fixed].iloc[0]),
                arc_tuned_fixed=config(first('arc',True)),
                arc_tuned=config(first('arc',False)),
                arc_matched=[ "arc",False,c,r],arc_fixed_matched=["arc",True,c,r])
    records=[out/"protocol.json",out/"supplement.json",out/"validation_grid.csv",
             Path(v.__file__),arc.ROOT/"layers/LeadSpecResponse.py"]
    records+=sorted(out.glob('*_H*/*.csv'))
    hashes={str(j.relative_to(out) if out in j.parents else j.relative_to(arc.ROOT)):arc.digest(j) for j in records}
    obj=dict(configuration=chosen, hash_inputs=hashes, extra_ablations=list(EXTRAS),
             original_rows=ORIGINAL, objective=float(dyn.objective),
             primary="Mean of seeds per network, then unweighted network mean. "
                     "Lower NMAE and NRMSE with higher centered COS at both H=5 and H=20.",
             time_transfer="Abilene real OD X03-X24, exact same weekly filtering. No refit.")
    p=out/"locked.json"
    if create and not p.exists():
        old.write_json(p,obj)
    if not p.exists() or arc.read(p)!=obj:
        raise ValueError("No matching validation lock. Run --study-stage lock after validation.")
    return chosen,df


def select_w(df,ds,h,chosen):
    sub=df[(df.dataset==ds)&(df.horizon==h)]
    result={}
    for k,(f,fix,c,r) in chosen.items():
        w=sub.loc[(sub.family==f)&(sub.fixed==fix)&(sub.c==c)&(sub.ridge==r)].sort_values("seed")
        assert tuple(w.seed)==SEEDS
        result[k]=w[WEIGHTS].values
    return result


def moving(x,q):
    widths=(4*q).long().clamp(1,x.shape[1])
    a=x.double().log1p().flip(1).cumsum(1)[:,widths-1]
    return (a/widths).expm1().clamp_min(0.), x[:, -1:].double().expand_as(a)


def extra_weights(ds,h,data,ctx,chosen,q,weights):
    f,_,c,r=chosen["candidate"]
    fit={s:[] for s in SEEDS}
    for x,seen,y,m,ts in v.inputs(ds,h,ctx,data):
        sig,sfix=[TrialCalibration(f,c,fixed).signals(x,q) for fixed in (False,True)]
        ma=moving(x,q)
        for s,base in ts.items():
            z=v.design(seen,base,sig,q)
            zf=v.design(seen,base,sfix,q)
            zm=v.design(seen,base,ma,q)
            def solve(feat):
                return fit_readouts(feat,y,base.numpy(),m,True,[r])[0]
            def pair(feat):
                return assemble(solve(feat[:,:,::2]),solve(feat))
            joint=solve(z)
            local,level=solve(z[:,:,1::2]),solve(z[:,:,::2])
            fit[s].append(dict(candidate=assemble(level,joint),fixed=pair(zf),
                joint=joint,level_only=np.column_stack((level,np.zeros(2))).ravel(),
                local_only=np.column_stack((np.zeros(2),local)).ravel(),
                separate=np.column_stack((level,local)).ravel(),
                reverse=np.column_stack((joint[::2],local)).ravel(),
                moving=pair(zm), flat=np.r_[pair(z[:,:,:2]),0.,0.],
                fixed_flat=np.r_[pair(zf[:,:,:2]),0.,0.],
                last=np.repeat(solve(z[:,:,0::2]+z[:,:,1::2]),2)))
    for k in ("candidate","fixed",*EXTRAS):
        vals=np.array([np.mean([fold[k] for fold in fit[s]],0) for s in SEEDS])
        if k in weights:
            np.testing.assert_allclose(vals,weights[k],rtol=0.,atol=2.e-10)
        else:
            weights[k]=vals
    return weights


def matrices(x,seen,q,chosen):
    signals={}
    def get(variant):
        if variant=="moving":
            return moving(x,q)
        if variant not in chosen:
            variant="fixed" if variant=="fixed_flat" else "candidate"
        family,fixed,c,_=chosen[variant]
        spec=(family,c,fixed)
        if spec not in signals:
            signals[spec]=TrialCalibration(*spec).signals(x,q)
        return signals[spec]
    return {k:get(k) for k in (*chosen,*EXTRAS)}


def compute(base,seen,signals,q,weights,i,scale):
    pred={}
    features={}
    for k,(a,b) in signals.items():
        ident=(id(a),id(b))
        if ident not in features:
            features[ident]=v.design(seen,base,(a,b),q)
        pred[k]=v.predict(features[ident],base,weights[k][i],scale)
    return pred


def record(a,b):
    return dict(zip(MET,old.prior.metrics(a,b)))


def collect(out,chosen,df):
    ctx=arc.context()
    arc.check_files(v.RELEASED)
    rows=[];direct=[];lead=[]
    folder=out/"predictions"
    folder.mkdir(exist_ok=True)
    results={}
    for ds,h in TASKS:
        q=torch.arange(1,h+1).float()
        data=old.backbone.dataset(ds,h)
        key=ds+"_H"+str(h)
        weightfile=out/("weights_"+key+".json")
        if not weightfile.exists():
            w=extra_weights(ds,h,data,ctx,chosen,q,select_w(df,ds,h,chosen))
            old.write_json(weightfile,{k:vals.tolist() for k,vals in w.items()})
        w=arc.read(weightfile)
        for k,vals in select_w(df,ds,h,chosen).items():
            np.testing.assert_array_equal(w[k],vals)
        results[key]=w
        x,seen,y,mask=old.block(data,2400,3000,data.factor)
        assert mask.all()
        sig=matrices(x,seen,q,chosen)
        f,fix,c,r=chosen['candidate']
        module=TrialCalibration(f,c,fix)
        truth=(y*data.factor).astype('f')
        for i,s in enumerate(SEEDS):
            n=old.code(ds,h,s)
            with arc.load_grid(ds,h,s,ctx) as ar:
                np.testing.assert_array_equal(truth,ar['truth'])
                bb=ar['TQD']
            t=torch.from_numpy(bb.astype("d")/data.factor)
            with np.load(v.RELEASED/'windows'/(n+'.npz'),allow_pickle=False) as ar:
                prior={'TQD':bb,**{k:ar[u] for k,u in ORIGINAL.items() if k!='TQD'}}
            dst=folder/(n+'.npz')
            if not dst.exists():
                pred=compute(t,seen,sig,q,w,i,data.factor)
                module.coef.copy_(torch.as_tensor(w["candidate"][i],dtype=torch.double).reshape(2,2))
                live=(module(x,seen,t,q).numpy()*data.factor).astype('f')
                np.testing.assert_allclose(live,pred["candidate"],rtol=1.e-6,atol=1.e-10)
                np.savez_compressed(dst,**pred)
            else:
                with np.load(dst,allow_pickle=False) as ar:
                    pred={k:ar[k] for k in ar.files}
            pred.update(prior)
            for k,pr in pred.items():
                assert pr.shape==truth.shape and np.isfinite(pr).all() and pr.min()>=0
                meta=dict(dataset=ds,horizon=h,seed=s,variant=k)
                rows.append(dict(**meta,**record(old.prior.aggregate(truth),old.prior.aggregate(pr))))
                direct.append(dict(**meta,**record(truth,pr)))
                if k in ('candidate','fixed','best_tuned_fixed','arc_tuned','arc_tuned_fixed','published_config','TQD'):
                    for j in range(h):
                        lead.append(dict(**meta,lead=j+1,**record(truth[:,j],pr[:,j])))
        print("scored",key,flush=True)
    for n,items in [('scores',rows),('direct',direct),('lead',lead)]:
        df2=pd.DataFrame(items)
        save(df2,out/(n+'_per_seed.csv'))
        by=['horizon','variant']+(['lead'] if n=='lead' else [])
        save(df2.groupby(by,as_index=False)[MET].mean(),out/(n+'.csv'))
        if n=='scores':
            save(df2.groupby(['dataset',*by],as_index=False)[MET].mean(),out/'per_dataset.csv')
    return results

def execute(out,stage):
    chosen,grid=lock(out,create=(stage=="lock"))
    print("validation-only lock",json.dumps(chosen))
    if stage=="lock":
        return
    if stage=="full" and not (out/"scores.csv").exists():
        collect(out,chosen,grid)
    from exp.exp_leadspec_response_checks import check, future
    if stage=="full" and not (out/"future.csv").exists():
        future(out,chosen)
    check(out,chosen,grid)

