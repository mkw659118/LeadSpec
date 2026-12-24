"""Paired scores by actual distance h, trained horizon H, and deliberately incorrect indexing."""
from pathlib import Path

import numpy as np
import pandas as pd

from exp.exp_lead_distance import DATASETS,HORIZONS,ARCHIVED,SEEDS,ref,load
from exp.exp_lead_distance_eval import (CORE,FROZEN,HOLD,FAMILIES,variants,split_leads,
                                        _aggregate,_metrics,KEY,METRICS,save,read)
from exp.exp_calibration_analysis import boot,counts,INTERVALS

ERR = METRICS[:2]
BASIC = (*CORE,*FROZEN)
LABELS = ("fit","frozen")


def grouped(frame,by):
    return pd.concat([part.groupby(["dataset",*by],as_index=False)[METRICS].mean()
                      for part in (frame,frame.assign(dataset="mean"))],ignore_index=True)


def compare(frame,group_cols,control_names,model="inverse"):
    records = []
    for coord,group in frame.groupby(group_cols):
        tag = dict(zip(group_cols,coord))
        for ds,part in [*group.groupby("dataset"),("mean",group)]:
            table = part.set_index(["variant",*KEY])[ERR].sort_index()
            current = table.loc[model]
            for k in control_names:
                if k==model or k not in table.index.get_level_values(0):
                    continue
                other = table.loc[k]
                if not current.index.equals(other.index):
                    raise ValueError("Unpaired "+k)
                if not (other.mean()>0).all():
                    raise ValueError("Zero reference error")
                win = current<other
                gain = 100*(1-current.mean()/other.mean())
                records.append(dict(**tag,dataset=ds,control=k,pairs=len(current),both=int(win.all(axis=1).sum()),
                                    NMAE_wins=int(win.NMAE.sum()),NRMSE_wins=int(win.NRMSE.sum()),
                                    NMAE_pct=gain.NMAE,NRMSE_pct=gain.NRMSE))
    return pd.DataFrame(records)


def time_intervals(rows,h,b,scope,data,names,controls,lead=0):
    for ds,v in [*data.items(),("mean",np.mean(list(data.values()),axis=0))]:
        for k in controls:
            if k=="inverse":
                continue
            gain = 100*(1-v[:,names.index("inverse")]/v[:,names.index(k)])
            lo,hi = np.quantile(gain[1:],[.025,.975],axis=0)
            rows.append(dict(horizon=h,dataset=ds,scope=scope,lead=lead,block=b,control=k,
                             NMAE_pct=gain[0,0],NMAE_lo=lo[0],NMAE_hi=hi[0],
                             NRMSE_pct=gain[0,1],NRMSE_lo=lo[1],NRMSE_hi=hi[1]))


def gather(out,h,ds,lead_rows,common,hold_rows,segments,weights,jobs):
    n = 601-h
    storage = np.empty((len(BASIC),len(SEEDS),n,h),float)
    hold = {m:np.empty((len(FAMILIES)+2,len(SEEDS),n,int(split_leads(h,m)[1].sum())),float) for m in HOLD}
    for j,seed in enumerate(SEEDS):
        tag = ref.code(ds,h,seed)
        key = dict(dataset=ds,horizon=h,seed=seed)
        with np.load(out/"windows"/(tag+".npz")) as a:
            truth = a["truth"].astype(float)
            store = {k:a[k].astype(float) for k in BASIC}
            storage[:,j] = np.stack(list(store.values()))
            for mode in HOLD:
                train,test = split_leads(h,mode)
                keep = {name:a[mode+"_"+name] for name in FAMILIES}
                keep.update(TQD=store["TQD"],seen_inverse=store["inverse"])
                for i,(name,p) in enumerate(keep.items()):
                    hold[mode][i,j] = p[:,test]
                    score = _metrics(truth[:,test],p[:,test])
                    hold_rows.append(dict(**key,scope=mode,variant=name,train_steps=int(train.sum()),
                                         excluded_steps=int(test.sum()),**dict(zip(METRICS,score))))
            a1,a2,b1,b2 = jobs[tag]["weights"]["inverse"]
            for i in range(h):
                weights.append(dict(**key,lead=i+1,background=a1+b1/(i+1),local=a2+b2/(i+1)))
            for k,p in store.items():
                for i in range(h):
                    score = _metrics(truth[:,i],p[:,i])
                    lead_rows.append(dict(**key,lead=i+1,variant=k,origins=n,**dict(zip(METRICS,score))))
                    # For a fixed h, exactly the same 581 origins are used across trained H.
                    common.append(dict(**key,lead=i+1,variant=k,origins=581,
                                       **dict(zip(METRICS,_metrics(truth[:581,i],p[:581,i])))))
                if h==20:
                    for length in HORIZONS:
                        sl = slice(length-5,length)
                        segments.append(dict(**key,start=length-4,end=length,variant=k,
                                             **dict(zip(METRICS,_metrics(truth[:,sl],p[:,sl])))))
    ag = np.asarray([[_aggregate(b) for b in row] for row in storage],float)[:,:,:,None]
    return truth,storage,_aggregate(truth).astype(float)[:,None],ag,hold


def intervals(h,grid,rows):
    labels = (*FAMILIES,"TQD","seen_inverse")
    step_controls = ("TQD","constant","fixed","reverse","vary_bg","vary_loc")
    take = [BASIC.index(k) for k in ("inverse",*step_controls)]
    for block in INTERVALS:
        total,direct,steps = {},{},{i:{} for i in range(h)}
        held = {k:{} for k in HOLD}
        for ds,(y,p,ya,pa,hold) in grid.items():
            w = counts(len(y),block,ds,h)
            total[ds] = boot(ya,pa,counts(len(ya),block,ds,h))
            direct[ds] = boot(y,p,w)
            for mode in HOLD:
                test = split_leads(h,mode)[1]
                held[mode][ds] = boot(y[:,test],hold[mode],w)
            for i in range(h):
                steps[i][ds] = boot(y[:,i:i+1],p[take,:,:,i:i+1],w)
        time_intervals(rows,h,block,"aggregate",total,BASIC,BASIC)
        time_intervals(rows,h,block,"direct",direct,BASIC,BASIC)
        for i in steps:
            time_intervals(rows,h,block,"lead",steps[i],("inverse",*step_controls),step_controls,i+1)
        for mode in HOLD:
            time_intervals(rows,h,block,mode,held[mode],labels,labels)


def shifts(out,scores):
    df = scores[scores.scope.isin(["aggregate","direct"])].copy()
    shift = df[df.variant.str.startswith(("fit_","frozen_"))].copy()
    shift["fit"] = shift.variant.str.split("_").str[0]
    shift["shift"] = shift.variant.str.split("_").str[1].astype(int)
    reference = df[df.variant=="inverse"]
    join = KEY+["scope"]
    shift = shift.merge(reference[join+ERR],on=join,validate="many_to_one",suffixes=("","_correct"))
    for k in ERR:
        shift[k+"_rise"] = 100*(shift[k]/shift[k+"_correct"]-1)
    shift["correct_both"] = (shift.NMAE_rise>0)&(shift.NRMSE_rise>0)
    save(out,"shift_seed",shift)
    groups = ["dataset","scope","horizon","fit","shift"]
    parts = []
    for d in (shift,shift.assign(dataset="mean")):
        part = d.groupby(groups)[ERR+["NMAE_correct","NRMSE_correct"]].mean().reset_index()
        for k in ERR:
            part[k+"_rise"] = 100*(part[k]/part[k+"_correct"]-1)
        parts.append(part)
    save(out,"shift_curve",pd.concat(parts,ignore_index=True))
    reference = reference[join+METRICS+["variant"]]
    naive = shift.groupby(join+["fit"],as_index=False)[METRICS].mean().rename(columns={"fit":"variant"})
    contrasts = compare(pd.concat([naive,reference]),["scope","horizon"],LABELS)
    ranks = shift.groupby(join+["fit"],as_index=False).correct_both.all()
    rank = pd.concat([x.groupby(["dataset","scope","horizon","fit"],as_index=False).correct_both.sum()
                      for x in (ranks,ranks.assign(dataset="mean"))])
    save(out,"shift_comparison",contrasts.merge(rank.rename(columns={"fit":"control",
                                         "correct_both":"wins_against_every_offset"}),validate="one_to_one"))


def report(out):
    source = read(out,"per_seed")
    key = ["horizon","scope"]
    main = source[source.variant.isin(BASIC)]
    save(out,"summary",grouped(main,key+["variant"]))
    paired = compare(main,key,BASIC)
    save(out,"comparison",paired)
    shifts(out,source)
    jobs = load(out,"fit")["jobs"]
    leads,common,segments,holdout,conf,weights = [],[],[],[],[],[]
    for h in HORIZONS:
        grid = {ds:gather(out,h,ds,leads,common,holdout,segments,weights,jobs) for ds in DATASETS}
        intervals(h,grid,conf)
        del grid
        print("lead checks and time blocks",h,flush=True)
    allcomparisons = [paired.assign(lead=0)]
    for name,rows,by,control in (("lead",leads,["horizon","lead"],BASIC),
                                ("common",common,["horizon","lead"],BASIC),
                                ("segments",segments,["horizon","start","end"],BASIC),
                                ("heldout",holdout,key,(*FAMILIES,"TQD","seen_inverse"))):
        f = pd.DataFrame(rows)
        save(out,name+"_seed",f)
        save(out,name+"_summary",grouped(f,by+["variant"]))
        comparison = compare(f,by,control)
        save(out,name+"_comparison",comparison)
        if name=="lead":
            allcomparisons.append(comparison.assign(scope="lead"))
        if name=="heldout":
            allcomparisons.append(comparison.assign(lead=0))
    f = pd.DataFrame(weights)
    save(out,"weight_seed",f)
    w = pd.concat([d.groupby(["dataset","horizon","lead"],as_index=False)[["background","local"]].mean()
                   for d in (f,f.assign(dataset="mean"))])
    save(out,"weight_mean",w)
    check = pd.DataFrame(conf)
    keys = ["dataset","horizon","scope","control","lead"]
    a = pd.concat(allcomparisons,ignore_index=True).set_index(keys)
    for b in INTERVALS:
        r = check[check.block==b].set_index(keys)
        if not r.index.is_unique or not a.index.is_unique:
            raise ValueError("Duplicate comparison records")
        for metric in ("NMAE_pct","NRMSE_pct"):
            np.testing.assert_allclose(a.loc[r.index,metric],r[metric],atol=1.e-9)
    save(out,"intervals",check)
    ref.write_json(out/"analysis.json",dict(source=ref.sign(Path(__file__)),audit=ref.sign(out/"verified.json"),
             leads=len(leads),heldout=len(holdout),files={p.name:ref.sign(p) for p in out.glob("*.csv")}))
    print("report validated",len(leads),"lead scores",flush=True)
