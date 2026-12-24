"""Report the full grid without selecting a model on test outcomes."""
from pathlib import Path

import numpy as np
import pandas as pd

from configs.LeadSpecConfig import TASKS,DATASETS,SEEDS,HORIZONS
from configs.LeadWeightConfig import (SCHEDULE,ALL,SHAPES,PRIMARY,CANDIDATES,ARCHIVE_KEYS,NEW,ablations)
from configs.SASCConfig import ARCHIVE
from exp import exp_leadspec as ref
from exp.exp_calibration_analysis import counts,boot,INTERVALS,REPS
from exp.exp_calibration_study import load
from exp.exp_sasc_report import KEY,METRICS,read,save,_aggregate,_metrics,_summaries
from layers.LeadWeight import bases

ERR = METRICS[:2]
MAIN = ("TQD","constant","reverse",*SHAPES)
CONTROLS = ("TQD","constant","inverse","linear","reverse","last_only")


def comparisons(data):
    rows,paired,joint = [],[],[]
    for (h,c),part in data.groupby(["horizon","condition"]):
        for ds,d in [*part.groupby("dataset"),("mean",part)]:
            by = {k:g.set_index(KEY).sort_index()[ERR] for k,g in d.groupby("variant")}
            for m in SHAPES:
                entry = dict(dataset=ds,horizon=h,condition=c,model=m)
                ours = by[m]
                ab = ablations(m)
                controls = {k:k for k in CONTROLS if k!=m}
                controls.update({v:k for k,v in ab.items()})
                wins = {}
                for k,role in controls.items():
                    per = ours<by[k]
                    wins[k] = per.all(1)
                    drop = 100*(1-ours.mean()/by[k].mean())
                    rows.append(dict(**entry,control=k,role=role,pairs=len(ours),
                                     NMAE_pct=drop.NMAE,NRMSE_pct=drop.NRMSE,
                                     NMAE_wins=int(per.NMAE.sum()),NRMSE_wins=int(per.NRMSE.sum()),
                                     both=int(wins[k].sum())))
                def count(names):
                    return int(np.logical_and.reduce([wins[k].values for k in names]).sum())
                if m in CANDIDATES:
                    dual = wins["inverse"] & wins["linear"]
                    floor = np.minimum(by["inverse"].mean(),by["linear"].mean())
                    gain = (1-ours.mean()/floor)*100
                    joint.append(dict(**entry,pairs=len(ours),NMAE_pct=gain.NMAE,NRMSE_pct=gain.NRMSE,
                                      both_bases=int(dual.sum()),vs_inverse=int(wins["inverse"].sum()),
                                      vs_linear=int(wins["linear"].sum()),
                                      both_slopes=count([ab["freeze_background"],ab["freeze_local"]]),
                                      both_singles=count([ab["remove_background"],ab["remove_local"]]),
                                      all_ablations=count(ab.values()),
                                      bases_and_ablations=count([*PRIMARY,*ab.values()])))
                    if ds=="mean":
                        for (network,_,seed),flag in dual.items():
                            paired.append(dict(dataset=network,horizon=h,condition=c,model=m,seed=seed,
                                               vs_both=int(flag)))
    return pd.DataFrame(rows),pd.DataFrame(joint),pd.DataFrame(paired)


def windows(out,ds,h,condition):
    preds = []
    prefix = "" if condition=="clean" else "block_"
    for seed in SEEDS:
        file = ref.code(ds,h,seed)+".npz"
        with np.load(ARCHIVE/"windows"/file) as old,np.load(SCHEDULE/"windows"/file) as linear, \
             np.load(out/"windows"/file) as a:
            if preds:
                np.testing.assert_array_equal(y,a["truth"])
            y = a["truth"]
            p = []
            for m in ALL:
                src = a if m in NEW else linear if m in ("linear","reverse") else old
                p.append(src[prefix+ARCHIVE_KEYS.get(m,m)])
            preds.append(np.stack(p))
    return y.astype(float),np.stack(preds,axis=1).astype(float)


def diagnostics(out):
    direct,leads,clock_grid,direct_grid = [],[],{},{}
    for ds,h in TASKS:
        y,p = windows(out,ds,h,"clean")
        # First axis model, second seed, third prediction origin, fourth lead.
        clock_grid[ds,h] = (_aggregate(y).astype(float)[:,None],
                            np.asarray([[_aggregate(a) for a in row] for row in p],float)[:,:,:,None])
        take = [ALL.index(m) for m in MAIN]
        direct_grid[ds,h] = y,p[take]
        for i,m in enumerate(ALL):
            for j,s in enumerate(SEEDS):
                tag = dict(dataset=ds,horizon=h,variant=m,seed=s)
                direct.append(dict(**tag,condition="direct",**dict(zip(METRICS,_metrics(y,p[i,j])))))
                if m in MAIN:
                    for t in range(h):
                        vals = _metrics(y[:,t],p[i,j,:,t])
                        leads.append(dict(**tag,lead=t+1,**dict(zip(METRICS,vals))))
    direct = pd.DataFrame(direct)
    save(out,"direct_seed",direct)
    save(out,"direct_summary",pd.DataFrame(_summaries(direct)))
    comp,joint,_ = comparisons(direct)
    save(out,"direct_comparison",comp)
    save(out,"direct_joint",joint)
    lead = pd.DataFrame(leads)
    save(out,"lead_seed",lead)
    keys = ["dataset","horizon","lead","variant"]
    means = pd.concat([x.groupby(keys)[METRICS].mean() for x in (lead,lead.assign(dataset="mean"))])
    save(out,"lead_summary",means.reset_index())
    by = {m:means.xs(m,level="variant")[ERR] for m in MAIN}
    values = []
    for m in CANDIDATES:
        rel = (1-by[m]/np.minimum(by["inverse"],by["linear"]))*100
        values.append(rel.add_suffix("_pct").assign(model=m,both=(rel>0).all(1).astype(int)).reset_index())
    save(out,"lead_joint",pd.concat(values,ignore_index=True))
    return clock_grid,direct_grid


def uncertainty(out,clock_grid,direct_grid,comp):
    rows,adjusted = [],[]
    for size in INTERVALS:
        family,labels = [],[]
        for h in HORIZONS:
            for scope,grid,names in (("clean",clock_grid,ALL),("direct",direct_grid,MAIN)):
                network = {}
                for ds in DATASETS:
                    y,p = grid[ds,h]
                    # Test timestamps are shared by both H values. Use the same time resample.
                    rng_key = HORIZONS[0] if scope=="clean" else h
                    network[ds] = boot(y,p,counts(len(y),size,ds,rng_key))
                for ds,z in [*network.items(),("mean",np.mean(list(network.values()),axis=0))]:
                    for m in SHAPES:
                        targets = list(dict.fromkeys([*CONTROLS,*ablations(m).values()]))
                        for k in targets:
                            if k not in names or k==m:
                                continue
                            gain = 100*(1-z[:,names.index(m)]/z[:,names.index(k)])
                            lo,hi = np.quantile(gain[1:],[.025,.975],axis=0)
                            tag = dict(dataset=ds,horizon=h,condition=scope,model=m,control=k,block=size)
                            row = dict(tag)
                            for j,metric in enumerate(ERR):
                                row[metric+"_pct"] = gain[0,j]
                                row[metric+"_lo"] = lo[j]
                                row[metric+"_hi"] = hi[j]
                                if ds=="mean" and scope=="clean" and m in CANDIDATES and k in PRIMARY:
                                    family.append(gain[:,j])
                                    labels.append(dict(**tag,metric=metric))
                            rows.append(row)
        v = np.stack(family,axis=1)
        if v.shape!=(REPS+1,len(CANDIDATES)*len(HORIZONS)*len(PRIMARY)*len(ERR)):
            raise ValueError("Incomplete family of primary comparisons")
        radius = np.quantile(np.max(abs(v[1:]-v[0]),axis=1),.95)
        for i,tag in enumerate(labels):
            adjusted.append(dict(**tag,drop_pct=v[0,i],family_radius=radius,
                                 simultaneous_lo=v[0,i]-radius,simultaneous_hi=v[0,i]+radius))
        print("temporal bootstrap",size,"simultaneous radius",radius,flush=True)
    frame = pd.DataFrame(rows)
    keys = ["dataset","horizon","condition","model","control"]
    check = pd.concat([comp.query("condition=='clean'"),read(out,"direct_comparison")]).set_index(keys)
    sub = frame.query("block==96").set_index(keys)
    if not sub.index.is_unique:
        raise ValueError("Duplicate intervals")
    for metric in ERR:
        np.testing.assert_allclose(sub[metric+"_pct"],check.loc[sub.index,metric+"_pct"],atol=1.e-9)
    save(out,"intervals",frame)
    save(out,"simultaneous",pd.DataFrame(adjusted))


def curves(out):
    weights = load(out,"fit")["jobs"]
    original = load(ARCHIVE,"fit")["jobs"]
    linear = load(SCHEDULE,"fit")
    rows = []
    for ds,h in TASKS:
        bank = bases(h)
        for seed in SEEDS:
            tag = ref.code(ds,h,seed)
            params = dict(weights[tag]["weights"])
            params["inverse"] = original[tag]["weights"]["LeadSpec"]
            params["linear"] = linear[tag]["weights"]["LeadSpec_linear_weight"]
            for m,(bg,loc) in SHAPES.items():
                a,b,c,d = params[m]
                for j,(f,g) in enumerate(zip(bank[bg],bank[loc]),1):
                    rows.append(dict(dataset=ds,horizon=h,seed=seed,lead=j,model=m,f_bg=f,f_loc=g,
                                     weight_bg=a+c*f,weight_loc=b+d*g))
    save(out,"weight_curves",pd.DataFrame(rows))


def report(out):
    data = read(out,"per_seed")
    save(out,"summary",pd.DataFrame(_summaries(data)))
    comp,joint,paired = comparisons(data)
    save(out,"comparison",comp)
    save(out,"ablation",comp[comp.role.isin(ablations("linear"))])
    save(out,"joint",joint)
    save(out,"paired",paired)
    complete = paired.groupby(["dataset","seed","condition","model"],as_index=False).vs_both.min()
    save(out,"paired_both_horizons",complete)
    pooled = joint.query("dataset=='mean'")
    by_h = pooled.set_index(["condition","model","horizon"]).sort_index()
    rows = []
    for (condition,m),a in complete.groupby(["condition","model"]):
        cell = by_h.loc[(condition,m)]
        values = cell[["NMAE_pct","NRMSE_pct"]].to_numpy()
        rows.append(dict(condition=condition,model=m,positive_metrics=int((values>0).sum()),
                         worst_pct=float(values.min()),mean_pct=float(values.mean()),
                         matched_seeds_both_horizons=int(a.vs_both.sum()),pairs=len(a)))
    save(out,"four_metrics",pd.DataFrame(rows))
    curves(out)
    grids = diagnostics(out)
    uncertainty(out,*grids,comp)
    code = {f:ref.sign(ref.ROOT/"exp"/f) for f in ("exp_lead_weight.py","exp_lead_weight_report.py")}
    ref.write_json(out/"analysis.json",dict(source=code,verified=ref.sign(out/"verified.json"),
                    replicates=REPS,blocks=INTERVALS,files={p.name:ref.sign(p) for p in sorted(out.glob("*.csv"))}))
    print("finished full comparison",flush=True)
