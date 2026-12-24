"""Aggregate within task, then compare paired seeds and equal-weight network means."""
import json
import pandas as pd
import numpy as np

from exp import exp_pgsc4 as study
from exp.exp_pgsc6_collect import meanstd

K = list(study.KEYS)
OUT,REF = study.OUT,study.prior.OUT
BASE = study.BASE
LABEL = study.LABEL
SWEEPS = {
    "response_c":[("c1",1),("c2",2),(LABEL,4),("c8",8),("c16",16)],
    "ridge":[("r003",.003),("r01",.01),(LABEL,.03),("r10",.1),("r30",.3)],
    "blocks":[("last1",1),("last2",2),(LABEL,3)]}


def save(name,df):
    df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")


def read(name):
    return pd.read_csv(OUT/(name+".csv"),float_precision="round_trip")


def paired(df,keys):
    out = []
    for tag,part in df.groupby(keys,sort=False):
        stats = {v:g.sort_values("seed")[K].values for v,g in part.groupby("variant",sort=False)}
        p = stats[LABEL]
        for m,ref in stats.items():
            if m==LABEL:
                continue
            if p.shape!=ref.shape or p.shape!=(10,3):
                raise ValueError("Unpaired variants")
            win = (ref-p)*[1,1,-1]>0.
            rel = (1-p.mean(0)[:2]/ref.mean(0)[:2])*100
            out.append(dict(**dict(zip(keys,tag)),model=LABEL,reference=m,NMAE_drop_pct=rel[0],
                       NRMSE_drop_pct=rel[1],COS_gain=(p-ref).mean(0)[2],
                       NMAE_wins=win[:,0].sum(),NRMSE_wins=win[:,1].sum(),COS_wins=win[:,2].sum(),
                       error_wins=win[:,:2].all(1).sum(),all_wins=win.all(1).sum()))
    return pd.DataFrame(out)


def sweep(summary):
    out = []
    for field,options in SWEEPS.items():
        for key,value in options:
            for name in ("PGSC-4","PGSC-6"):
                tag = name if key==LABEL else key if name==LABEL else "6_"+key
                group = summary[summary.variant==tag].copy()
                group["model"],group["parameter"],group["value"] = name,field,value
                group["default"] = key==LABEL
                out.append(group)
    return pd.concat(out,ignore_index=True)


def archive_table(clean):
    # As in the previous paper, remove the unpublished model. Only PGSC-4
    # and 11 archived baselines enter these ranks. TQD/PGSC-6 are paired separately.
    hist = pd.read_csv(REF/"baselines.csv")
    out = []
    for ds,h in study.TASKS:
        z = hist[(hist.dataset==ds)&(hist.horizon==h)&hist.panel.isin(["V","VI"])]
        assert len(z)==11 and not z.model.str.contains("datp",case=False).any()
        sel = clean.loc[(clean.dataset==ds)&(clean.horizon==h)&(clean.variant==LABEL)].iloc[0]
        a = dict(panel=z.panel.iloc[0],dataset=ds,horizon=h,model=LABEL,
                 **{k:sel[k] for k in K},source="measured, 10 seeds")
        table = pd.concat([pd.DataFrame([a]),z],ignore_index=True)
        for k in K:
            shown = table[k].map(lambda x:float("%.4f"%x))
            table[k+"_rank"] = shown.rank(method="dense",ascending=k!="COS").astype(int)
        out.append(table)
    save("main_tables",pd.concat(out,ignore_index=True))


def collect():
    evidence = json.loads((OUT/"evaluation.json").read_text(encoding="utf8"))
    assert study.sign(study.LOCK)==evidence["fit"]
    for path,digest in evidence["files"].items():
        assert study.sign(OUT/path)==digest
    df = read("per_seed")
    assert len(df)==4400 and set(df.seed)==set(study.SEEDS)
    keys = ["dataset","horizon","condition"]
    all_summary = meanstd(df,keys+["variant"],K)
    clean = all_summary[all_summary.condition=="clean"]
    # Check reused variants at full precision, not at the rounded table precision.
    check = df[df.variant.isin(["TQD","PGSC-6"])|df.variant.str.startswith("6_")].copy()
    check.variant = check.variant.str.replace("^6_","",regex=True)
    prior = pd.read_csv(REF/"per_seed.csv",float_precision="round_trip")
    joined = check.merge(prior,on=keys+["seed","variant"],validate="1:1",suffixes=("","_old"))
    assert len(joined)==len(check)==1800
    np.testing.assert_allclose(joined[K].values,joined[[m+"_old" for m in K]].values,rtol=0,atol=1.e-13)
    save("summary",all_summary)
    save("prediction",clean[clean.variant.isin(BASE)])
    save("paired",paired(df,keys))
    save("ablation",all_summary[all_summary.variant.isin(["TQD","PGSC-6","6_no_phase","6_no_energy",*study.CONTROL])])
    save("sensitivity",sweep(clean))
    archive_table(clean)
    for stem in ("direct","lead"):
        dims = ["dataset","horizon"]+(["lead"] if stem=="lead" else [])
        part = read(stem)
        save(stem+"_summary",meanstd(part,dims+["variant"],K))
        save(stem+"_paired",paired(part,dims))
    aggregate = []
    for name,raw in (("main",df[df.condition=="clean"]),("block",df[df.condition=="block"]),("direct",read("direct"))):
        sample = raw[raw.dataset.isin(["abilene","geant"])]
        group = sample.groupby(["horizon","variant","seed"],sort=False)
        assert (group.dataset.nunique()==2).all()
        a = group[K].mean().reset_index()
        a["score"] = name
        aggregate.append(a)
    joint = pd.concat(aggregate,ignore_index=True)
    average = meanstd(joint,["score","horizon","variant"],K)
    save("network_mean",average)
    save("network_paired",paired(joint,["score","horizon"]))
    save("network_sensitivity",sweep(average[average.score=="main"]))
    print("All 100 jobs, 1800 archived comparisons matched. PGSC-4 network metrics:")
    print(average[average.variant==LABEL].round(7).to_string(index=False))
