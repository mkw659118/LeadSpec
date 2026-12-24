"""Summaries, rank after exclusion, paired wins and overlap-error decomposition."""
import json
import numpy as np
import pandas as pd

from exp.exp_pgsc6_eval import OUT, TASKS, SEEDS, LABEL, KEYS, PERIOD, paths, w, v

KEY = list(KEYS)
DS = ['abilene','geant','almaden','coyote','lexington']
PANELS = {"V":("clean",5,8),"VI":("clean",20,72),"VII-random":("random",5,0),"VII-block":("block",5,0)}
PAPER = ("PMDformer","HMformer","FeTS","TimesNet","iTransformer","FEDformer","PatchTST",
         "WPMixer","P-sLSTM","xLSTMTime","xLSTM-Mixer")


def save(stem,data):
    if isinstance(data,list):
        data = pd.DataFrame(data)
    data.to_csv(OUT/(stem+".csv"),encoding="utf-8-sig",index=False)


def meanstd(df,tags,keys):
    g = df.groupby(tags,sort=False)[keys]
    if not (g.size()==10).all() or not (df.groupby(tags).seed.nunique()==10).all():
        raise ValueError("Missing or duplicate replicates")
    return g.mean().join(g.std().add_suffix("_std")).reset_index()


def compare(df):
    summary = []
    for (ds,h,c),part in df.groupby(["dataset","horizon","condition"]):
        values = {m:g.sort_values("seed")[KEY].values for m,g in part.groupby("variant")}
        a = values[LABEL]
        for model,b in values.items():
            if model==LABEL:
                continue
            diff = (b-a)*[1,1,-1]
            delta = (1-a.mean(0)[:2]/b.mean(0)[:2])*100
            wins = (diff>0)
            summary.append(dict(dataset=ds,horizon=h,condition=c,reference=model,NMAE_drop=delta[0],
              NRMSE_drop=delta[1],COS_gain=diff[:,2].mean(),NMAE_wins=wins[:,0].sum(),
              NRMSE_wins=wins[:,1].sum(),COS_wins=wins[:,2].sum(),
              error_wins=wins[:,:2].all(1).sum(),all_wins=wins.all(1).sum()))
    return summary


def rank(summary):
    ref = pd.read_csv(OUT/'baselines.csv')
    assert len(ref)==154 and set(ref.model)==set(PAPER)
    tables = []
    for tag,(condition,net,water) in PANELS.items():
        for ds in (DS if water else DS[:2]):
            h = net if ds in PERIOD else water
            df = ref[(ref.dataset==ds)&(ref.panel==tag)].copy()
            assert len(df)==11 and (df.horizon==h).all()
            ours = summary.query("dataset==@ds and horizon==@h and condition==@condition and variant==@LABEL")
            assert len(ours)==1
            first = dict(panel=tag,dataset=ds,horizon=h,model=LABEL,source="measured 10 seeds",
                         **ours.iloc[0][KEY].to_dict())
            table = pd.concat([pd.DataFrame([first]),df],ignore_index=True)
            # 4-decimal ties share the same mark, next distinct value is underlined.
            for metric in KEY:
                shown = table[metric].map(lambda x:float("%.4f"%x))
                table[metric+"_rank"] = shown.rank(method="dense",ascending=(metric!="COS")).astype(int)
            tables.append(table)
    df = pd.concat(tables,ignore_index=True)
    save("main_tables",df[df.panel.isin(["V","VI"])])
    save("robustness_tables",df[df.panel.str.startswith("VII")])
    save("ranks",df[df.model==LABEL])


def overlap(ds,h,seed,arr):
    t = np.arange(len(arr["truth"]))[:,None]+np.arange(h)
    count = np.bincount(t.ravel())
    def avg(x):
        return np.bincount(t.ravel(),weights=x.ravel())/count
    y = avg(arr["truth"])
    out = []
    for name in ("TQD",LABEL):
        z = arr[name].astype(float)
        point = avg(z)
        m = avg((z-y[t])**2)
        agg = (point-y)**2
        var = avg((z-point[t])**2)
        np.testing.assert_allclose(m,agg+var,rtol=1.e-10,atol=1.e-18)
        M,A,V = np.array([m.sum(),agg.sum(),var.sum()])/np.square(y).sum()
        out.append(dict(dataset=ds,horizon=h,seed=seed,variant=name,mean_square=M,
                        aggregate_square=A,dispersion=V,cancellation=(V/M)))
    return out


def collect():
    tags = ["dataset","horizon"]
    grouped = {}
    for f in ("results","lead","direct","contributions","timing","coefficients","checks","sla"):
        data = pd.concat([pd.read_csv(paths(ds,h)/(f+".csv")) for ds,h in TASKS
                           if ds in PERIOD or f!="sla"],ignore_index=True)
        grouped[f] = data
        save("per_seed" if f=="results" else f,data)
    df = grouped["results"]
    assert len(df)==len(TASKS)*10*(len(v.ALL)+2*len(v.CONTROL))
    assert set(df.seed)==set(SEEDS) and set(df.variant)==set(v.ALL)
    summary = meanstd(df,tags+["condition","variant"],KEY)
    save("summary",summary)
    save("paired",compare(df))
    rank(summary)
    for f,group,cols in [
        ("lead",["lead","variant"],KEY),("direct",["variant"],KEY),
        ("contributions",["lead"],["level_abs","anchor_abs","energy_abs","total_abs","corrected_fraction","absolute_gain"]),
        ("sla",["variant","alpha"],["violation","cost"])]:
        res = meanstd(grouped[f],tags+group,cols)
        save(f+"_summary",res)
    costs = []
    for (ds,h,seed,m),part in grouped["sla"].groupby(tags+["seed","variant"]):
        assert len(part)==301
        for target in [.1,.15,.2]:
            hit = part[part.violation<=target].sort_values("cost")
            if not len(hit):
                raise ValueError("Target not met")
            costs.append(dict(dataset=ds,horizon=h,seed=seed,variant=m,target=target,
                    **hit.iloc[0][["alpha","cost","violation"]].to_dict()))
    save("sla_targets",costs)
    save("sla_targets_summary",meanstd(pd.DataFrame(costs),tags+["variant","target"],["cost","alpha","violation"]))
    decomposition = []
    for item in grouped["checks"].itertuples():
        ds,h = item.dataset,item.horizon
        path = paths(ds,h)/item.windows
        assert w.signature(path)==item.sha256
        if ds in PERIOD:
            with np.load(path) as arr:
                decomposition.extend(overlap(ds,h,item.seed,arr))
    save("overlap",decomposition)
    save("overlap_summary",meanstd(pd.DataFrame(decomposition),tags+["variant"],
                ["mean_square","aggregate_square","dispersion","cancellation"]))
    training = []
    for ds,h,k in w.TASKS:
        record = w.load(ds,h,k)
        for j,seed in enumerate(w.SEEDS):
            epoch = record["best"][j]
            training.append(dict(dataset=ds,horizon=h,seed=seed,fold=k,train_end=w.SPLITS[k][0],
                      validation_end=w.SPLITS[k][1],target_end=w.SPLITS[k][2],train_count=record["train"],
                      valid_count=record["valid"],best_epoch=epoch,epochs=record["epochs"][j],
                      val_RMSE=record["val"][epoch-1][j],factor=record["scale"],device=record["device"]))
    save("water_training",training)
    print("Saved",len(df),"metric rows,",len(training),"water fits,",len(grouped['checks']),"seed tasks")
