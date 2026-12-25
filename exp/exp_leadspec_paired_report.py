"""Read-only audit of paired predictions and export of fully matched table rows."""
from datetime import datetime
from statistics import mean

import numpy as np
from filelock import FileLock

from exp.exp_leadspec_paired import (MODELS, EXTRA, cfg, ds, train, source,
                                     partitions, read)
from exp.exp_leadspec_backbone_report import table_csv, write_text


def scores(y, pred):
    y, pred = y.astype("d"), pred.astype("d")
    a, b = y-y.mean(), pred-pred.mean()
    if not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError("Invalid predictions")
    return (np.abs(y-pred).sum() / (np.abs(y).sum()+1e-8),
            np.linalg.norm(y-pred) / (np.linalg.norm(y)+1e-8),
            a.dot(b) / (np.linalg.norm(a)*np.linalg.norm(b)+1e-8))


def check(out, spec, job, deep):
    name, network, h, seed = job
    original = source(name)
    src = train.folder(original, job)
    folder = train.folder(out, job) if name in EXTRA else src
    if not (folder / "complete.json").is_file():
        return None
    key = spec["protocol"]["reference"][original.parent.name]
    base = train.check_job(original, job, key, deep=deep)
    pair = read(folder / "complete.json")
    if name in EXTRA:
        if (pair["signature"] != spec["signature"] or pair["job"] != list(job)
                or pair["source"] != ds.digest(src/"complete.json")
                or pair["source_signature"] != key
                or pair["aligned"] != ds.digest(folder/"aligned.npz")):
            raise ValueError("Changed source or pair: "+str(folder))
        if deep:
            forecasts = {}
            for i, (cut, end) in enumerate(cfg.FOLDS):
                split = folder / ("split_%d" % cut)
                meta = read(split/"meta.json")
                if (ds.digest(split/"meta.json") != pair["fold_meta"][i]
                        or meta["signature"] != spec["signature"] or meta["job"] != list(job)
                        or (meta["stop"], meta["cut"], meta["end"]) != (cut-cfg.VALID_LENGTH,cut,end)
                        or meta["scale"] != ds.scale_at(network, cut-cfg.VALID_LENGTH)
                        or meta["pred_hash"] != ds.digest(split/"pred.npz")
                        or meta["model_hash"] != ds.digest(split/"best.pt")):
                    raise ValueError("Invalid fold: "+str(split))
                with np.load(split/"pred.npz", allow_pickle=False) as f:
                    forecasts["oof_%d" % cut] = f["pred"]
                    np.testing.assert_equal(np.min(f["validation_rmse"]),meta["validation_rmse"])
            coeff = ds.calibration(network,h,forecasts)
            with np.load(src/"windows.npz", allow_pickle=False) as raw:
                pred = ds.apply_readout(network,h,raw["base"],coeff.mean(0))
                _,_,_,truth,valid = ds.test_grid(network,h)
                calibrated = ds.score(truth,pred,valid)[3]
    with np.load(src/"aligned.npz",allow_pickle=False) as raw, np.load(folder/"aligned.npz",allow_pickle=False) as a:
        for field in ("target","truth","base"):
            np.testing.assert_array_equal(raw[field],a[field])
        np.testing.assert_array_equal(a["target"],np.arange(*cfg.SPLITS[1:]))
        np.testing.assert_array_equal(a["truth"],ds.series(network)[0][cfg.SPLITS[1]:,0].astype("f"))
        if deep and name in EXTRA:
            np.testing.assert_allclose(coeff,a["fold_coef"],rtol=1e-9,atol=1e-10)
            np.testing.assert_allclose(calibrated,a["calibrated"],rtol=1e-7,atol=1e-10)
        vals = {}
        for field in ("base","calibrated"):
            values = scores(a["truth"], a[field])
            expected = [pair["metrics"][field][k] for k in cfg.METRICS]
            np.testing.assert_allclose(values,expected,rtol=1e-10,atol=1e-12)
            if field=="base":
                np.testing.assert_allclose(values,[base["metrics"]["base"][k] for k in cfg.METRICS])
            vals.update({field+"_"+k:float(v) for k,v in zip(cfg.METRICS,values)})
    return dict(model=name,dataset=network,horizon=h,seed=seed,**vals)


def summary(values):
    rows=[]
    for model in MODELS:
        for h in cfg.HORIZONS:
            datasets={}
            for network in cfg.DATASETS:
                keys=[(model,network,h,s) for s in cfg.SEEDS]
                if not all(k in values for k in keys):
                    continue
                datasets[network]=[values[k] for k in keys]
            fields=[p+"_"+k for p in ("base","calibrated") for k in cfg.METRICS]
            if len(datasets)==len(cfg.DATASETS):
                datasets["mean"]=[{k:mean(datasets[d][i][k] for d in cfg.DATASETS) for k in fields}
                                  for i in range(len(cfg.SEEDS))]
            for network, samples in datasets.items():
                row=dict(model=model,dataset=network,horizon=h,seeds=len(samples))
                for k in fields:
                    if network=="mean":
                        row[k]=mean(mean(x[k] for x in datasets[d]) for d in cfg.DATASETS)
                    else:
                        row[k]=mean(x[k] for x in samples)
                for k in ("NMAE","NRMSE"):
                    row["drop_"+k]=100*(1-row["calibrated_"+k]/row["base_"+k])
                row["delta_COS"]=row["calibrated_COS"]-row["base_COS"]
                row["wins_both"]=sum(all(x["calibrated_"+k]<x["base_"+k] for k in ("NMAE","NRMSE"))
                                     for x in samples)
                rows.append(row)
    return rows


def latex(rows, detail=False):
    desc = ("各网络的预测结果" if detail else "Abilene 和 G\\'EANT 的等权平均结果")
    label="paired_by_network" if detail else "paired"
    lines=[r"\begin{table*}[!t]",r"\centering",r"\caption{各主干加入 LeadSpec 前后的预测性能。"+desc+"。}",
           r"\label{tab:"+label+"}",r"\footnotesize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.13}",
           r"\resizebox{.99\textwidth}{!}{%",r"\begin{tabular}{lc*{9}{r}}",r"\toprule",
           r" & & \multicolumn{3}{c}{NMAE $\downarrow$} & \multicolumn{3}{c}{NRMSE $\downarrow$} & \multicolumn{3}{c}{COS $\uparrow$} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
           r"主干 & $H$ & 原模型 & +LeadSpec & 降幅 & 原模型 & +LeadSpec & 降幅 & 原模型 & +LeadSpec & 变化 \\"]
    for d in (cfg.DATASETS if detail else ("mean",)):
        if detail:
            lines.extend([r"\midrule",r"\multicolumn{11}{l}{\textbf{"+("Abilene" if d=="abilene" else r"G\'EANT")+r"}} \\"])
        previous=None
        for row in rows:
            if row["dataset"]!=d:
                continue
            name=row["model"]
            if name!=previous:
                lines.append(r"\midrule")
            cells=[name if name!=previous else "",str(row["horizon"])]
            for k in cfg.METRICS:
                a,b=row["base_"+k],row["calibrated_"+k]
                for val in (a,b):
                    text=f"{val:.5f}"
                    if a!=b and val==(max(a,b) if k=="COS" else min(a,b)):
                        text=r"\textbf{"+text+"}"
                    cells.append(text)
                if k=="COS":
                    cells.append("$%+.5f$"%row["delta_COS"])
                else:
                    cells.append("$%.2f"%row["drop_"+k]+r"\%$")
            lines.append(" & ".join(cells)+r" \\")
            previous=name
    lines.extend([r"\bottomrule",r"\end{tabular}}",r"\par\smallskip",r"\begin{minipage}{.99\textwidth}\scriptsize",
                  r"每行使用相同主干、相同测试预测和相同的 10 个随机种子。对测试区间 $[2400,3000)$ 中指向同一时刻的滚动预测先取平均，再计算指标。"
                  r"粗体表示每对结果中表现更优的一项。误差降幅相对于各自的原模型计算，COS 变化为校准后减去校准前。仅列出完成配对的结果。",
                  r"\end{minipage}",r"\end{table*}"])
    return "\n".join(lines)+"\n"


def report(out, spec, verify=False):
    with FileLock(str(out/"report.lock"),timeout=180):
        jobs=[j for m in MODELS for j in partitions(m)]
        complete=all((train.folder(out if j[0] in EXTRA else source(j[0]),j)/"complete.json").exists()
                     for j in jobs)
        pairs={}
        for job in jobs:
            row=check(out,spec,job,verify or complete)
            if row is not None:
                pairs[job]=row
        rows=summary(pairs)
        if not rows:
            raise ValueError("No complete matched rows")
        if len(pairs)==len(jobs) and not complete:
            return report_after_race(out, spec, jobs)
        if verify:
            print("Verified paired predictions:",len(pairs),"/",len(jobs))
            return
        export(out,spec,pairs,rows,complete)


def report_after_race(out,spec,jobs):
    pairs={j:check(out,spec,j,True) for j in jobs}
    export(out,spec,pairs,summary(pairs),True)


def export(out,spec,pairs,rows,complete):
    table_csv(out/"paired_scores.csv",rows)
    table_csv(out/"per_seed.csv",list(pairs.values()))
    write_text(out/"Table_II_Paired.tex",latex(rows))
    write_text(out/"Table_II_Paired_Networks.tex",latex(rows,detail=True))
    stats=dict(signature=spec["signature"],time=datetime.now().isoformat(timespec="seconds"),
               completed=len(pairs),total=sum(len(partitions(m)) for m in MODELS),complete=complete,
               by_model={m:sum(j[0]==m for j in pairs) for m in MODELS},split="clean [2400,3000)")
    train.write_json(out/"summary.json",stats)
    if complete:
        train.write_json(out/"verified.json",stats)
    print(stats,flush=True)
