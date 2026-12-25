"""Paired backbone tables. Never combine incomplete seeds with the final paper table."""
import csv
import io
import math
from statistics import mean, stdev

import numpy as np

from configs import LeadSpecBackbonesConfig as cfg
from exp.exp_leadspec_backbone_train import atomic, check_job, folder, write_json


def write_text(path,txt):
    atomic(path,lambda f:f.write(txt.encode("utf8")))


def table_csv(path,rows):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    write_text(path,buf.getvalue())


def name_of(backbone,mode):
    return backbone if mode=="base" else backbone+" + LeadSpec"


def main_tex(means,smoke,baselines=None):
    caption="统一数据划分和滚动评价下的主预测结果。各列最优值加粗，次优值加下划线。"
    if smoke:
        caption="流程自检，禁止作为论文结果。"
    lines=[r"\begin{table*}[!t]",r"\centering",r"\caption{"+caption+"}",r"\label{tab:main}",
           r"\footnotesize\setlength{\tabcolsep}{2.7pt}\renewcommand{\arraystretch}{1.12}",
           r"\resizebox{.997\textwidth}{!}{%",r"\begin{tabular}{l*{12}{c}}",r"\toprule",
           r" &\multicolumn{6}{c}{$H=5$}&\multicolumn{6}{c}{$H=20$}\\",
           r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
           r" &\multicolumn{3}{c}{Abilene}&\multicolumn{3}{c}{G\'EANT}"*2+r"\\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
           "方法"+r" & NMAE$\downarrow$ & NRMSE$\downarrow$ & COS$\uparrow$"*4+r"\\",r"\midrule"]
    methods=list(cfg.BACKBONES[1:] if baselines is None else baselines)+["TQD","TQD + LeadSpec"]
    for method in methods:
        if method=="TQD":
            lines.append(r"\midrule")
        fields=[method if method!=methods[-1] else r"\textbf{TQD + LeadSpec}"]
        for h in cfg.HORIZONS:
            for ds in cfg.DATASETS:
                for k in cfg.METRICS:
                    vals={m:means[ds,h,m][k] for m in methods}
                    unique=sorted(set(vals.values()),reverse=k=="COS")
                    rank=unique.index(vals[method])
                    value=f"{vals[method]:.5f}"
                    if rank<2:
                        value=(r"\textbf{" if not rank else r"\underline{")+value+"}"
                    fields.append(value)
        lines.append(" & ".join(fields)+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}}",r"\end{table*}"])
    return "\n".join(lines)+"\n"


def transfer_tex(pairs,smoke):
    cap=("仅用于训练流程自检。" if smoke else
         "跨主干校准实验。各列为两网络等权均值。降幅以同一主干未经校准的预测为参照，负值表示误差上升。")
    lines=[r"\begin{table*}[!t]",r"\centering",r"\caption{"+cap+"}",r"\label{tab:plug_and_play}",
           r"\footnotesize\renewcommand{\arraystretch}{1.14}\setlength{\tabcolsep}{2pt}",
           r"\begin{tabular*}{.99\textwidth}{@{\extracolsep{\fill}}lc*{8}{c}@{}}",r"\toprule",
           r" & & \multicolumn{3}{c}{NMAE $\downarrow$}&\multicolumn{3}{c}{NRMSE $\downarrow$}&\multicolumn{2}{c}{COS $\uparrow$}\\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
           r"主干 & $H$ & 基础 & 校准后 & 降幅 & 基础 & 校准后 & 降幅 & 基础 & 校准后\\",r"\midrule"]
    for i,name in enumerate(cfg.TRANSFER):
        if i:
            lines.append(r"\midrule")
        for h in cfg.HORIZONS:
            row=pairs["mean",h,name]
            data=[name,str(h)]
            for k in cfg.METRICS:
                a,b=row["base_"+k],row["cal_"+k]
                for x in (a,b):
                    text=f"{x:.5f}"
                    better=max(a,b) if k=="COS" else min(a,b)
                    if x==better:
                        text=r"\textbf{"+text+"}"
                    data.append(text)
                if k!="COS":
                    data.append(("%+.2f"%row["gain_"+k+"_pct"])+r"\%")
            lines.append(" & ".join(data)+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular*}",r"\end{table*}"])
    return "\n".join(lines)+"\n"


def describe(ds,h,model,samples):
    data=dict(dataset=ds,horizon=h,model=model,seeds=len(samples))
    for k in cfg.METRICS:
        vals=[a[k] for a in samples]
        data[k]=mean(vals)
        data[k+"_sd"]=stdev(vals) if len(vals)>1 else ""
    return data


def paired(ds,h,model,raw,cal):
    result=dict(dataset=ds,horizon=h,backbone=model,seeds=len(raw))
    rng=np.random.default_rng(2026)
    ids=rng.integers(0,len(raw),size=(10000,len(raw)))
    for k in cfg.METRICS:
        x,y=([a[k] for a in run] for run in (raw,cal))
        result["base_"+k],result["cal_"+k]=mean(x),mean(y)
        result["wins_"+k]=sum(b>a if k=="COS" else b<a for a,b in zip(x,y))
        if k=="COS":
            result["delta_COS"]=mean(y)-mean(x)
        else:
            if min(x)<=0:
                raise ValueError("Relative gain needs positive baseline error")
            result["gain_"+k+"_pct"]=100*(1-mean(y)/mean(x))
            if len(x)>1:
                b=100*(1-np.array(y)[ids].mean(1)/np.array(x)[ids].mean(1))
                result[k+"_lo95"],result[k+"_hi95"]=np.percentile(b,[2.5,97.5])
    return result


def report(out,jobs,key,smoke,verify_only=False):
    missing=[job for job in jobs if not (folder(out,job)/"complete.json").exists()]
    if missing:
        raise RuntimeError("%d jobs missing. Resume the full command. First missing: %s" %
                           (len(missing),missing[0]))
    seeds=cfg.SEEDS[:1] if smoke else cfg.SEEDS
    observations={}
    weights=[]
    for job in jobs:
        model,ds,h,s=job
        record=check_job(out,job,key,deep=True)
        modes=["base","calibrated"] if model in cfg.CALIBRATED else ["base"]
        if set(record["metrics"])!=set(modes):
            raise ValueError("Invalid pair for "+str(job))
        for mode in modes:
            obs=record["metrics"][mode]
            if not all(math.isfinite(obs[k]) for k in cfg.METRICS):
                raise ValueError("Nonfinite score")
            observations[ds,h,name_of(model,mode),s]=obs
        if model in cfg.CALIBRATED:
            with np.load(folder(out,job)/"aligned.npz",allow_pickle=False) as ar:
                weights.append(dict(dataset=ds,horizon=h,seed=s,backbone=model,
                                    **dict(zip(("a1","a2","b1","b2"),ar["coef"]))))
    if verify_only:
        print("Verified all jobs and paired rolling predictions:",len(jobs))
        return
    samples={}
    means={}
    seed_rows=[]
    models=list(cfg.BACKBONES)+[name_of(m,"calibrated") for m in cfg.CALIBRATED]
    for h in cfg.HORIZONS:
        for model in models:
            for ds in cfg.DATASETS:
                samples[ds,h,model]=[observations[ds,h,model,s] for s in seeds]
                means[ds,h,model]=describe(ds,h,model,samples[ds,h,model])
                for s in seeds:
                    seed_rows.append(dict(dataset=ds,horizon=h,model=model,seed=s,
                                         **observations[ds,h,model,s]))
            # Equal network weight for each paired seed. Balanced seeds make both orders identical.
            xs=[{k:mean(observations[ds,h,model,s][k] for ds in cfg.DATASETS)
                 for k in cfg.METRICS} for s in seeds]
            samples["mean",h,model]=xs
            means["mean",h,model]=describe("mean",h,model,xs)
            for k in cfg.METRICS:
                means["mean",h,model][k]=mean(means[ds,h,model][k] for ds in cfg.DATASETS)
    pairs={}
    for ds in (*cfg.DATASETS,"mean"):
        for model in cfg.CALIBRATED:
            for h in cfg.HORIZONS:
                row=paired(ds,h,model,samples[ds,h,model],samples[ds,h,name_of(model,"calibrated")])
                pairs[ds,h,model]=row
    table_csv(out/"per_seed.csv",seed_rows)
    table_csv(out/"coefficients.csv",weights)
    table_csv(out/"scores.csv",list(means.values()))
    table_csv(out/"paired.csv",list(pairs.values()))
    write_text(out/"Table_II.tex",main_tex(means,smoke))
    write_text(out/"Table_Plug_and_Play.tex",transfer_tex(pairs,smoke))
    write_json(out/"verified.json",dict(signature=key,jobs=len(jobs),seeds=len(seeds),
               evaluated_targets=600,split="clean test [2400,3000)",smoke=smoke))
    if smoke:
        print("SMOKE ONLY: training, calibration, scoring and table exports passed. Not paper results.")
    else:
        for (ds,h,name),p in pairs.items():
            if ds=="mean":
                print("%s H%d relative reductions: NMAE %+.3f%% NRMSE %+.3f%%" %
                      (name,h,p["gain_NMAE_pct"],p["gain_NRMSE_pct"]))
    print("Verified output:",out,flush=True)
