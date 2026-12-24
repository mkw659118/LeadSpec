"""Paired DATP-Net study of PGSC-Lite on the unchanged TQD and rolling forecasts."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from exp import exp_datp_main as main
from exp import exp_pgsc_main as previous
from exp.exp_pgsc_folds import FOLDS, block, cache, load_fold
from exp.exp_selective_lasc import alignment
from layers.PGSCLite import PGSCLite
from script.compare_selective_lasc import metrics

OUT = main.ROOT/"results/pgsc_lite_datp_main"
LOCK = OUT/"selection.json"
sign = main.signature
rows = previous.rows
GRID = previous.STRENGTHS
LITE = "PGSC-Lite"


def save(stem, entries):
    path = OUT/(stem+".csv")
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    tmp.replace(path)


def sources():
    return {**previous.sources(), **{p.name:sign(p) for p in (
        Path(__file__), main.ROOT/"layers/PGSCLite.py", main.ROOT/"exp/exp_pgsc_main.py")}}


def name(job):
    return main.path_for(job).stem


def archived():
    previous.locked()
    previous.original()
    prior = previous.OUT
    check = json.loads((prior/"verified.json").read_text(encoding="utf8"))
    if check["status"]!="passed" or check["selection"]!=sign(previous.LOCK):
        raise ValueError("The reference study is unverified")
    for file, sha in check["files"].items():
        if sign(prior/file)!=sha:
            raise ValueError("Reference changed: "+file)
    records = {(r["dataset"],int(r["horizon"]),int(r["seed"])):r for r in rows(prior/"manifest.csv")}
    if set(records)!=set(main.JOBS):
        raise ValueError("Expected the complete 40-job comparison")
    return records


def val_scores(y, mask, prediction, factor):
    h = y.shape[1]
    *_, avg = alignment(mask,h,h)
    y,p = y*factor,prediction*factor
    return np.array([*metrics(avg(y),avg(p))[:2], *metrics(y[mask],p[mask])[:2],
                     *metrics(y[:,0][mask[:,0]],p[:,0][mask[:,0]])[:2]])


@torch.no_grad()
def fit_one(job, evidence):
    ds,h,seed = job
    w,net,_ = previous.frozen(job)
    lite = PGSCLite(w.history,range(1,h+1)).eval()
    parts = []
    for cut,end in FOLDS:
        sha = sign(cache(job,cut))
        if sha!=evidence[(*job,cut)]:
            raise ValueError("Inner TQD cache changed")
        fold = load_fold(job,cut)
        x,s,y,m = block(w,cut,end,fold["scale"])
        t = fold["pred"].double()
        z = lite.features(x,s,t).numpy()
        beta = previous.fit_gain(z,y,t.numpy(),m)
        parts.append(beta)
    # For a linear correction, averaging the coefficients once is exactly equivalent
    # to averaging the three unclipped corrections for every forecast.
    lite.coef.copy_(torch.stack(parts).mean(0))
    x,s,y,m = block(w,2100,2400,w.factor)
    q = previous.time_grid(2100,len(x),h)[1]
    t = main.predict(net,x,s,q).double()
    d = (lite.features(x,s,t)@lite.coef).numpy()
    base = t.numpy()
    ref = val_scores(y,m,base,w.factor)
    scores = []
    for k in GRID:
        v = val_scores(y,m,np.maximum(0.,base+k*d),w.factor)
        scores.append(dict(dataset=ds,horizon=h,seed=seed,strength=k,
                           NMAE=v[0],NRMSE=v[1],direct_NMAE=v[2],direct_NRMSE=v[3],
                           first_NMAE=v[4],first_NRMSE=v[5],relative_loss=float((v[:4]/ref[:4]).mean())))
    return lite.coef.numpy(),scores


def selection_scores(val):
    # One choice across all jobs. Both reporting conventions are weighted equally,
    # and the short setting has double weight as the primary endpoint.
    return {a:float(np.average([float(r["relative_loss"]) for r in val if float(r["strength"])==a],
                              weights=[2 if int(r["horizon"])==5 else 1 for r in val if float(r["strength"])==a]))
            for a in GRID}


def fit(records):
    evidence = {(r["dataset"],int(r["horizon"]),int(r["seed"]),int(r["first_target"])):r["checksum"]
                for r in rows(previous.OUT/"rolling.csv")}
    val,coefs = [],{}
    for job in main.JOBS:
        coefs[name(job)],results = fit_one(job,evidence)
        val.extend(results)
    scores = selection_scores(val)
    chosen = min(GRID,key=scores.get)
    save("validation",val)
    weights = {}
    for job in main.JOBS:
        weights[name(job)] = dict(tqd=records[job]["tqd_sha256"],beta=(chosen*coefs[name(job)]).tolist())
    lock = dict(model=LITE,history=96,horizons=main.HORIZONS,seeds=main.SEEDS,split=[2100,300,600],
                features=["DCT_smooth - TQD","(log1p(last) - log1p(DCT_smooth)) / lead**2"],
                fit="Mean of two-coefficient robust fits on three pre-existing expanding-window blocks",
                folds=FOLDS,rule="Both relative errors under aggregate and direct scoring. H5:H20=2:1.",
                scores=scores,chosen=chosen,weights=weights,data=main.HASH,source=sources(),
                previous=sign(previous.LOCK),validation=sign(OUT/"validation.csv"))
    LOCK.write_text(json.dumps(lock,indent=2),encoding="utf-8")
    print("Validation criterion",scores,"selected",chosen,flush=True)


def locked():
    spec = json.loads(LOCK.read_text(encoding="utf-8"))
    if (spec["source"]!=sources() or spec["previous"]!=sign(previous.LOCK) or
            spec["validation"]!=sign(OUT/"validation.csv") or spec["data"]!=main.HASH):
        raise ValueError("Inputs changed. Refit PGSC-Lite before testing")
    scores = selection_scores(rows(OUT/"validation.csv"))
    if spec["chosen"]!=min(GRID,key=scores.get):
        raise ValueError("Unexpected validation decision")
    return spec


def restore(job,spec):
    record = spec["weights"][name(job)]
    if record["tqd"]!=sign(main.path_for(job)):
        raise ValueError("TQD has changed")
    module = PGSCLite(spec["history"],range(1,job[1]+1)).eval()
    module.coef.copy_(torch.tensor(record["beta"],dtype=torch.float64))
    return module


def run(stage,shard="0/1"):
    if shard!="0/1":
        raise ValueError("Use the complete validation cohort")
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    original = archived()
    if stage=="pgsc-lite-fit" or (stage=="pgsc-lite" and not LOCK.exists()):
        fit(original)
    if stage!="pgsc-lite-fit":
        from exp.exp_pgsc_lite_test import evaluate
        evaluate(locked(),original)
