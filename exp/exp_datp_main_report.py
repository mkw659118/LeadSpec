"""Network columns of Tables V and VI. Score each repeat before averaging repeats."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from exp.exp_datp_main import (DATP, DATASETS, HASH, HORIZONS, JOBS, OUT, ROOT, SEEDS,
                                branches, dataset, fit_phase, load, newnet, path_for,
                                signature, sources, LASCSingleGate)
from script.compare_selective_lasc import metrics

REFERENCE = ROOT / "script/datp_main_network.csv"
KEYS = ("NMAE", "NRMSE", "COS")
OURS = "TQD + LASC + Single-Gate"
PAIRS = [(ds, h) for h in HORIZONS for ds in DATASETS]
REF = "DATP-Net"


def write(name, rows):
    with (OUT / (name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def aggregate(windows):
    """Reproduce aggregate_series_by_time for complete scalar test labels, stride 1."""
    if windows.ndim != 2 or not windows.size or not np.isfinite(windows).all():
        raise ValueError("Expected a finite complete window grid")
    n, h = windows.shape
    ix = (np.arange(n)[:, None] + np.arange(h)).ravel()
    count = np.bincount(ix)
    return (np.bincount(ix, weights=windows.ravel()) / count).astype("f")


def reference():
    if signature(REFERENCE) != "34b723f3ff893484a68a678383e2a1c96ec1cf1e2c42822ce6b8779a4627888b":
        raise ValueError("Check transcription of paper Tables V and VI")
    with REFERENCE.open(encoding="utf-8-sig", newline="") as f:
        ref = {(r["dataset"], int(r["horizon"]), r["model"]):
               np.array([float(r[k]) for k in KEYS]) for r in csv.DictReader(f)}
    models = list(dict.fromkeys(k[-1] for k in ref))
    if len(models) != 12 or set(ref) != {(ds, h, m) for ds, h in PAIRS for m in models}:
        raise ValueError("Incomplete reference")
    return models, ref


@torch.no_grad()
def score_job(job, records, curves, manifest):
    ds, h, seed = job
    w = dataset(ds, h)
    saved = load(job)
    if (np.argmin(saved["val"]) + 1 != saved["best"] or
            min(saved["gate_trace"], key=lambda r: r[-1])[0] != saved["gate_best"]):
        raise ValueError("Wrong validation checkpoint")
    net = newnet("TQD").eval()
    net.load_state_dict(saved["tqd"])
    phase = fit_phase(w, ds, 2100)
    torch.testing.assert_close(phase.coef, saved["phase"], atol=1.e-12, rtol=0.)
    gate = LASCSingleGate().eval()
    gate.load_state_dict(saved["gate"])
    args, truth, mask = branches(w, net, phase, "test")
    if not mask.all() or mask.shape != (601-h, h):
        raise ValueError("Invalid test grid")
    single = gate(*args)
    raw = dict(truth=(truth*w.factor).astype("f"), tqd=(args[0].numpy()*w.factor).astype("f"),
               single_gate=(single["prediction"].numpy()*w.factor).astype("f"))
    f = OUT/"windows"/(path_for(job).stem+".npz")
    np.savez_compressed(f, **raw)
    y, t, p = [aggregate(arr) for arr in raw.values()]
    np.testing.assert_array_equal(y, w.values[2400:, 0].astype("f"))
    common = dict(dataset=ds, horizon=h, seed=seed)
    for name, val in (("TQD", t), (OURS, p)):
        records.append(dict(**common, model=name, **dict(zip(KEYS, metrics(y, val)))))
    for j in range(len(y)):
        curves.append(dict(**common, time=2400+j, truth=float(y[j]), TQD=float(t[j]), single_gate=float(p[j])))
    manifest.append(dict(**common, tqd_epoch=saved["best"], epochs=len(saved["val"]),
                         gate_epoch=saved["gate_best"], windows=len(mask), targets=len(y),
                         weight_file=str(path_for(job).relative_to(ROOT)), sha256=signature(path_for(job)),
                         predictions_sha256=signature(f)))


def summarize(records):
    models, history = reference()
    main, pairs = [], []
    for ds, h in PAIRS:
        base = {model: history[ds, h, model] for model in models}
        groups = {}
        for model in ("TQD", OURS):
            rows = sorted((r for r in records if (r["dataset"], r["horizon"], r["model"]) == (ds, h, model)),
                          key=lambda r: r["seed"])
            if [r["seed"] for r in rows] != list(SEEDS):
                raise ValueError("Missing or duplicate seed")
            groups[model] = np.array([[r[k] for k in KEYS] for r in rows])
        mean = {**base, **{m: g.mean(0) for m, g in groups.items()}}
        for m, v in mean.items():
            sd = groups[m].std(0, ddof=1) if m in groups else [""] * 3
            main.append(dict(paper_table="V" if h == 5 else "VI", dataset=ds, horizon=h, model=m,
                             source="new" if m in groups else "paper", **dict(zip(KEYS, v)),
                             **{k+"_std": s for k, s in zip(KEYS, sd)}))
        for j, k in enumerate(KEYS):
            direction = 1 if k == "COS" else -1
            a, b, c = mean[REF][j], mean["TQD"][j], mean[OURS][j]
            best = max(models[1:], key=lambda m: direction*mean[m][j])
            wins = int(((groups[OURS][:, j] - groups["TQD"][:, j])*direction > 0).sum())
            pairs.append(dict(dataset=ds, horizon=h, metric=k, DATP_Net=a, TQD=b, single_gate=c,
                              gain_over_DATP=direction*(c-a), gain_over_TQD=direction*(c-b),
                              error_reduction_pct="" if k == "COS" else 100*(a-c)/a,
                              paired_TQD_wins=wins, best_other=best, best_other_value=mean[best][j],
                              rank_vs_paper=1+sum(direction*(round(float(v[j]), 4)-round(float(c), 4)) > 0
                                                  for v in base.values())))
        print(ds, h, *[m+" "+np.array2string(mean[m], precision=6) for m in (REF,"TQD",OURS)])
    return main, pairs


def evaluate():
    (OUT / "windows").mkdir(exist_ok=True)
    checked = OUT / "verified.json"
    if checked.exists():
        checked.write_text('{"status":"pending"}', encoding="utf8")
    reference()
    records, curves, manifest = [], [], []
    for job in JOBS:
        score_job(job, records, curves, manifest)
    main, pairs = summarize(records)
    write("main_table", main)
    write("comparisons", pairs)
    write("per_seed", records)
    write("predictions", curves)
    write("manifest", manifest)
    recipe = dict(paper="main(1).pdf, p. 10, Tables V and VI, network columns only",
                  paper_sha256="94697dfc86e6811e1804343226cc337a463522366912d3b0c8c9974ceadd0083",
                  reference_sha256=signature(REFERENCE), data_sha256=HASH, sources=sources(),
                  history=96, horizons=HORIZONS, seeds=SEEDS, split=[2100, 300, 600], device="cpu",
                  tqd="per horizon, Adam .0005, weight decay .0001, batch 32, L1, max 200, patience 40",
                  gate="per horizon, full-batch Adam .01, validation at 2/5/10/20",
                  selection="TQD: validation aggregated RMSE. Gate: validation relative window NMAE and NRMSE.",
                  test="Mean overlapping predictions by time before scoring, then mean over 10 seeds.")
    (OUT/"protocol.json").write_text(json.dumps(recipe, indent=2), encoding="utf8")
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT/"script/verify_datp_main.py"),
                    str(DATP.resolve())], check=True)
