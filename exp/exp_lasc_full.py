"""Full single-path census. Run via run_train.py --mode lasc-study --study-stage single-full."""
import csv
import json
import math
from pathlib import Path

import numpy as np
from exp.exp_lasc_supplement import MAIN, H, ROOT, SEEDS, ckpt, matrix
from exp.exp_lead_paths import EXTRA
from exp import exp_lasc_single_gate as single
from exp import exp_lasc_gate as gate

OUT = ROOT / "results" / "lasc_single_full"
TQD = OUT / "tqd"
GATES = OUT / "gates"
SCORES = OUT / "cases"


def save_csv(stem, rows):
    path = OUT / (stem + ".csv")
    tmp = path.with_suffix(".csv.partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def save_json(path, data):
    body = json.dumps(data, indent=1, allow_nan=False)
    if path.exists():
        if path.read_text(encoding="utf8") != body:
            raise ValueError("Record changed: " + str(path))
        return
    tmp = path.with_suffix(".partial")
    tmp.write_text(body, encoding="utf8")
    tmp.replace(path)


def inventory(data):
    archived = {(r["ds"], int(r["col"])) for r in gate.rows(gate.PRIOR / "harmonics.csv")}
    rows = []
    for ds, main in MAIN.items():
        z = matrix(ds)[:data["train_end"]]
        n = math.isqrt(z.shape[1])
        assert n*n == z.shape[1]
        for col, ratio in enumerate((z > 0).mean(0)):
            if col % (n+1) == 0:
                cohort = "diagonal"
            elif ratio <= .95:
                cohort = "low_coverage"
            elif (ds, col) in archived:
                cohort = "matched40"
            elif col == main:
                cohort = "main2"
            else:
                cohort = "remaining"
            rows.append(dict(ds=ds, col=col, src=col//n, dst=col%n, train_coverage=float(ratio),
                             cohort=cohort, included=int(cohort not in ("diagonal", "low_coverage"))))
    assert sum(r["cohort"] == "matched40" for r in rows) == 40
    assert sum(r["cohort"] == "main2" for r in rows) == 2
    return rows


def low_coverage_inventory(data):
    """Extra stress set. Eligibility uses train/validation only, with the original window check."""
    pool = [r for r in inventory(data) if r["cohort"] == "low_coverage"]
    for r in pool:
        good = matrix(r["ds"])[:data["val_end"], r["col"]] > 0
        # eval_split uses at least one origin with an observed past endpoint and 20 targets.
        def count(start, end):
            windows = np.lib.stride_tricks.sliding_window_view(good[start-1:end], 21)
            return int(windows.all(axis=1).sum())
        tr, val = count(96, data["train_end"]), count(data["train_end"], data["val_end"])
        r.update(complete_train=tr, complete_val=val, included=int(tr > 0 and val > 0),
                 cohort=("no_train_window" if not tr else "no_val_window" if not val else "low_usable"))
    return pool


def jobs_for(rows):
    # Keep all five seeds of a given path independently resumable.
    return [((r["ds"], r["col"], 96, 100, "TQD", s), r["cohort"])
            for s in SEEDS for r in rows if r["included"]]


def model_file(task, cohort):
    name = ckpt(task).name
    if cohort == "matched40":
        old, extra = ckpt(task), EXTRA / name
        assert old.is_file() ^ extra.is_file()
        return old if old.is_file() else extra
    if cohort == "main2":
        return ckpt((*task[:4], "fresh", task[-1]))
    return TQD / name


def run(stage, data, i, n):
    for p in (TQD, GATES, SCORES):
        p.mkdir(exist_ok=True, parents=True)
    low = stage.startswith("single-full-low")
    if low:
        stage = stage.replace("single-full-low", "single-full", 1)
    label = "low_" if low else ""
    rows = low_coverage_inventory(data) if low else inventory(data)
    jobs = jobs_for(rows)
    lock = OUT / (label + "protocol.json")
    if stage in ("single-full", "single-full-plan"):
        assert n == 1
        save_csv(label + "inventory", rows)
        save_json(lock, dict(
            inputs={ds:m["sha256"] for ds,m in data["networks"].items()},
            primary="TQD + LASC + single residual gate", history=96, fitted_horizon=20,
            train_end=2100, val_end=2400, end=3000, seeds=SEEDS, score_ranges=H,
            gate_training_ranges=gate.HORIZONS, validation_epochs=gate.STOPS,
            eligible=("Non-diagonal <=95% train coverage, at least one complete train and validation window each"
                      if low else "Non-diagonal paths with strictly >95% positive observations in train only"),
            single_source=single.stamp(), total_jobs=len(jobs),
            reuse=("No preexisting fits" if low else
                   "40 archived paired paths plus the full-sample fresh TQD of the two main paths"),
            macro="Equal path, seed and horizon weight. Report each network separately, too."))
        print("Plan", len(jobs), "jobs,", sum(r["included"] for r in rows), "paths")
        if stage == "single-full-plan":
            return
    if not lock.exists():
        raise ValueError("First run single-full-plan")
    protocol = json.loads(lock.read_text(encoding="utf8"))
    assert protocol["single_source"] == single.stamp() and protocol["total_jobs"] == len(jobs)
    if stage == "single-full-verify":
        from exp.exp_full_verify import verify
        assert n == 1
        return verify(jobs, label)
    if stage in ("single-full", "single-full-tqd"):
        from exp.exp_full_tqd import train_all
        train_all([j[0] for j in jobs[i::n] if j[1] in ("remaining", "low_usable")], TQD)
    if stage in ("single-full", "single-full-fit", "single-full-ready", "single-full-score"):
        from exp.exp_full_single import process
        process(jobs[i::n], stage)
    if stage in ("single-full", "single-full-report"):
        from exp.exp_full_report import report
        assert n == 1
        report(jobs, label)
    if stage not in ("single-full", "single-full-tqd", "single-full-fit", "single-full-ready",
                     "single-full-score", "single-full-report"):
        raise ValueError(stage)
