"""Standalone PMDformer main-table check. Reads full_01 but never writes into it.

From the project root:
    python -u script/check_pmdformer_main.py --device cuda:0
    python -u script/check_pmdformer_main.py --audit-only
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime
import itertools
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from exp import exp_leadspec_backbone_data as data
from exp.leadspec_paper import cli, training
from exp.leadspec_paper.common import (atomic, describe_job, load_json, logging, save_csv,
                                      save_json, save_npz, sha)

MODEL = "PMDformer"
# Rounded historical manuscript entries only. Never used to fit or select a checkpoint.
# Columns in both tables: NMAE, NRMSE, centered COS.
TABLE_II = {
    (5, "abilene"): (.6333, .6745, .4907), (5, "geant"): (.4757, .5912, .5193),
    (20, "abilene"): (.7849, .7987, .1717), (20, "geant"): (.5352, .6422, .3705),
}
TABLE_III_BASE = {5: (.51815, .59538, .57654), 20: (.65200, .72279, .28965)}


def fit_main(args, job, folder):
    """Use exactly the full runner's optimizer, validation, early stopping and restored weights."""
    pred, val, curve, info, state = training.learn(args, job, *cfg.SPLITS)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder/"pred.npz"
    save_npz(file, forecast=pred, validation=val, training=curve, scale=info["scale"],
             first_target=cfg.SPLITS[1], history=cfg.HISTORY)
    if args.keep_weights:
        atomic(folder/"best.pt", lambda f: torch.save(state, f), binary=True)
        info["weights_sha256"] = sha(folder/"best.pt")
    info.update(run=args.signature, pred_sha256=sha(file))
    save_json(folder/"done.json", info)


def rescore(folder, job, signature):
    """Independently reconstruct the 600 aligned targets from normalized forecasts."""
    _, ds, h, _ = job
    meta = load_json(folder/"done.json")
    if (meta["run"] != signature or meta["job"] != list(job) or
            (meta["train_end"], meta["val_end"], meta["end"]) != cfg.SPLITS or
            meta["pred_sha256"] != sha(folder/"pred.npz")):
        raise ValueError(f"Invalid main record or incompatible settings in {folder}")
    scale, _, _, truth, valid = data.test_grid(ds, h)
    with np.load(folder/"pred.npz", allow_pickle=False) as z:
        if (float(z["scale"]) != scale or int(z["history"]) != cfg.HISTORY or
                int(z["first_target"]) != cfg.SPLITS[1] or z["forecast"].shape != (601-h, h)):
            raise ValueError(f"Unexpected scaler or origin grid in {folder}")
        # Identical casting order to exp.leadspec_paper.calibration.Block.initial.
        pred = (z["forecast"].astype("d")*scale).astype("f")
    metrics, ids, y, _ = data.score(truth, pred, valid)
    np.testing.assert_array_equal(ids+cfg.SPLITS[1], np.arange(*cfg.SPLITS[1:]))
    np.testing.assert_array_equal(y, data.series(ds)[0][2400:3000, 0].astype("f"))
    return metrics, meta


def published(job_dir, stage, job, signature):
    """Only read committed full-run rows. The calibrated row is intentionally excluded."""
    path = job_dir/"scores"
    marker = path/(stage+".done.json")
    if not marker.is_file():
        return None
    meta = load_json(marker)
    file = path/(stage+".csv")
    if (meta["run"] != signature or meta["files"][stage] != sha(file) or
            meta["inputs"]["main"] != sha(job_dir/"main"/"done.json")):
        raise ValueError(f"Stale or damaged {stage} data at {path}")
    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["variant"] == MODEL]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one PMDformer baseline in {file}")
    r = rows[0]
    if (r["model"], r["dataset"], int(r["horizon"]), int(r["seed"])) != job or int(r["targets"]) != 600:
        raise ValueError(f"Wrong PMDformer condition in {file}")
    return np.array([float(r[k]) for k in cfg.METRICS])


def check_one(args, job, source, cache, audit_only):
    rel = describe_job(*job)
    shared = source/"jobs"/rel if source else None
    own = cache/rel/"main"
    if shared and (shared/"main"/"done.json").is_file():
        folder, origin = shared/"main", "full_run"
    elif audit_only:
        return None
    else:
        if not (own/"done.json").exists():
            fit_main(args, job, own)
        folder, origin = own, "independent"
    metrics, meta = rescore(folder, job, args.signature)
    stage_values = {}
    if origin == "full_run":
        for key in ("main", "transfer"):
            v = published(shared, key, job, args.signature)
            if v is not None:
                stage_values[key] = v
                np.testing.assert_allclose(v, [metrics[k] for k in cfg.METRICS], rtol=0, atol=1e-12,
                                           err_msg=f"{rel} {key} differs from saved window forecasts")
    verified = len(stage_values) == 2
    diff = ""
    if verified:
        diff = float(np.max(np.abs(stage_values["main"]-stage_values["transfer"])))
        if diff != 0.0:
            raise ValueError(f"{rel}: new Table II vs III baseline max difference {diff}")
    print(f"{rel} | {origin} | epoch={meta['best_epoch']}/{meta['epochs']} | "
          + " ".join(f"{k}={v:.7f}" for k, v in metrics.items())
          + (" | main == transfer" if verified else " | pair pending"), flush=True)
    return dict(dataset=job[1], horizon=job[2], seed=job[3], source=origin,
                targets=600, best_epoch=meta["best_epoch"], epochs=meta["epochs"],
                **metrics, pair_verified=int(verified), pair_max_abs_diff=diff)

def comparisons(rows):
    """Only form cross-network means for matching seeds, without rounding."""
    out = []
    grouped = {(r["horizon"], r["dataset"], r["seed"]): r for r in rows}
    if len(grouped) != len(rows):
        raise ValueError("Duplicated network/horizon/seed")
    for h in cfg.HORIZONS:
        paired = [s for s in cfg.SEEDS if all((h, ds, s) in grouped for ds in cfg.DATASETS)]
        if not paired:
            continue
        networks = []
        for ds in cfg.DATASETS:
            obs = [grouped[h, ds, s] for s in paired]
            mean = np.mean([[r[m] for m in cfg.METRICS] for r in obs], axis=0)
            networks.append(mean)
            out.extend(compare(h, ds, len(paired), mean, TABLE_II[h, ds]))
        ref = np.mean([TABLE_II[h, d] for d in cfg.DATASETS], axis=0)
        out.extend(compare(h, "mean", len(paired), np.mean(networks, axis=0), ref, TABLE_III_BASE[h]))
    return out


def compare(h, ds, n, values, table2, table3=None):
    for i, metric in enumerate(cfg.METRICS):
        score = float(values[i])
        yield dict(horizon=h, dataset=ds, paired_seeds=n, metric=metric, current=score,
                   old_II=table2[i], delta_II=score-table2[i],
                   old_III_base=table3[i] if table3 else "",
                   delta_III=score-table3[i] if table3 else "")


def report(results, rows, expected, smoke, final=False):
    pairs = sum(r["pair_verified"] for r in rows)
    table = comparisons(rows)
    if smoke:
        status = "SMOKE_NOT_FOR_PAPER"
    elif len(rows) != expected:
        status = "PENDING"
    elif len(rows) < 40:
        status = "PREVIEW"
    elif pairs == 40:
        status = "VERIFIED_40_PAIRS"
    else:
        status = "MAIN_COMPLETE_PAIR_CHECK_PENDING"
    # Empty this invocation's report if no matching records exist, even after an older audit.
    for filename, values in (("per_seed.csv", rows), ("comparison.csv", table)):
        if values:
            save_csv(results/filename, values)
        else:
            atomic(results/filename, lambda f: f.write(""))
    save_json(results/"status.json", dict(status=status, completed=len(rows), expected=expected,
              full_run_rows=sum(r["source"] == "full_run" for r in rows), verified_pairs=pairs))
    if final:
        print("\nSigned deltas = current minus historical manuscript. Lower errors and higher COS are better.")
        print(" H  network  seeds  metric    current     old II       delta      old III     delta")
        for r in table:
            s = (f"{r['horizon']:2d}  {r['dataset']:8}  {r['paired_seeds']:3}    {r['metric']:5}   "
                 f"{r['current']:.6f}    {r['old_II']:.6f}    {r['delta_II']:+.6f}")
            if r["dataset"] == "mean":
                s += f"    {r['old_III_base']:.6f}   {r['delta_III']:+.6f}"
            print(s)
        print(f"{status}: {len(rows)}/{expected} main records. Verified new main/transfer pairs: {pairs}/{expected}.")
        print("Only full-run rows with both committed scores count toward this check.")
        print("Output:", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--source-run", type=Path, default=ROOT/"results"/"full_01")
    parser.add_argument("--out", type=Path, default=ROOT/"results"/"pmdformer_main_check")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="One real seed for all four conditions")
    mode.add_argument("--audit-only", action="store_true", help="Only verify available full-run rows. No training.")
    mode.add_argument("--standalone", action="store_true", help="No source run. Use the default paper settings.")
    mode.add_argument("--smoke", action="store_true", help="Independent one-batch integration check")
    args = parser.parse_args()
    source = None if args.standalone or args.smoke else args.source_run.resolve()
    out = args.out.resolve()
    if source and (out == source or source in out.parents):
        parser.error("Choose a separate output directory outside the running paper experiment.")
    if source and not (source/"protocol.json").is_file():
        parser.error(f"No protocol.json at {source}. Specify the actual --source-run or use --standalone.")
    label = ("smoke" if args.smoke else "audit" if args.audit_only else
             "quick" if args.quick else "standalone" if args.standalone else "all")
    results = out/label
    out.mkdir(parents=True, exist_ok=True)
    with (out/"check.lock").open("a+b") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        with logging(results/"check.log"):
            print(f"\n{datetime.now().isoformat()} PMDformer | {label} | source={source} | results={results}")
            # --plan makes settings() validate the source fingerprint without writing or running any jobs.
            flags = ["--mode", "leadspec-paper", "--plan", "--device", "cpu" if args.audit_only else args.device]
            flags += ["--resume", str(source)] if source else ["--models", MODEL]
            if args.smoke:
                flags.append("--smoke")
            run = cli.parse(flags)
            with (results/"source_plan.log").open("w", encoding="utf-8") as plan, redirect_stdout(plan):
                cli.settings(run)
            if MODEL not in run.models or run.widths[MODEL] != 256 or run.smoke != args.smoke:
                raise ValueError("Expected the full-width 256 PMDformer paper protocol. Smoke runs cannot be mixed.")
            seeds = run.seeds[:1] if args.quick else run.seeds
            jobs = [(MODEL, ds, h, s) for s, h, ds in itertools.product(seeds, cfg.HORIZONS, cfg.DATASETS)]
            print(f"PMDformer only | device={run.device} | d_model=256 | {len(jobs)} main conditions | "
                  f"zero calibration folds | seeds={list(seeds)} | audit_only={args.audit_only}")
            print(f"Data and source protocol OK: {run.signature}. Training settings: {run.train}")
            if args.smoke or args.quick:
                print("Diagnostic preview only. Do not report this as a ten-seed estimate.")
            cache = out/"cache"/run.signature
            rows = []
            for j, job in enumerate(jobs, 1):
                print(f"[{j}/{len(jobs)}] {describe_job(*job)}", flush=True)
                record = check_one(run, job, source, cache, args.audit_only)
                if record is None:
                    continue
                rows.append(record)
                report(results, rows, len(jobs), run.smoke)
                if job[1] == cfg.DATASETS[-1]:
                    for r in comparisons(rows):
                        if r["horizon"] == job[2] and r["dataset"] == "mean":
                            print(f"  H={job[2]} n={r['paired_seeds']} {r['metric']} mean={r['current']:.6f} "
                                  f"old_II={r['old_II']:.6f} old_III_base={r['old_III_base']:.6f}")
            report(results, rows, len(jobs), run.smoke, final=True)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
