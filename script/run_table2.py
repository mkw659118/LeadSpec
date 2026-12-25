"""Rerun just the Table II baselines with the archived Table III training loop.

bash run_full_02.sh --plan --device cpu
bash run_full_02.sh --device cuda:0 --after-full-01
Repeating a command resumes validated splits in results/full_02 only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path
import platform
from statistics import mean
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

from filelock import FileLock
import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from exp import exp_leadspec_backbone_data as data
from exp import exp_leadspec_backbone_train as trainer
from exp.leadspec_paper import models
from exp.leadspec_paper.common import load_json, logging, save_csv, save_json, sha
from modules.LeadSpecBackbones import make_backbone
from modules.LeadSpecTemporal import make_temporal

# Run all overlapping models first. This is a new fit, never a replay of Table III.
OVERLAP = ("PMDformer", "HMformer", "iTransformer", "PatchTST")
ORDER = OVERLAP + tuple(m for m in models.MAIN if m not in OVERLAP and m != "TimesNet") + ("TimesNet",)
WIDTH = 64


def tasks(smoke):
    seeds = cfg.SEEDS[:1] if smoke else cfg.SEEDS
    return list(itertools.product(ORDER, cfg.DATASETS, cfg.HORIZONS, seeds))


def wait_for_full_01(folder, interval=60):
    """Read only two JSON files. Never touch the other process's lock or device."""
    protocol = load_json(folder / "protocol.json")
    if protocol["profile"] != "FULL":
        raise ValueError("Expected the FULL protocol in " + str(folder))
    marker = folder / "SUCCESS.json"
    print("Waiting for", marker, "(read only, no GPU allocated)", flush=True)
    while not marker.is_file():
        time.sleep(interval)
    result = load_json(marker)
    if result["status"] != "COMPLETE" or result["run"] != protocol["signature"]:
        raise ValueError("Invalid full_01 completion marker")
    print("full_01 completed. Starting Table II.", flush=True)


def checked_device(value):
    torch.set_num_threads(1)
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the activated Python environment.")
        device = torch.device("cuda", device.index or 0)
        torch.cuda.set_device(device)
        print("GPU:", torch.cuda.get_device_name(device))
    elif device.type != "cpu":
        raise ValueError("Use cpu or cuda:N.")
    return device


def protocol(smoke):
    if (cfg.MODEL_CONFIG["d_model"] != WIDTH or len(ORDER) != 11 or
            set(ORDER) != set(models.MAIN) or cfg.SPLITS != (2100, 2400, 3000) or
            cfg.HISTORY != 96 or cfg.SEEDS != tuple(range(2026, 2036)) or
            cfg.DATASETS != ("abilene", "geant") or cfg.HORIZONS != (5, 20) or
            cfg.TRAIN != dict(epochs=200, patience=40, batch_size=32, lr=.0005,
                              weight_decay=.0001, grad_clip=1., lr_patience=8, lr_decay=.5)):
        raise RuntimeError("The archived Table III protocol has changed")
    for ds in cfg.DATASETS:
        path = cfg.INPUT / (ds + ".csv")
        if sha(path) != cfg.DATA_HASH[ds]:
            raise ValueError("Unexpected dataset: " + str(path))
        data.series(ds)
    for name in ORDER:
        importlib.import_module("baselines." + models.ENTRY.get(name, (name,))[0])
    deps = (ROOT / "exp/leadspec_paper/dependencies.txt").read_text(encoding="utf-8").splitlines()
    deps += ["exp/exp_leadspec_backbone_train.py", "exp/leadspec_paper/models.py",
             "exp/leadspec_paper/common.py", "script/run_table2.py"]
    code = {f: hashlib.sha256((ROOT / f).read_text(encoding="utf-8-sig").encode()).hexdigest()
            for f in deps}
    opts = {m: {str(h): models.options(m, h, WIDTH, cfg.TRAIN["batch_size"])
                for h in cfg.HORIZONS} for m in ORDER}
    for opts_h in opts["xLSTM-Mixer"].values():
        opts_h["xlstm_embedding_dim"] = 256  # native default in baselines/xlstm_mixer.py
    info = dict(profile="SMOKE_NOT_FOR_PAPER" if smoke else "TABLE_II_ONLY", code=code,
                models=ORDER, options=opts, history=cfg.HISTORY, splits=cfg.SPLITS,
                datasets=cfg.DATA_HASH, horizons=cfg.HORIZONS, training=cfg.TRAIN,
                seeds=cfg.SEEDS[:1] if smoke else cfg.SEEDS, auxiliary_fits=0,
                smoke_epochs=1 if smoke else None, smoke_train_batches=2 if smoke else None,
                inference_batch=64, python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, scoring="DATP-Net clean, mean by target, original scale, "
                "NMAE NRMSE centered COS, then seed mean and equal network mean",
                trainer="Table III train_split: positive-prefix mean, masked L1, Adam, "
                "nonnegative predictions, cloned best aligned validation RMSE")
    info["signature"] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return info


@contextmanager
def factories(device):
    """Same process-local factory substitution as exp_leadspec_temporal.temporal_factory."""
    def build(name, h):
        if name in ("PMDformer", "HMformer"):
            return make_temporal(name, h)
        if name in ("PatchTST", "iTransformer", "FEDformer"):
            return make_backbone(name, h)
        return models.construct(name, h, WIDTH, cfg.TRAIN["batch_size"], device)

    previous = trainer.make_backbone
    try:
        trainer.make_backbone = build
        yield
    finally:
        trainer.make_backbone = previous


def one(root, job, device, smoke, signature):
    name, ds, h, seed = job
    work = trainer.folder(root, job)
    split = work / ("split_%d" % cfg.SPLITS[1])
    note = split / "meta.json"
    reused = note.exists()
    # Do not call run_job(), evaluate(), or train_job(): those schedule auxiliary fits.
    pred = trainer.get_split(job, work, *cfg.SPLITS, device, smoke, signature)
    meta = load_json(note)
    scale, _, _, truth, valid = data.test_grid(ds, h)
    if meta["scale"] != scale or pred.shape != (601-h, h):
        raise ValueError("Incorrect scale or prediction grid in " + str(split))
    with np.load(split / "pred.npz", allow_pickle=False) as z:
        curve = z["validation_rmse"]
        if (curve.shape != (meta["epochs"],) or not np.isfinite(curve).all() or
                int(curve.argmin())+1 != meta["best_epoch"] or
                float(curve.min()) != meta["validation_rmse"]):
            raise ValueError("Invalid best epoch in " + str(split))
    # Match the historical float32 conversion before target-wise aggregation.
    metrics, index, y, p = data.score(truth, (pred * scale).astype("f"), valid)
    targets = index + cfg.SPLITS[1]
    np.testing.assert_array_equal(targets, np.arange(*cfg.SPLITS[1:]))
    np.testing.assert_array_equal(y, data.series(ds)[0][targets, 0].astype("f"))
    row = dict(model=name, dataset=ds, horizon=h, seed=seed, targets=len(index),
               best_epoch=meta["best_epoch"], epochs=meta["epochs"], **metrics)
    trainer.save_arrays(work / "aligned.npz", target=targets, truth=y, base=p)
    save_json(work / "score.json", row)
    print("  %s %s best=%d/%d NMAE=%.9f NRMSE=%.9f COS=%.9f" %
          ("resume OK" if reused else "trained", job, meta["best_epoch"], meta["epochs"],
           *(row[m] for m in cfg.METRICS)), flush=True)
    return row


def aggregates(rows, seeds):
    """Only publish complete network/seed groups. Retain unrounded values."""
    groups = {}
    for r in rows:
        key = r["model"], r["dataset"], r["horizon"]
        cell = groups.setdefault(key, {})
        if r["seed"] in cell or r["seed"] not in seeds:
            raise ValueError("Duplicate or unexpected seed for " + str(key))
        cell[r["seed"]] = r
    networks, combined = [], []
    for name, h in itertools.product(models.MAIN, cfg.HORIZONS):
        pair = []
        for ds in cfg.DATASETS:
            cell = groups.get((name, ds, h), {})
            if len(cell) != len(seeds):
                continue
            values = {m: mean(cell[s][m] for s in seeds) for m in cfg.METRICS}
            pair.append(dict(model=name, dataset=ds, horizon=h, seeds=len(cell), **values))
        networks.extend(pair)
        if len(pair) == len(cfg.DATASETS):
            values = {m: mean(r[m] for r in pair) for m in cfg.METRICS}
            combined.append(dict(model=name, horizon=h, seeds=len(seeds), **values))
    return networks, combined


def publish(root, rows, seeds, smoke):
    tables = root / "tables"
    save_csv(tables / "main_per_seed.csv", rows)
    networks, combined = aggregates(rows, seeds)
    if networks:
        save_csv(tables / "main_by_network.csv", networks)
    if combined:
        save_csv(tables / "main.csv", combined)
    if not smoke:
        # Archived Table III figures are comparison targets only, never used for fitting.
        source = Path(__file__).with_name("table2_reference.json")
        if source.is_file():
            old = load_json(source)["original_III_base"]
            checks = []
            for r in combined:
                if r["model"] not in OVERLAP:
                    continue
                ref = old[r["model"]][str(r["horizon"])]
                record = dict(model=r["model"], horizon=r["horizon"])
                for k in cfg.METRICS:
                    record[k+"_new_II"] = r[k]
                    record[k+"_old_III"] = ref[k]
                    record[k+"_delta"] = r[k] - ref[k]
                checks.append(record)
            if checks:
                save_csv(tables / "comparison_to_original_III.csv", checks)
    return networks, combined


def run(root, device, smoke, info):
    jobs = tasks(smoke)
    rows, failed = [], []
    start = time.monotonic()
    def progress(stage, current=None):
        save_json(root / "progress.json", dict(stage=stage, planned=len(jobs), completed=len(rows),
                  failed=failed, current=current, elapsed_seconds=time.monotonic()-start,
                  updated=datetime.now().isoformat(timespec="seconds")))
    with factories(device):
        for i, job in enumerate(jobs, 1):
            progress("running", job)
            print("\n[%d/%d]" % (i, len(jobs)), *job, datetime.now().isoformat(timespec="seconds"))
            try:
                with logging(root / "logs" / "train" / (job[0] + ".log")):
                    row = one(root, job, device, smoke, info["signature"])
            except Exception as exc:
                failed.append(dict(job=job, error=repr(exc)))
                print("FAILED", job)
                traceback.print_exc()
            else:
                rows.append(row)
                publish(root, rows, info["seeds"], smoke)
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    if failed:
        progress("failed")
        raise RuntimeError("See progress.json for failed fits. Fix the issue and repeat the command.")
    networks, combined = publish(root, rows, info["seeds"], smoke)
    if len(rows) != len(jobs) or len(networks) != 44 or len(combined) != 22:
        raise RuntimeError("Incomplete Table II")
    status = "PASSED_SMOKE" if smoke else "COMPLETE"
    progress(status)
    save_json(root / "SUCCESS.json", dict(status=status, run=info["signature"], jobs=len(rows),
              completed=datetime.now().isoformat(), auxiliary_fits=0))
    print(status, "jobs=", len(rows), "tables=", root / "tables", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="cpu or cuda:N (default cuda:0)")
    parser.add_argument("--plan", action="store_true", help="Validate data, dependencies and plan only")
    parser.add_argument("--smoke", action="store_true", help="One short fit per cell in full_02_smoke only")
    parser.add_argument("--after-full-01", action="store_true",
                        help="Wait for results/full_01/SUCCESS.json before initializing CUDA")
    args = parser.parse_args(argv)
    results = ROOT / "results"
    root = results / ("full_02_smoke" if args.smoke else "full_02")
    if root.resolve() != results.resolve() / root.name:
        raise ValueError("Refusing a redirected output directory")
    info = protocol(args.smoke)
    print(info["profile"], "models:", ", ".join(ORDER))
    print("Train:", cfg.TRAIN, "d_model=64 where applicable, xLSTMTime/Mixer native embedding=256")
    print("Seeds:", list(info["seeds"]), "datasets:", cfg.DATASETS, "H:", cfg.HORIZONS)
    print("Main fits:", len(tasks(args.smoke)), "| auxiliary fits: 0 | output:", root)
    print("Input files & imports OK. Signature:", info["signature"], flush=True)
    if args.plan:
        checked_device(args.device)
        return 0
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "run.lock"), timeout=0), logging(root / "logs" / "01_main.log"):
        proto = root / "protocol.json"
        if proto.exists():
            if load_json(proto) != json.loads(json.dumps(info)):
                raise RuntimeError("Different settings, code, data or versions in " + str(root))
        elif (root / "jobs").exists():
            raise RuntimeError("Existing jobs without a protocol in " + str(root))
        else:
            save_json(proto, info)
        print(datetime.now().isoformat(), info["profile"], info["signature"])
        if args.after_full_01:
            wait_for_full_01(results / "full_01")
        device = checked_device(args.device)
        marker = root / "SUCCESS.json"
        if marker.exists():
            marker.replace(root / "previous_success.json")
        run(root, device, args.smoke, info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
