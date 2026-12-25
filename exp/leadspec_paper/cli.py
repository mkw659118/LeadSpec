"""Server CLI for a full, isolated rerun via run_train.py."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys
from datetime import datetime

from configs import LeadSpecBackbonesConfig as cfg
from .common import load_json, logging, save_json, verify_inputs
from .models import ENTRY, MODELS, TRANSFER, options
from .runner import jobs, run
from .training import split_plan

import numpy as np
import torch


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["leadspec-paper"], required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--run-dir", type=Path, help="New output folder, must not exist")
    dest.add_argument("--resume", type=Path, help="Resume an interrupted run with its stored settings")
    parser.add_argument("--smoke", action="store_true", help="Reduced pipeline test, never paper results")
    parser.add_argument("--plan", action="store_true", help="Check inputs, dependencies and job counts, then exit")
    parser.add_argument("--models", nargs="+", choices=MODELS, help="Optional limited run")
    parser.add_argument("--width", type=int, choices=[64, 256], help="Common d_model (default 256)")
    parser.add_argument("--compact", action="store_true",
                        help="Retain predictions and TQD main checkpoints only to save disk space")
    parser.add_argument("--fail-fast", action="store_true", help="Abort on the first job error")
    return parser.parse_args(argv)


def source_files():
    here = Path(__file__).resolve().parent
    dep = (here/"dependencies.txt").read_text(encoding="utf-8").splitlines()
    return sorted(set(["run_train.py", *dep, *(p.relative_to(cfg.ROOT).as_posix() for p in here.glob("*.py"))]))


def check_environment(args):
    import pandas
    for m in args.models:
        if m not in ("TQD", "NLinear"):
            importlib.import_module("baselines."+ENTRY.get(m, (m,))[0])
    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    args.device = torch.device(args.device)
    if args.device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Check the GPU-enabled PyTorch installation.")
        if args.device.index is None:
            args.device = torch.device("cuda:0")
        torch.cuda.set_device(args.device)
        print("GPU:", torch.cuda.get_device_name(args.device))
    elif args.device.type != "cpu":
        raise ValueError("Use cuda:N or cpu.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(int(os.environ.get("LEADSPEC_THREADS", "1")))
    print("Python", platform.python_version(), "PyTorch", torch.__version__, "numpy", np.__version__,
          "pandas", pandas.__version__, "device", args.device)


def settings(args):
    if args.resume:
        if args.models or args.width or args.compact or args.smoke:
            raise ValueError("Only use --resume DIR and optional --device/--plan/--fail-fast. Settings are restored.")
        old = load_json(args.resume/"protocol.json")
        user = old["settings"]
        args.smoke, args.models, args.width, args.keep_weights = (
            user["smoke"], user["models"], user["width"], user["keep_weights"])
    else:
        args.models = list(dict.fromkeys(args.models or MODELS))
        args.width = args.width or 256
        args.keep_weights = not args.compact
    check_environment(args)
    files = verify_inputs()
    args.profile = ("SMOKE_NOT_FOR_PAPER" if args.smoke else
                    "FULL" if set(args.models) == set(MODELS) else "SUBSET")
    args.seeds = cfg.SEEDS[:1] if args.smoke else cfg.SEEDS
    args.train = dict(cfg.TRAIN)
    args.infer_batch = 32
    if args.smoke:
        args.train.update(epochs=1, batch_size=4)
    args.widths = {m: (16 if m == "TimesNet" else args.width) if args.smoke else args.width for m in args.models}
    args.models = sorted(args.models, key=lambda m: m == "TimesNet")
    def digest(name):
        return hashlib.sha256((cfg.ROOT/name).read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()
    protocol = dict(settings=dict(smoke=args.smoke, models=args.models, width=args.width,
                                  keep_weights=args.keep_weights), profile=args.profile, files=files,
                    code={f: digest(f) for f in source_files()},
                    python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                    training=args.train, infer_batch=args.infer_batch, history=cfg.HISTORY, splits=cfg.SPLITS,
                    folds=cfg.FOLDS, prefix_validation=cfg.VALID_LENGTH, networks=cfg.DATASETS,
                    seeds=args.seeds, horizons=cfg.HORIZONS, calibrated=[m for m in args.models if m in TRANSFER],
                    c=cfg.C, ridge=cfg.RIDGE, smoke_train_batches=1 if args.smoke else None,
                    model_options={m: {str(h): options(m, h, args.widths[m], args.train["batch_size"])
                                      for h in cfg.HORIZONS} for m in args.models},
                    preprocessing="Positive prefix mean only, causal fill, observed training labels, nonnegative output",
                    loss="masked L1; Adam; select cloned best aligned validation RMSE",
                    scoring="clean; original scale; mean by target within split; NMAE NRMSE centered COS +1e-8; "
                            "mean over seeds then equally over networks. Later periods include zero targets.")
    args.signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if args.resume and args.signature != old["signature"]:
        raise RuntimeError("Resume refused: data, code, settings or runtime versions changed. Use a new run directory.")
    protocol["signature"] = args.signature
    if not args.plan and not args.resume:
        save_json(args.root/"protocol.json", protocol)
    fits = sum(len(list(split_plan(j[0]))) for j in jobs(args))
    print("Profile:", args.profile, "| models:", ", ".join(args.models))
    print("Networks:", cfg.DATASETS, "| H:", cfg.HORIZONS, "| seeds:", args.seeds)
    print("Training:", args.train, "| d_model:", args.widths, "| TQD hidden=256")
    print("Jobs:", len(jobs(args)), "| total fits including auxiliary splits:", fits)
    print("DATP-Net:", protocol["scoring"])
    print("Best checkpoint policy:", "all fits" if args.keep_weights else "only TQD main (--compact)")
    print("Data and imports OK. Run fingerprint:", args.signature, flush=True)


def main(argv=None):
    args = parse(argv)
    if args.plan:
        settings(args)
        return 0
    if args.resume:
        args.root = args.resume.resolve(strict=True)
        if not (args.root/"protocol.json").is_file():
            raise ValueError("Missing run protocol.json")
    else:
        stem = ("smoke_" if args.smoke else "run_")+datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.root = (args.run_dir or cfg.ROOT/"results"/"leadspec_server"/stem).resolve()
        args.root.mkdir(parents=True, exist_ok=False)
    print("RUN_DIR="+str(args.root), flush=True)
    # Advisory file lock releases automatically on process exit, including SSH interruptions.
    with (args.root/"run.lock").open("a+b") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        with logging(args.root/"logs"/"00_run.log"):
            print("\nRUN_DIR="+str(args.root), datetime.now().isoformat(), flush=True)
            settings(args)
            run(args)
    return 0
