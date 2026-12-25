"""Run the manuscript experiments sequentially and commit completed stages atomically."""
from __future__ import annotations

import gc
import itertools
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from . import studies, order
from .calibration import Case
from .common import describe_job, load_json, logging, save_csv, save_json, sha
from .models import TRANSFER
from .training import train_job

LOGS = {
    "main": "01_main", "transfer": "02_transfer", "later": "03_cross_period",
    "ablation": "04_ablation", "weights": "05_step_weights", "order": "06_misalignment",
    "sensitivity": "07_sensitivity", "diagnostic": "08_diagnostics", "validation": "09_validation"
}
FILES = dict(main=["main"], transfer=["transfer"], later=["later", "weekly"],
             ablation=["ablation"], weights=["weights", "curves"], order=["order"],
             sensitivity=["sensitivity", "subsets"], diagnostic=["diagnostic", "fixed_lead"],
             validation=["validation"])


def suites(job):
    name, ds, _, _ = job
    yield "main"
    if name in TRANSFER:
        yield "transfer"
    if name == "TQD":
        if ds == "abilene":
            yield "later"
        yield from ("ablation", "weights", "validation", "sensitivity", "diagnostic", "order")


def jobs(args):
    return list(itertools.product(args.models, cfg.DATASETS, cfg.HORIZONS, args.seeds))


def logpath(args, stage):
    return args.root/"logs"/(LOGS[stage]+".log")


def artifacts(stage):
    return {"main": ("aligned.npz",), "ablation": ("readouts.json",),
            "later": ("tail_aligned.npz", "later_aligned.npz")}.get(stage, ())


def complete(args, path, stage, fingerprint):
    marker = path/(stage+".done.json")
    if not marker.is_file():
        return False
    state = load_json(marker)
    return (state["run"] == args.signature and state["inputs"] == fingerprint and
            all((path/(key+".csv")).is_file() and sha(path/(key+".csv")) == state["files"][key]
                for key in FILES[stage]) and
            all((path.parent/key).is_file() and sha(path.parent/key) == state["artifacts"][key]
                for key in artifacts(stage)))


def evaluate(args, job, folder):
    path = folder/"scores"
    case = None
    fingerprint = {key.parent.name: sha(key) for key in sorted(folder.glob("*/done.json"))}
    primary, ctl, sensitivity = None, None, None
    for stage in suites(job):
        if complete(args, path, stage, fingerprint):
            continue
        with logging(logpath(args, stage)):
            print(f"\n{datetime.now().isoformat(timespec='seconds')} {stage} {describe_job(*job)}")
            if case is None:
                case = Case(args, job)
            if stage in ("main", "transfer"):
                if primary is None:
                    primary = studies.main_results(case)
                parts = [primary if stage == "transfer" or case.name == "TQD" else primary[:1]]
            elif stage in ("weights", "ablation"):
                if ctl is None:
                    ctl = studies.controls(case)
                if stage == "weights":
                    parts = [[ctl[k] for k in studies.WEIGHTS], studies.curves(case)]
                else:
                    parts = [[ctl[k] for k in studies.COMPONENTS]]
            elif stage in ("validation", "sensitivity"):
                if sensitivity is None:
                    sensitivity = studies.sensitivity(case)
                parts = sensitivity[:1] if stage == "validation" else sensitivity[1:]
            elif stage == "later":
                parts = studies.later(args, case)
            elif stage == "diagnostic":
                parts = studies.diagnostics(case)
            elif stage == "order":
                parts = [order.experiment(case, args.smoke)]
            else:
                raise ValueError(stage)
            hashes = {}
            for key, rows in zip(FILES[stage], parts):
                csvpath = path/(key+".csv")
                save_csv(csvpath, rows)
                hashes[key] = sha(csvpath)
                print(f"  {key} saved {len(rows)} rows: {csvpath}")
            if stage != "order":
                for row in parts[0]:
                    desc = " ".join(f"{k}={row[k]}" for k in ("period", "variant", "axis", "value", "c", "ridge")
                                    if k in row)
                    print(" ", desc, " ".join(f"{m}={row[m]:.9f}" for m in cfg.METRICS))
            save_json(path/(stage+".done.json"), dict(run=args.signature, inputs=fingerprint, files=hashes,
                      artifacts={k: sha(folder/k) for k in artifacts(stage)}))


def run(args):
    plan = jobs(args)
    success = args.root/"SUCCESS.json"
    if success.is_file():
        success.replace(args.root/"previous_success.json")
    started = time.monotonic()
    done, failed = 0, []
    for stage in LOGS:
        if any(stage in suites(job) for job in plan):
            with logpath(args, stage).open("a", encoding="utf8") as f:
                f.write(f"\n{datetime.now().isoformat()} {args.profile} {args.signature} | "
                        "DATP-Net aligned targets, clean | fixed_lead is diagnostic only\n")
    save_csv(args.root/"orders.csv", [r for h in cfg.HORIZONS for r in order.orders(h, args.smoke)])
    for number, job in enumerate(plan, 1):
        print(f"\n[{number}/{len(plan)}] {describe_job(*job)} {datetime.now().isoformat(timespec='seconds')}",
              flush=True)
        try:
            with logging(args.root/"logs"/"train"/(job[0]+".log")):
                folder = train_job(args, job)
            evaluate(args, job, folder)
            done += 1
        except Exception as err:
            failed.append(dict(job=list(job), error=repr(err)))
            print(f"FAILED {job}", file=sys.stderr)
            traceback.print_exc()
            if args.fail_fast:
                raise
        finally:
            save_json(args.root/"progress.json", dict(completed=done, planned=len(plan),
                      failed=failed, elapsed_seconds=time.monotonic()-started, last_job=list(job)))
            gc.collect()
            if args.device.type == "cuda":
                torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f"{len(failed)} job(s) failed. Inspect progress.json and logs. "
                           f"After correction use --resume {args.root}")
    from .report import summarize
    summarize(args)
    status = dict(status="PASSED_SMOKE" if args.smoke else "COMPLETE", profile=args.profile,
                  run=args.signature, jobs=len(plan), completed=datetime.now().isoformat(),
                  seconds=time.monotonic()-started)
    save_json(args.root/"SUCCESS.json", status)
    print(f"\n{status['status']} jobs={done} output={args.root} logs={args.root/'logs'}")
