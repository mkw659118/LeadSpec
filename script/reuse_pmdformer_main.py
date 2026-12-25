"""Supply already completed PMDformer main fits to an existing LeadSpec paper run.

    python -u script/reuse_pmdformer_main.py                 # inspect only
    python -u script/reuse_pmdformer_main.py --apply --watch

Only jobs/.../main is populated. The full runner owns the folds, scores and reports.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.check_pmdformer_main import MODEL, cli, describe_job, load_json, rescore, sha
from exp.leadspec_paper import runner
from exp.leadspec_paper.common import save_json
import numpy as np


def setup(root):
    # Rebuild the same protocol as the two training commands, without opening a
    # training run or changing its configuration, progress, or fingerprints.
    run = cli.parse(["--mode", "leadspec-paper", "--plan", "--resume", str(root), "--device", "cpu"])
    run.root = root
    cli.settings(run)
    if run.smoke or run.profile != "FULL" or run.widths.get(MODEL) != 256:
        raise ValueError("Expected the full paper experiment (PMDformer d_model=256).")
    return run


def verify(folder, job, run):
    # rescore checks the signature, network, horizon, seed, split, scale, NPZ
    # checksum, forecast grid and all 600 original-scale target timestamps.
    _, meta = rescore(folder, job, run.signature)
    if run.keep_weights:
        checkpoint = folder/"best.pt"
        if not checkpoint.is_file() or sha(checkpoint) != meta.get("weights_sha256"):
            raise ValueError(f"Missing or damaged best.pt in {folder}")
    h = job[2]
    with np.load(folder/"pred.npz", allow_pickle=False) as data:
        val, curve = data["validation"], data["training"]
        if (val.shape != (301-h, h) or not np.isfinite(val).all() or (val < 0).any()
                or curve.shape != (meta["epochs"], 4) or not len(curve) or not np.isfinite(curve).all()
                or int(curve[:, 2].argmin())+1 != meta["best_epoch"]
                or float(curve[:, 2].min()) != meta["best_valid_rmse"]):
            raise ValueError(f"Invalid validation history in {folder}")
    return meta


def reserved(root, plan, number):
    """The serial runner writes progress *after* a job. Also reserve its next job."""
    if (root/"SUCCESS.json").exists():
        return True
    p = root/"progress.json"
    if not p.exists():
        return number <= 1
    progress = load_json(p)
    n = progress["completed"] + len(progress["failed"])
    if (progress["planned"] != len(plan) or not 1 <= n <= len(plan)
            or tuple(progress["last_job"]) != plan[n-1]):
        raise ValueError(f"Cannot confirm the running job order from {p}")
    return number <= n+1


def transfer(run, cache, plan, number, apply):
    """Check and atomically publish one complete main directory. Never merge files."""
    job = plan[number-1]
    if job[0] != MODEL:
        raise ValueError("Only PMDformer can be imported")
    rel = describe_job(*job)
    src, dst = cache/rel/"main", run.root/"jobs"/rel/"main"
    if (dst/"done.json").is_file():
        verify(dst, job, run)
        return "existing"
    if os.path.lexists(dst) or (dst.parent/"scores").exists() or reserved(run.root, plan, number):
        return "reserved"
    if not (src/"done.json").is_file():
        return "waiting"
    if not apply:
        verify(src, job, run)
        return "ready"
    # Stage outside jobs/ so the runner's */done.json glob cannot see a partial
    # copy. Neither hard links nor symlinks are used. We never copy any scores.
    with tempfile.TemporaryDirectory(dir=run.root, prefix=".pmd-stage-") as temp:
        stage = Path(temp)/"main"
        stage.mkdir()
        files = ["pred.npz", "done.json"] + (["best.pt"] if run.keep_weights else [])
        for name in files:
            shutil.copyfile(src/name, stage/name)
        verify(stage, job, run)
        dst.parent.resolve().relative_to(run.root)  # refuse an escaping symlink
        dst.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(dst) or (dst.parent/"scores").exists() or reserved(run.root, plan, number):
            return "reserved"
        try:
            stage.rename(dst)
        except OSError:
            if os.path.lexists(dst):
                return "reserved"
            raise
    return "imported"


def synchronize(run, check_dir, apply=False, watch=False, interval=20):
    cache = check_dir/"cache"/run.signature
    if not cache.is_dir():
        raise FileNotFoundError(f"No matching independent cache: {cache}. Check --check-dir and the run signature.")
    if run.root == check_dir or run.root in check_dir.parents or cache.resolve() == run.root:
        raise ValueError("Use separate run and independent-check directories.")
    plan = runner.jobs(run)
    targets = [i for i, j in enumerate(plan, 1) if j[0] == MODEL]
    if len(targets) != 40:
        raise ValueError(f"Unexpected number of PMDformer jobs: {len(targets)}")
    print(f"Source: {cache}\nDestination: {run.root}/jobs/PMDformer | apply={apply} watch={watch}")
    state = {}
    last_change = time.monotonic()
    while True:
        changed = False
        for number in targets:
            key = describe_job(*plan[number-1])
            if state.get(key) in ("imported", "existing"):
                continue
            status = transfer(run, cache, plan, number, apply)
            if state.get(key) != status:
                state[key] = status
                changed = True
                if status != "waiting":
                    print(f"[{number}] {key}: {status}", flush=True)
        counts = dict(Counter(state.values()))
        if changed:
            last_change = time.monotonic()
            print(datetime.now().isoformat(timespec="seconds"), counts, flush=True)
            if apply:
                save_json(check_dir/"reuse_status.json", dict(run=run.signature, source=str(cache),
                          destination=str(run.root), counts=counts, jobs=state))
        if not watch or not counts.get("waiting"):
            return counts
        if time.monotonic()-last_change > 3600:
            print("No new cache entries for an hour. Rerun after the independent job progresses.")
            return counts
        time.sleep(interval)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=ROOT/"results"/"full_01")
    p.add_argument("--check-dir", type=Path, default=ROOT/"results"/"pmdformer_main_check")
    p.add_argument("--apply", action="store_true", help="Install verified main fits. Otherwise inspect only.")
    p.add_argument("--watch", action="store_true", help="Also pick up new independent fits as they finish.")
    p.add_argument("--interval", type=int, default=20)
    args = p.parse_args()
    if args.interval <= 0 or (args.watch and not args.apply):
        p.error("Use a positive --interval. --watch requires --apply.")
    root, check = args.run_dir.resolve(strict=True), args.check_dir.resolve(strict=True)
    run = setup(root)
    # Serialize importers without interfering with either existing training process.
    with ((check/"reuse.lock").open("a+b") if args.apply else nullcontext()) as lock:
        if lock is not None:
            if os.name == "posix":
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            elif os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        counts = synchronize(run, check, args.apply, args.watch, args.interval)
    print("Final:", counts)
    if args.watch and counts.get("waiting"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
