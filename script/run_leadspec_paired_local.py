"""Resume missing training folds in a single supervised queue on the Memo PC."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "leadspec_paired"
FULL = OUT / "full"
QUEUE = (("NLinear","cpu"), ("iTransformer","cpu"), ("HMformer","cuda"), ("PMDformer","cuda"))
STOP = OUT / "pause.request"


def state(stage, **info):
    value = dict(time=datetime.now().isoformat(timespec="seconds"), stage=stage,
                 pid=os.getpid(), **info)
    tmp = OUT / "supervisor.tmp"
    tmp.write_text(json.dumps(value, indent=2), encoding="utf8")
    tmp.replace(OUT / "supervisor.json")
    print(value, flush=True)


def worker(model, device, attempt):
    name = model or "report"
    args = [sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-u",
            str(ROOT / "run_train.py"), "--mode", "leadspec-paired",
            "--study-stage", "full" if model else "report"]
    if model:
        args.extend(["--pair-model", model, "--device", device])
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    flags = getattr(subprocess,"CREATE_NO_WINDOW",0) | getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0)
    with (OUT / (name + ".log")).open("ab") as log:
        child = subprocess.Popen(args, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, creationflags=flags)
        state("running", model=name, device=device, worker=child.pid, attempt=attempt)
        return child.wait()


def progress(model):
    root = FULL / "jobs" / model
    return sum(1 for _ in root.glob("*/split_*/meta.json")) + sum(1 for _ in root.glob("*/complete.json"))


def wait_for_baseline():
    """The supervised baseline queue holds this lock across worker restarts."""
    original = ROOT / "results" / "leadspec_temporal"
    lock = FileLock(str(original/"PMDformer_supervisor.lock"))
    while not STOP.exists():
        try:
            with lock.acquire(timeout=0):
                return True
        except Timeout:
            n = sum(1 for _ in (original/"full/jobs/PMDformer").glob("*/complete.json"))
            state("waiting_for_baseline", model="PMDformer", baseline_done=n,
                  remaining_order=[name for name,_ in QUEUE])
            time.sleep(45)
    return False


def main(cuda=False, only=None):
    if not wait_for_baseline():
        state("paused")
        return 0
    failures = []
    for model, device in QUEUE:
        if only is not None and model != only:
            continue
        if cuda:
            device = "cuda"
        retries = 0
        while retries < 3:
            if STOP.exists():
                state("paused", model=model)
                return 0
            before = progress(model)
            code = worker(model,device,retries+1)
            if code == 0:
                break
            state("exit",model=model,exit_code=code)
            if code in (130,3221225786,-1073741510):
                state("paused",model=model)
                return 1
            with (OUT/(model+".log")).open("rb") as log:
                log.seek(max(0, log.seek(0, os.SEEK_END)-1700))
                tail = log.read().lower()
            memory_error = any(token in tail for token in
                               (b"out of memory", b"winerror 1455", b"memoryerror"))
            if not memory_error and code not in (3221225477,-1073741819,3221226505,-1073740791):
                retries = 3
                break
            retries = 1 if progress(model)>before else retries+1
            time.sleep(90 if memory_error else 5)
        if retries >= 3:
            failures.append(model)
        if worker(None,"cpu",1):
            state("report_error",after=model)
    missing = {m: 40 - len(list((FULL/"jobs"/m).glob("*/complete.json"))) for m,_ in QUEUE}
    if any(missing.values()) or failures or not (FULL/"verified.json").exists():
        state("partial",missing=missing,failed=failures)
        return 1
    state("complete",missing=missing)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda",action="store_true",help="Use CUDA for all missing folds")
    parser.add_argument("--model", choices=[m for m,_ in QUEUE],
                        help="Resume missing folds for one backbone and refresh the paired report")
    options = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with FileLock(str(OUT/"supervisor.lock"),timeout=0):
        sys.exit(main(options.cuda, options.model))
