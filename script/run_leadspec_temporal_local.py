"""Local supervisor for the temporal comparison, optionally one model per process.

The training entry point remains run_train.py. Each restart verifies existing
results, skips completed seeds and retries only the unfinished work.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "leadspec_temporal"
STOP = RUN / "pause.request"


def status(stage, **fields):
    info = dict(pid=os.getpid(), time=datetime.now().isoformat(timespec="seconds"),
                stage=stage, **fields)
    tmp = RUN / (PREFIX + "supervisor.tmp")
    tmp.write_text(json.dumps(info, indent=2), encoding="utf8")
    tmp.replace(RUN / (PREFIX + "supervisor.json"))
    print(info, flush=True)


def completed(model):
    if not model:
        return 0
    return sum(1 for _ in (RUN / "full" / "jobs" / model).glob("*/complete.json"))


def run():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(MPLBACKEND="Agg")
    if options.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    args = [sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-u",
            str(ROOT / "run_train.py"), "--mode", "leadspec-temporal",
            "--study-stage", "full", "--device", options.device]
    if options.model:
        args.extend(["--temporal-model", options.model])
    attempt = 0
    failures = 0
    while failures < 3:
        attempt += 1
        before = completed(options.model)
        if STOP.is_file():
            status("paused")
            return 0
        child = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        status("running", worker=child.pid, attempt=attempt)
        code = child.wait()
        if code == 0:
            status("complete", attempt=attempt)
            return 0
        state = RUN / "full" / ((options.model or "status") + ".json")
        record = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
        status("worker_exited", attempt=attempt, exit_code=code, last=record)
        if (record.get("pid") == child.pid and record.get("stage") == "interrupted") or \
                code in (-1073741510, 3221225786, 130) or STOP.is_file():
            break
        if completed(options.model) > before:
            failures = 0
        failures += 1
        if failures < 3:
            time.sleep(5)
    status("interrupted", exit_code=code, attempt=attempt)
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("HMformer", "PMDformer", "NLinear"))
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    options = parser.parse_args()
    PREFIX = options.model + "_" if options.model else ""
    RUN.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RUN / (PREFIX + "supervisor.lock")), timeout=0):
        sys.exit(run())
