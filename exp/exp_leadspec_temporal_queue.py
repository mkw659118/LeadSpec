"""Dispatch independent model queues without changing the signed training code."""
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path

from filelock import FileLock
import torch

from exp import exp_leadspec_temporal as study


def run(args):
    model = getattr(args, "temporal_model", None)
    if args.study_stage in ("smoke", "plan"):
        return study.run(args)
    out = Path(args.output_dir).resolve() / "full"
    out.mkdir(parents=True, exist_ok=True)
    # A normal full run or report is exclusive. Different selected models may coexist.
    with ExitStack() as locks:
        for name in ((model,) if model else study.config.MODELS):
            locks.enter_context(FileLock(str(out / (name + ".lock")), timeout=0))
        if not model:
            return study.run(args)
        return resume(out, model, args.device)


def resume(out, model, device):
    torch.set_num_threads(1)
    key, protocol, jobs = study.plan(False)
    trainer = study.trainer
    expected = dict(signature=key, protocol=protocol)
    if json.loads((out / "protocol.json").read_text("utf8")) != expected:
        raise ValueError("Cannot resume a different experiment")
    study.verify_existing(protocol)
    device = study.device_name(device)
    selected = [j for j in jobs if j[0] == model]
    pending = []
    for job in selected:
        if (trainer.folder(out, job) / "complete.json").exists():
            trainer.check_job(out, job, key)
        else:
            pending.append(job)
    print(model, "device", device, "torch", torch.__version__,
          "pending", len(pending), "of", len(selected), flush=True)

    def update(stage, job=None, **extra):
        with FileLock(str(out / "temporal.lock"), timeout=180):
            records = [j for j in jobs if (trainer.folder(out, j) / "complete.json").is_file()]
            now = datetime.now().isoformat(timespec="seconds")
            details = dict(stage=stage, time=now, device=device, pid=os.getpid(), current=job,
                           completed=sum(j[0] == model for j in records), total=len(selected), **extra)
            trainer.write_json(out / (model + ".json"), details)
            workers = {}
            for name in protocol["models"]:
                path = out / (name + ".json")
                if path.exists():
                    workers[name] = json.loads(path.read_text("utf8"))
            if len(records) == len(jobs) and stage == "complete":
                if not (out / "verified.json").exists():
                    study.summarize(out, key, protocol, jobs)
                overall = "complete"
            elif any(x["stage"] == "running" for x in workers.values()):
                overall = "running"
            else:
                overall = "interrupted" if any(x["stage"] == "interrupted" for x in workers.values()) else "partial"
            trainer.write_json(out / "status.json", dict(stage=overall, time=now,
                               completed=len(records), total=len(jobs), workers=workers))

    current = None
    try:
        with study.temporal_factory():
            for current in pending:
                update("running", current)
                state = trainer.run_job(out, current, device, False, key)
                trainer.check_job(out, current, key, deep=True)
                print(*current, state, "verified", flush=True)
        current = None
        update("complete")
    except BaseException as exc:
        update("interrupted", current, error=repr(exc))
        raise
