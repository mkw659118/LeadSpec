"""Extra OD paths selected without using validation or test targets."""
import json
import math
import numpy as np

from exp.exp_lasc_supplement import ROOT, MAIN, SEEDS, ckpt, matrix, tasks, train

OUT = ROOT / "results" / "lasc_explore"
EXTRA = OUT / "new_checkpoints"


def paths(data):
    result = {}
    for ds, info in data["networks"].items():
        z = matrix(ds)[:data["train_end"]]
        side = math.isqrt(z.shape[1])
        indices = np.arange(z.shape[1])
        skip = [*info["cols"], MAIN[ds]]
        remaining = indices[((z > 0).mean(0) > .95) & (indices % (side+1) != 0) & ~np.isin(indices, skip)]
        valid = np.where(z[:, remaining] > 0, z[:, remaining], np.nan)
        cv = np.nanstd(valid, axis=0) / np.nanmean(valid, axis=0)
        selected = np.argsort(cv, kind="stable")[np.floor((np.arange(10)+.5)*len(cv)/10).astype(int)]
        cols = remaining[selected].tolist()
        assert len(set(cols)) == 10 and not set(cols).intersection(skip)
        result[ds] = dict(excluded=skip, eligible=len(cv), cols=cols,
                          cv=cv[selected].tolist(), sha256=info["sha256"])
    return result


def models(data, new):
    if not new:
        return [t for t in tasks(data, False) if t[2:5] == (96, 100, "TQD")]
    selection = paths(data)
    return [(ds, col, 96, 100, "TQD", seed) for seed in SEEDS
            for ds, info in selection.items() for col in info["cols"]]


def model_path(task, new):
    return EXTRA / ckpt(task).name if new else ckpt(task)


def train_extra(data, i, n):
    EXTRA.mkdir(parents=True, exist_ok=True)
    if i == 0:
        file = OUT/"extra_plan.json"
        plan = dict(seeds=SEEDS, train_end=2100, val_end=2400, end=3000, networks=paths(data))
        value = json.dumps(plan, indent=2)
        if not file.exists():
            file.write_text(value, encoding="utf8")
        assert file.read_text(encoding="utf8") == value
        print(plan, flush=True)
    jobs = models(data, True)
    assert len(jobs) == len(set(jobs)) == 100
    for task in jobs[i::n]:
        train(task, destination=EXTRA)
