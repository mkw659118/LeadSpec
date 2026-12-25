"""Run-local provenance, transactional writes and independent experiment logs."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg

FUTURE = cfg.ROOT / "datasets" / "LeadSpecPaper" / "abilene_later.npz"
FUTURE_HASH = "c5b50003e44e6e9ca5ef782de90fe1cc5d64bd5c90e4d147bae415d266b2045d"


def sha(p):
    obj = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            obj.update(block)
    return obj.hexdigest()


def atomic(path, writer, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with (tmp.open("wb") if binary else tmp.open("w", encoding="utf-8", newline="")) as f:
        writer(f)
    os.replace(tmp, path)


def save_json(path, obj):
    atomic(path, lambda f: json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_npz(path, **arrays):
    atomic(path, lambda f: np.savez_compressed(f, **arrays), binary=True)


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No records to save in {path}")
    def write(f):
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    atomic(path, write)


def verify_inputs():
    files = {cfg.INPUT / (ds+".csv"): checksum for ds, checksum in cfg.DATA_HASH.items()}
    files[FUTURE] = FUTURE_HASH
    for p, checksum in files.items():
        if sha(p) != checksum:
            raise RuntimeError(f"Data integrity check failed: {p}. Extract original bundle in binary mode.")
    with np.load(FUTURE, allow_pickle=False) as ar:
        x, starts = ar["values"], ar["starts"]
        if x.shape != (23, 2016) or starts.shape != (23,) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Unexpected later period data")
        if starts[0] != 984 or (2016-starts[1:]).sum() != 41472:
            raise ValueError("Later target count mismatch")
        np.testing.assert_allclose(x[0, :984], np.loadtxt(cfg.INPUT / "abilene.csv", delimiter=",").ravel()[2016:],
                                   rtol=1e-6)
    return {p.name: sig for p, sig in files.items()}


class Tee:
    def __init__(self, console, file):
        self.console, self.file = console, file

    def write(self, s):
        self.file.write(s)
        self.console.write(s)
        self.flush()
        return len(s)

    def flush(self):
        self.file.flush()
        self.console.flush()

    def __getattr__(self, k):
        return getattr(self.console, k)


@contextlib.contextmanager
def logging(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as file:
        with contextlib.redirect_stdout(Tee(sys.stdout, file)), contextlib.redirect_stderr(Tee(sys.stderr, file)):
            try:
                yield
            except BaseException:
                traceback.print_exc(file=file)
                raise


def measures(y, p):
    """One already aligned target per element, within one network/horizon/seed."""
    y, p = np.asarray(y, dtype="d"), np.asarray(p, dtype="d")
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not np.isfinite([y, p]).all():
        raise ValueError("Invalid metric inputs")
    u, v = y-y.mean(), p-p.mean()
    return dict(NMAE=float(np.abs(y-p).sum()/(np.abs(y).sum()+1e-8)),
                NRMSE=float(np.linalg.norm(y-p)/(np.linalg.norm(y)+1e-8)),
                COS=float(u.dot(v)/(np.linalg.norm(u)*np.linalg.norm(v)+1e-8)))


def load_checkpoint(p, device):
    return torch.load(p, map_location=device, weights_only=True)


def describe_job(model, ds, h, seed):
    return f"{model}/{ds}/H{h}/seed{seed}"
