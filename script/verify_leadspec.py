"""Re-score LeadSpec windows with the external evaluator in an isolated process."""
import csv
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from verify_datp_main import EXPECTED, digest

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("DATP_ROOT", "D:/DATP-Net"))
REF = ROOT / "results/pgsc6_full"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tag(row):
    return row["dataset"], int(row["horizon"]), int(row["seed"])


def verify(out):
    # Import only the original evaluation modules from the external package.
    for rel, val in EXPECTED.items():
        if digest(SRC / rel) != val:
            raise ValueError("Unexpected metric source: " + rel)
    sys.path.insert(0, str(SRC))
    from exp import exp_base, exp_metrics
    for mod, rel in zip((exp_base, exp_metrics), EXPECTED):
        if Path(mod.__file__).resolve() != (SRC / rel).resolve():
            raise ValueError("Wrong evaluator: " + mod.__file__)

    evidence = json.loads((out / "evaluation.json").read_text(encoding="utf8"))
    if evidence.get("model") != "LeadSpec" or digest(out / "fit.json") != evidence["fit"]:
        raise ValueError("Not a matching LeadSpec evaluation")
    for name, value in evidence["files"].items():
        if digest(out / name) != value:
            raise ValueError("Evaluation data changed: " + name)
    scores = rows(out / "per_seed.csv")
    items = rows(out / "manifest.csv")
    expected = {(ds, h, seed) for ds in ("abilene", "geant") for h in (5, 20) for seed in range(2026, 2036)}
    if set(map(tag, items)) != expected or len(items) != len(expected) or len(scores) != 44 * len(items):
        raise ValueError("Incomplete paper task grid")
    errors = []
    for r in items:
        ds, h, seed = tag(r)
        job = [s for s in scores if tag(s) == tag(r)]
        if len({(s["variant"], s["condition"]) for s in job}) != 44 or len(job) != 44:
            raise ValueError("Unexpected controls for " + r["file"])
        path = out / "windows" / r["file"]
        src = REF / "runs" / f"{ds}_H{h}" / f"seed{seed}.npz"
        if digest(path) != r["sha256"] or digest(src) != r["pgsc6_sha256"]:
            raise ValueError("Window digest mismatch: " + r["file"])
        with np.load(path, allow_pickle=False) as ar, np.load(src, allow_pickle=False) as ref:
            y, idx = ar["truth"], ar["indices"]
            np.testing.assert_array_equal(y, ref["truth"])
            np.testing.assert_array_equal(idx, ref["indices"])

            def forecast(s):
                prefix = "" if s["condition"] == "clean" else "block_"
                v = s["variant"]
                return ref[prefix + v[2:]] if v.startswith("6_") else ar[prefix + v]

            predictions = np.stack([forecast(s) for s in job], -1)
            if not np.isfinite(predictions).all() or predictions.min() < 0:
                raise ValueError("Invalid forecasts")
            cfg = SimpleNamespace(seq_len=96, pred_len=h)
            ya, pa, times = exp_base.BasicModel.aggregate_series_by_time(
                SimpleNamespace(config=cfg), np.broadcast_to(y[:, :, None], predictions.shape),
                predictions, idx - cfg.seq_len)
            np.testing.assert_array_equal(times, np.arange(2400, 3000))
            for i, s in enumerate(job):
                actual = exp_metrics.ErrorMetrics(ya[:, i:i + 1], pa[:, i:i + 1], cfg, "test")
                errors.extend(abs(float(s[m]) - actual[m]) for m in ("NMAE", "NRMSE", "COS"))
    if not np.isfinite(errors).all() or max(errors) >= 1.e-12:
        raise ValueError("LeadSpec independent verification failed")
    check = dict(model="LeadSpec", status="pass", replicates=len(items), rows=len(scores), metrics=len(errors),
                 max_error=max(errors), scores=digest(out / "per_seed.csv"), fit=evidence["fit"], network=EXPECTED)
    (out / "verified.json").write_text(json.dumps(check, indent=2), encoding="utf8")
    print("LeadSpec verified", len(errors), "metrics, max error", max(errors))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
