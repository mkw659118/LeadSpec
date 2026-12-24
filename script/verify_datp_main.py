"""Independently check all test predictions using the DATP-Net evaluator, without training it."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "lasc_datp_main"
EXPECTED = {"exp/exp_base.py": "e0ba7c55e951661c6510e233cb12c766e7ec32cbd13f90f298c2b5cac4c40769",
            "exp/exp_metrics.py": "934c3aa9d20cbbc3d725eacef744066b462b4fb5f61b1681a194937a605acd41"}


def rows(stem):
    with (OUT/(stem+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(src):
    if any(digest(src/p) != sha for p, sha in EXPECTED.items()):
        raise ValueError("DATP metric source changed")
    sys.path.insert(0, str(src))
    from exp.exp_base import BasicModel
    from exp.exp_metrics import ErrorMetrics
    from exp import exp_base, exp_metrics
    if any(Path(m.__file__).resolve() != (src/file).resolve()
           for m, file in zip((exp_base, exp_metrics), EXPECTED)):
        raise ValueError("Wrong evaluator module")
    take = lambda r: (r["dataset"], int(r["horizon"]), int(r["seed"]))
    reported = {(*take(r), r["model"]): r for r in rows("per_seed")}
    points = rows("predictions")
    if len(reported) != 80 or len(points) != 24000:
        raise ValueError("Unexpected number of repeats")
    errors = []
    for i, run in enumerate(rows("manifest")):
        ds, h, seed = take(run)
        p = OUT/"windows"/(Path(run["weight_file"]).stem+".npz")
        if digest(p) != run["predictions_sha256"]:
            raise ValueError("Window predictions changed")
        part = points[600*i:600*(i+1)]
        assert all(take(r) == (ds,h,seed) for r in part)
        cfg = SimpleNamespace(seq_len=96, pred_len=h)
        obj = SimpleNamespace(config=cfg)
        with np.load(p) as raw:
            for key, model in [("tqd","TQD"), ("single_gate","TQD + LASC + Single-Gate")]:
                y, pred, ix = BasicModel.aggregate_series_by_time(
                    obj, raw["truth"], raw[key], np.arange(2400-96, 3001-h-96))
                np.testing.assert_array_equal(ix, [int(r["time"]) for r in part])
                np.testing.assert_array_equal(y[:,0], [float(r["truth"]) for r in part])
                np.testing.assert_array_equal(pred[:,0], [float(r["TQD" if key=="tqd" else key]) for r in part])
                metrics = ErrorMetrics(y, pred, cfg, "test")
                assert metrics["Valid_count"] == 600
                for name in ("NMAE", "NRMSE", "COS"):
                    expected = float(reported[ds,h,seed,model][name])
                    errors.append(abs(metrics[name]-expected))
    if len(errors) != 240 or max(errors) > 1.e-12:
        raise ValueError("DATP-Net verification failed")
    result = dict(status="passed", official_source=EXPECTED, repeats=40, scored_time_series=80,
                  targets_per_series=600, checked_metrics=len(errors), max_abs_error=max(errors),
                  sha256={p.name:digest(p) for p in OUT.glob("*.csv")})
    (OUT/"verified.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print("Verified with DATP-Net:", len(errors), "metrics. Max absolute difference", max(errors))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
