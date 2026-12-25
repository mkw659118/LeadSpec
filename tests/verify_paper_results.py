"""Independently audit the window arrays, coverage, published metrics, and shared rows."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def reference(y, p, h):
    """Slow direct implementation, deliberately independent of the vectorized evaluator."""
    yy = np.zeros(600)
    pp = yy.copy()
    n = np.zeros_like(yy, dtype=int)
    for i in range(600-h+1):
        yy[i:i+h] += y[i]
        pp[i:i+h] += p[i]
        n[i:i+h] += 1
    a, b = (v.astype("f").astype("d") for v in (yy/n, pp/n))
    u, v = a-a.mean(), b-b.mean()
    m = [abs(a-b).sum()/(abs(a).sum()+1e-8),
         np.sqrt(((a-b)**2).sum())/(np.sqrt((a*a).sum())+1e-8),
         np.dot(u, v)/(np.sqrt((u*u).sum()*(v*v).sum())+1e-8)]
    return a, b, n, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--datp-root", type=Path, help="Optional original DATP-Net source checkout")
    args = ap.parse_args()
    if args.datp_root:
        sys.path.insert(0, str(args.datp_root.resolve(strict=True)))
        from exp.exp_base import BasicModel
        from exp.exp_metrics import ErrorMetrics
    root = args.run
    protocol = json.loads((root/"protocol.json").read_text(encoding="utf-8"))
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    metrics = ("NMAE", "NRMSE", "COS")
    checked, largest = 0, 0.
    for path in sorted((root/"jobs").glob("*/*/H*/seed*/aligned.npz")):
        folder = path.parent
        records = read(folder/"scores"/"main.csv")
        pair = folder/"scores"/"transfer.csv"
        if pair.exists():
            transfer = read(pair)
            if any(r not in transfer for r in records):
                raise ValueError(f"Different baseline: {path}")
            records = transfer
        with np.load(path, allow_pickle=False) as ar:
            for j, r in enumerate(records):
                h = int(r["horizon"])
                field = ("base", "calibrated")[j]
                y, p = ar["truth_windows"], ar[field+"_windows"]
                np.testing.assert_equal(y.shape, (601-h, h))
                np.testing.assert_equal(p.shape, y.shape)
                a, b, n, score = reference(y, p, h)
                np.testing.assert_array_equal(ar["target"], np.arange(2400, 3000))
                np.testing.assert_array_equal(ar["count"], n)
                np.testing.assert_array_equal(a, ar["truth"])
                np.testing.assert_array_equal(b, ar[field])
                reported = np.array([float(r[m]) for m in metrics])
                np.testing.assert_allclose(reported, score, rtol=0, atol=1e-12)
                if args.datp_root:
                    config = SimpleNamespace(seq_len=96, pred_len=h, mask_zero_as_missing=False)
                    dates = np.arange(2400-96, 3000-96-h+1)
                    ya, yp, ix = BasicModel.aggregate_series_by_time(SimpleNamespace(config=config), y, p, dates)
                    np.testing.assert_array_equal(ix, ar["target"])
                    np.testing.assert_array_equal(ya.ravel(), a)
                    np.testing.assert_array_equal(yp.ravel(), b)
                    result = ErrorMetrics(ya, yp, config, "test")
                    np.testing.assert_equal(result["Valid_count"], 600)
                    score = [result[m] for m in metrics]
                    np.testing.assert_allclose(reported, score, rtol=0, atol=1e-12)
                largest = max(largest, float(np.max(np.abs(reported-score))))
                checked += 1
    expected = ((len(protocol["settings"]["models"])+len(protocol["calibrated"])) *
                len(protocol["networks"])*len(protocol["horizons"])*len(protocol["seeds"]))
    if checked != expected:
        raise RuntimeError(f"Only {checked}/{expected} conditions verified")
    print(f"PASS | {checked} forecasts | 600 targets each | largest metric discrepancy={largest:.3g} | "
          f"external DATP-Net reference={bool(args.datp_root)}")


if __name__ == "__main__":
    main()
