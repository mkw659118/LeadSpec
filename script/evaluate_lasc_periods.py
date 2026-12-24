"""Replay both fixed LASC gate rules on the same Abilene OD in later weeks."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from exp.exp_selective_lasc import _history, alignment
from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast
from script.compare_selective_lasc import LENGTHS, metrics, write


@torch.no_grad()
def external(out, matrix):
    runs = json.loads((out / "manifest.json").read_text(encoding="utf8"))["runs"]
    folders = [out / "runs" / r["dir"] for r in runs if r["name"] == "Abilene"]
    assert len(folders) == 5
    other = out / "aligned" / "manifest.json"
    aligned = {}
    if other.exists():
        for entry in json.loads(other.read_text(encoding="utf8"))["runs"]:
            if entry["name"] == "Abilene":
                aligned[entry["seed"]] = out / "aligned" / "runs" / entry["dir"]
    with np.load(matrix) as pack:
        series = pack["real_od"][:, :, 1, 0].astype(float)
        dates = pack["start_date"].astype("datetime64[D]")
        assert int(pack["interval_seconds"]) == 300
    cfg = json.loads((folders[0] / "config.json").read_text(encoding="utf8"))
    continuous = cfg["run"]["variant"] == "continuous_lasc"
    original = np.loadtxt(cfg["source"]["path"], delimiter=",", usecols=12)
    np.testing.assert_allclose(series.ravel()[:3000], original, rtol=2.e-6)
    week_rows, summary = [], []
    for begin, stop in [(5, 20), (21, 24)]:
        assert np.all(np.diff(dates[begin:stop]) == np.timedelta64(7, "D"))
        tag = "X%02d-X%02d" % (begin+1, stop)
        v = series[begin:stop].reshape(-1, 1)
        curves = defaultdict(list)
        for path in folders:
            with np.load(path / "training_statistics.npz") as stats:
                scale = stats["scale"]
                assert stats["columns"].tolist() == [12]
            data = SimpleNamespace(history=96, horizon=20, values=v, observed=np.isfinite(v) & (v > 0),
                                   statistics=SimpleNamespace(scale=scale))
            x, s, y, mask = _history(data, 96, len(v), 5)
            net = AdaptiveTrafficForecast(20, 256, selective=not continuous, continuous=continuous).eval()
            net.load_state_dict(torch.load(path / "best.pt", map_location="cpu", weights_only=True))
            if aligned:
                seed = json.loads((path / "config.json").read_text(encoding="utf8"))["run"]["seed"]
                alt = AdaptiveTrafficForecast(20, 256, selective=True, gate_rule="aligned").eval()
                alt.load_state_dict(torch.load(aligned[seed] / "best.pt", map_location="cpu", weights_only=True))
                torch.testing.assert_close(alt.spectral.readout, net.spectral.readout)
            pred = defaultdict(list)
            for i in range(0, len(x), 512):
                flow, seen = x[i:i+512], s[i:i+512]
                batch = torch.zeros(len(flow), 96, 1, 6)
                batch[:, :, 0, 0] = torch.from_numpy(flow)
                batch[:, :, 0, 4] = torch.from_numpy(seen)
                r = net(batch)
                if continuous:
                    pred["time"].append(r["baseline"][..., 0].numpy())
                    pred["continuous"].append(r["prediction"][..., 0].numpy())
                    continue
                if aligned:
                    pred["aligned"].append(alt(batch)["prediction"][..., 0].numpy())
                b, d = r["baseline"], r["proposed"]
                for name, z in (("time", b), ("always", b + d), ("selective", r["prediction"]),
                                ("time_gate", b + r["time_gate"] * d)):
                    pred[name].append(z.relu()[..., 0].numpy())
            for h in LENGTHS:
                _, _, _, used, mean = alignment(mask, h, 5)
                target = mean(y)
                for name, parts in pred.items():
                    curves[h, name].append(mean(np.concatenate(parts)))
        for name in pred:
            stats, gains, denoms = [], [], []
            for h in LENGTHS:
                _, _, _, used, mean = alignment(mask, h, 5)
                target = mean(y)
                week = (96 + np.flatnonzero(used)) // 2016
                p, ref = np.stack(curves[h, name]), np.stack(curves[h, "time"])
                stats.extend(metrics(target, row) for row in p)
                gains.append(np.bincount(week, weights=(np.abs(ref-target)-np.abs(p-target)).mean(0)))
                denoms.append(np.bincount(week, weights=np.abs(target)))
            gains, denoms = np.array(gains), np.array(denoms)
            weekly = (gains / denoms).mean(0)
            for i, value in enumerate(weekly):
                week_rows.append(dict(period=tag, week=i+begin+1, model=name, time_minus_model=value))
            draws = np.random.default_rng(2026).multinomial(stop-begin, [1./(stop-begin)]*(stop-begin), 10000)
            lo, hi = np.quantile(((draws @ gains.T)/(draws @ denoms.T)).mean(1), [.025, .975])
            mae, rmse, cos = np.mean(stats, 0)
            summary.append(dict(period=tag, model=name, NMAE=mae, NRMSE=rmse, COS=cos,
                                gain=(gains.sum(1)/denoms.sum(1)).mean(), lower=lo, upper=hi,
                                win_weeks=int((weekly > 0).sum()), weeks=len(weekly), points=len(target)))
            print(summary[-1], flush=True)
    write(out / "external_periods.csv", summary)
    write(out / "external_weeks.csv", week_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    external(args.output_dir, args.matrix)
