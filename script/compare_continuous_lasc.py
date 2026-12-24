"""Compare the same time decoder with and without Continuous LASC on two individual OD flows."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from configs.DualBranchConfig import WindowConfig
from data_provider.DS_multivariate_level import build_datasets
from data_provider.series_source import DatasetSpec, load_series
from exp.exp_selective_lasc import _history, _base, alignment
from exp.exp_continuous_lasc import fit_readout
from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast
from script.compare_selective_lasc import LENGTHS, bootstrap, metrics, train_all, write

KEYS = ("NMAE", "NRMSE", "COS", "window_NMAE", "window_NRMSE", "last_NMAE", "last_NRMSE")


@torch.no_grad()
def replay(folder, split):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
    src = cfg["source"]
    src["path"] = Path(src["path"])
    assert cfg["run"]["variant"] == "continuous_lasc" and cfg["audit"]["selected_variables"] == 1
    assert hashlib.sha256(src["path"].read_bytes()).hexdigest() == cfg["file_sha256"]
    data = build_datasets(load_series(DatasetSpec(**src)), WindowConfig(**cfg["window"]), mean_scale=True)
    net = AdaptiveTrafficForecast(20, 256, continuous=True).eval()
    net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    first, end = data.bounds[split]
    x, seen, y, mask = _history(data.windows[split], first, end, min(LENGTHS))
    inputs = torch.zeros(len(x), 96, 1, 6)
    inputs[:, :, 0, 0] = torch.from_numpy(x)
    inputs[:, :, 0, 4] = torch.from_numpy(seen)
    raw = net(inputs)
    repeat = net(inputs, leads=[20, 5, 1, 5])
    for key in ("prediction", "correction", "spectral_weight"):
        torch.testing.assert_close(repeat[key], raw[key][:, [19, 4, 0, 4]], atol=1.e-6, rtol=2.e-6)
    b, u, v, pred = [raw[k][..., 0] for k in ("baseline", "point_adjustment", "aligned_adjustment", "prediction")]
    if split == "test":
        with np.load(folder / "predictions.npz") as old:
            np.testing.assert_allclose(pred[:581].numpy(), old["prediction"][..., 0] /
                                       data.statistics.scale[0], atol=1.e-6, rtol=3.e-6)
    # Negative control: collapse the two frequency responses to the endpoint minus its
    # historical mean and use the train-only average weight for each lead.
    tr = data.windows["train"]
    xx, ss, yy, mm = _history(tr, tr.history, data.bounds["train"][1], min(LENGTHS))
    xx, ss = torch.from_numpy(xx), torch.from_numpy(ss)
    base = _base(net, xx, ss, "cpu").double()
    q = torch.arange(1, 21).double()
    features, w = net.spectral.response(xx, base, q)
    control = features.unflatten(-1, (3, 2)).sum(-1)
    coef = fit_readout(control.numpy(), yy - base.numpy(), mm, LENGTHS)
    mean_weight = w.mean(0)
    features, _ = net.spectral.response(inputs[:, :, 0, 0], b, q)
    control = features.unflatten(-1, (3, 2)).sum(-1)
    limit = .15 * (b.double() + .1)
    adj = limit[..., None] * ((control @ coef) / limit[..., None]).tanh()
    collapsed = b + adj[..., 0] + mean_weight * (adj[..., 1] - adj[..., 0])
    estimates = dict(time=b, continuous=pred, point_only=b+u, target_only=b+v,
                     uniform=b+.5*(u+v), mean_by_lead=b+u+mean_weight*(v-u), collapsed=collapsed)
    scale = data.statistics.scale[0] / (3.e9 if src["dataset_id"] == "abilene" else 1.)
    return y*scale, mask, {k: z.double().relu().numpy()*scale for k, z in estimates.items()}


def score(reference, out, split):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    assert len(manifest["runs"]) == 10
    with (reference / "scores" / "per_seed.csv").open(encoding="utf-8-sig") as stream:
        prior = {(r["dataset"], int(r["seed"]), int(r["horizon"])): r
                 for r in csv.DictReader(stream) if r["model"] == "time"}
    rows, checks = [], []
    errors, truth = defaultdict(list), {}
    for run in manifest["runs"]:
        name, seed = run["name"], run["seed"]
        y, valid, choices = replay(out / "runs" / run["dir"], split)
        for h in LENGTHS:
            m, _, _, used, mean = alignment(valid, h, min(LENGTHS))
            target = mean(y)
            a = y[:len(m), :h]
            if split == "test":
                assert len(target) == 600
            for key, value in choices.items():
                p = mean(value)
                b = value[:len(m), :h]
                acc = (*metrics(target, p), *metrics(a[m], b[m])[:2],
                       *metrics(a[m[:, -1], -1], b[m[:, -1], -1])[:2])
                rows.append(dict(dataset=name, seed=seed, horizon=h, model=key, **dict(zip(KEYS, acc))))
                if split == "test":
                    if key == "time":
                        ref = prior[name, seed, h]
                        checks.extend(abs(acc[i]-float(ref["agg_"+col])) for i, col in enumerate(KEYS[:3]))
                    errors[name, key].append(np.abs(target-p))
                    truth[name] = target
    if checks:
        assert max(checks) < 3.e-6
        print("Largest absolute deviation from prior TQD metrics:", max(checks))
        bootstrap(out, errors, truth, "continuous", ("time", "uniform", "mean_by_lead", "collapsed"),
                  filename="block_bootstrap.csv")
    write(out / (split+"_per_seed.csv"), rows)
    for tag, keys in (("per_horizon", ("dataset","horizon","model")), ("per_flow", ("dataset","model")),
                      ("macro", ("model",))):
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[k] for k in keys)].append(row)
        summary = [dict(zip(keys, group), n=len(items), **{k: np.mean([r[k] for r in items]) for k in KEYS})
                   for group, items in groups.items()]
        write(out / (split+"_"+tag+".csv"), summary)
        if tag == "macro":
            for row in summary:
                print(split, row["model"], *[round(row[k], 6) for k in KEYS], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.score_only:
        train_all(args.reference_dir, args.output_dir, variant="continuous_lasc")
    for partition in ("val", "test"):
        score(args.reference_dir, args.output_dir, partition)
