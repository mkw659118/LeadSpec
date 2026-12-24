"""Reproduce the original single-OD, five-seed protocol using run_train.py and frozen TQD weights."""

import argparse
from collections import defaultdict
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from configs.DualBranchConfig import WindowConfig
from data_provider.DS_multivariate_level import build_datasets
from data_provider.series_source import DatasetSpec, load_series
from exp.exp_selective_lasc import _history, alignment, cross_fitted, paired_gains
from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast
from run_train import main as train

LENGTHS = (5, 10, 15, 20)
MODELS = ("time", "always", "flat", "time_gate", "selective", "matched_flat",
          "gain_flat", "no_flat_state", "no_alignment", "aligned_flat", "aligned_direct")
KEYS = ("NMAE", "NRMSE", "COS", "window_NMAE", "window_NRMSE", "last_NMAE", "gate_rate")


def train_all(reference, out, rule="dual", variant="selective_lasc"):
    if (out / "manifest.json").exists():
        raise FileExistsError("Use --score-only on an existing run, or supply a fresh output directory")
    out.mkdir(exist_ok=True, parents=True)
    manifest = dict(history=96, horizon=20, metrics=LENGTHS, seed_range=[2026, 2030], runs=[])
    for name in ("Abilene", "Geant"):
        for seed in range(2026, 2031):
            ck = reference / "runs" / "time" / name / str(seed) / "best.pt"
            args = ["--mode", "train", "--dataset", name.lower(), "--variant", variant,
                    "--history", "96", "--horizon", "20", "--batch-size", "32", "--epochs", "200",
                    "--patience", "40", "--hidden-size", "256", "--seed", str(seed), "--device", "cpu",
                    "--progress", "off", "--zero-is-missing", "--output-dir", str(out / "runs"),
                    "--time-checkpoint", str(ck)]
            if variant == "selective_lasc":
                args.extend(["--gate-rule", rule])
            with contextlib.redirect_stdout(io.StringIO()):
                result = train(args)
            folder = Path(result["directory"])
            manifest["runs"].append(dict(name=name, seed=seed, dir=folder.name,
                                         backbone_sha=hashlib.sha256(ck.read_bytes()).hexdigest(),
                                         best_epoch=result["best_epoch"]))
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
            print(name, seed, "fitted", flush=True)


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(y, p):
    y, p = y.ravel().astype(float), p.ravel().astype(float)
    u, v = y - y.mean(), p - p.mean()
    return (np.abs(y - p).sum() / (np.abs(y).sum() + 1.e-8),
            np.linalg.norm(y - p) / (np.linalg.norm(y) + 1.e-8),
            u.dot(v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1.e-8))


def summary(rows, group):
    table = defaultdict(list)
    for row in rows:
        table[tuple(row[k] for k in group)].append(row)
    result = []
    for keys, items in table.items():
        result.append({**dict(zip(group, keys)), "n": len(items),
                       **{k: np.mean([i[k] for i in items]) for k in KEYS}})
    return result


@torch.no_grad()
def replay(folder, split, aligned_dir=None):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
    source = cfg["source"]
    source["path"] = Path(source["path"])
    if hashlib.sha256(source["path"].read_bytes()).hexdigest() != cfg["file_sha256"]:
        raise ValueError("Data file changed")
    data = build_datasets(load_series(DatasetSpec(**source)), WindowConfig(**cfg["window"]), mean_scale=True)
    first, end = data.bounds[split]
    x, seen, y, mask = _history(data.windows[split], first, end, min(LENGTHS))
    net = AdaptiveTrafficForecast(20, 256, selective=True).eval()
    net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    inputs = torch.zeros(len(x), 96, 1, 6)
    inputs[:, :, 0, 0] = torch.from_numpy(x)
    inputs[:, :, 0, 4] = torch.from_numpy(seen)
    result = net(inputs)
    raw = {k: a[..., 0].numpy() for k, a in result.items()}
    b, d, p = raw["baseline"], raw["proposed"], raw["flat"]
    g, single = raw["gate"], raw["time_gate"]
    assert not g[:, 0].any()
    np.testing.assert_array_equal(raw["prediction"][~g], b[~g])
    repeat = net(inputs, leads=[20, 5, 1, 5])
    for key in ("gate", "prediction"):
        torch.testing.assert_close(repeat[key], result[key][:, [19, 4, 0, 4]], rtol=2e-6, atol=1e-6)
    if split == "test":
        with np.load(folder / "predictions.npz") as archive:
            np.testing.assert_array_equal(data.columns, archive["columns"])
            np.testing.assert_allclose(raw["prediction"][:581], archive["prediction"][..., 0] /
                                       data.statistics.scale[0], rtol=3.e-6, atol=1.e-6)
    # Diagnostics re-estimate only the state decisions on the original training portion.
    _, _, original = cross_fitted(net, data, torch.device("cpu"))
    err, tr_d, tr_p, st, active, lengths = original
    np.testing.assert_allclose(paired_gains(*original)[0], net.spectral.gain.numpy(), atol=1e-9)
    collapsed, _ = paired_gains(err, tr_d, tr_p, st & ~2, active, lengths)
    unaligned = np.bincount(st[active], weights=(np.abs(err)-np.abs(err-tr_d))[active], minlength=16)
    support = (np.abs(d) > 1.e-10) & (seen[:, -1:] > 0) & (seen.sum(1, keepdims=True) >= 2)
    cheap = support & (collapsed[0, raw["state"] & ~2] > 0)
    direct = support & (unaligned[raw["state"]] > 0)
    single_error_gain = np.bincount(st[active] & ~2, weights=(np.abs(err)-np.abs(err-tr_d))[active],
                                    minlength=16)
    direct8 = support & (single_error_gain[raw["state"] & ~2] > 0)
    if aligned_dir is not None:
        alternate = AdaptiveTrafficForecast(20, 256, selective=True, gate_rule="aligned").eval()
        alternate.load_state_dict(torch.load(aligned_dir / "best.pt", map_location="cpu", weights_only=True))
        check = alternate(inputs)
        np.testing.assert_array_equal(cheap, check["gate"][..., 0].numpy())
        np.testing.assert_array_equal((b+cheap*d).clip(min=0), check["prediction"][..., 0].numpy())
    choices = dict(time=(b, np.zeros_like(g)), always=(b+d, d != 0), flat=(b+p, p != 0),
                   time_gate=(b+single*d, single), selective=(raw["prediction"], g),
                   matched_flat=(b+g*p, g), gain_flat=(b+single*p, single),
                   no_flat_state=(b+cheap*d, cheap), no_alignment=(b+direct*d, direct),
                   aligned_flat=(b+cheap*p, cheap), aligned_direct=(b+direct8*d, direct8))
    # The historical protocol adds an absolute epsilon in original single-flow units.
    scale = data.statistics.scale[0] / (3.e9 if source["dataset_id"] == "abilene" else 1.)
    return y * scale, mask, {k: (a.astype(float) * scale, g) for k, (a, g) in choices.items()}


def score_all(reference, out, split):
    runs = json.loads((out / "manifest.json").read_text(encoding="utf8"))["runs"]
    assert len(runs) == 10 and len({(r["name"], r["seed"]) for r in runs}) == 10
    with (reference / "scores" / "per_seed.csv").open(encoding="utf-8-sig") as stream:
        ref = {(r["dataset"], int(r["seed"]), int(r["horizon"])): r
               for r in csv.DictReader(stream) if r["model"] == "time"}
    rows, checks = [], []
    errors, truth = defaultdict(list), {}
    aligned = {}
    second = out / "aligned" / "manifest.json"
    if second.exists():
        for item in json.loads(second.read_text(encoding="utf8"))["runs"]:
            aligned[item["name"], item["seed"]] = second.parent / "runs" / item["dir"]
        assert len(aligned) == 10
    for run in runs:
        name, seed = run["name"], run["seed"]
        folder = out / "runs" / run["dir"]
        y, mask, choices = replay(folder, split, aligned.get((name, seed)))
        for h in LENGTHS:
            valid, _, _, used, mean = alignment(mask, h, min(LENGTHS))
            tar = mean(y)
            if split == "test":
                assert used.sum() == 600
            for label in MODELS:
                value, gate = choices[label]
                value = np.maximum(value, 0.)
                pred = mean(value)
                z = value[:len(valid), :h]
                a = y[:len(valid), :h]
                scores = metrics(tar, pred)
                cell = metrics(a[valid], z[valid])
                last = metrics(a[valid[:, -1], -1], z[valid[:, -1], -1])
                rate = gate[:len(valid), :h][valid].mean()
                row = dict(dataset=name, seed=seed, horizon=h, model=label, points=len(tar),
                           **dict(zip(KEYS, [*scores, *cell[:2], last[0], rate])))
                rows.append(row)
                if label == "time" and split == "test":
                    prior = ref[name, seed, h]
                    checks.append(max(abs(row[k] - float(prior["agg_" + k])) for k in KEYS[:3]))
                if split == "test":
                    errors[name, label].append(np.abs(tar - pred))
                    truth[name] = tar
        print(split, name, seed, "checked", flush=True)
    if checks:
        assert max(checks) < 3e-6, max(checks)
        print("Largest absolute reference metric difference", max(checks))
        bootstrap(out, errors, truth, "selective", ("time", "always", "time_gate", "matched_flat"))
        bootstrap(out, errors, truth, "no_flat_state",
                  ("time", "always", "time_gate", "aligned_flat", "aligned_direct"))
    for tag, group in (("per_seed", None), ("per_horizon", ("dataset", "horizon", "model")),
                       ("per_flow", ("dataset", "model")), ("macro", ("model",))):
        items = rows if not group else summary(rows, group)
        write(out / (split + "_" + tag + ".csv"), items)
        if tag == "macro":
            for r in items:
                print(r["model"], *[round(r[k], 6) for k in KEYS])


def bootstrap(out, errors, truth, model, references, filename=None):
    # Resample the same timestamp indices for all horizons, seeds and methods in a flow.
    rng = np.random.default_rng(2026)
    rows = []
    for block in (24, 48, 96):
        pooled = defaultdict(list)
        for name, y in truth.items():
            n = len(y)
            starts = rng.integers(n, size=(4000, (n + block - 1) // block))
            ix = (starts[:, :, None] + np.arange(block)).reshape(4000, -1)[:, :n] % n
            denom = y[ix].sum(1) + 1.e-8
            for key in references:
                diff = np.mean(np.array(errors[name, key]) - errors[name, model], 0)
                gains = diff[ix].sum(1) / denom
                pair = (diff.sum() / (y.sum() + 1.e-8), gains)
                pooled[key].append(pair)
                lo, hi = np.quantile(gains, [.025, .975])
                rows.append(dict(block=block, flow=name, reference=key, gain=pair[0], lower=lo, upper=hi))
        for key, items in pooled.items():
            lo, hi = np.quantile(np.mean([r[1] for r in items], axis=0), [.025, .975])
            rows.append(dict(block=block, flow="macro", reference=key,
                             gain=np.mean([r[0] for r in items]), lower=lo, upper=hi))
    default = "block_bootstrap.csv" if model == "selective" else "aligned_bootstrap.csv"
    write(out / (filename or default), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    opt = parser.parse_args()
    torch.set_num_threads(1)
    if not opt.score_only:
        train_all(opt.reference_dir, opt.output_dir)
        train_all(opt.reference_dir, opt.output_dir / "aligned", "aligned")
    for partition in ("val", "test"):
        score_all(opt.reference_dir, opt.output_dir, partition)
