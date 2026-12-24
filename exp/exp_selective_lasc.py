"""Fit the single-flow selective calibration head using only training observations."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def _history(data, first, end, min_h):
    # All indexing is relative to the first target in this split.
    left = first - data.history
    v = data.values[left:end, 0] / data.statistics.scale[0]
    s = data.observed[left:end, 0]
    origins = np.arange(data.history, len(v) - min_h + 1)
    idx = origins[:, None] - np.arange(data.history, 0, -1)
    seen = s[idx]
    src = np.maximum.accumulate(np.where(seen, np.arange(data.history), -1), axis=1)
    x = np.where(src >= 0, np.take_along_axis(v[idx], src.clip(min=0), axis=1), 0.)
    t = origins[:, None] + np.arange(data.horizon)
    ok = t < len(v)
    t = t.clip(max=len(v)-1)
    mask = seen[:, -1:] & np.logical_and.accumulate(ok & s[t], axis=1)
    return x.astype("f"), seen.astype("f"), np.where(mask, v[t], 0.), mask


def horizons(max_lead):
    return sorted({max(1, round(max_lead * i / 4)) for i in (1, 2, 3, 4)})


def alignment(mask, length, min_h):
    """Map windows to the same target time, discarding partial forecasts at the split end."""
    valid = mask[:len(mask) + min_h - length, :length]
    t = (np.arange(len(valid))[:, None] + np.arange(length))[valid]
    count = np.bincount(t)
    used = count > 0

    def mean(value):
        entries = value[:len(valid), :length][valid]
        return np.bincount(t, weights=entries, minlength=len(count))[used] / count[used]

    return valid, t, count, used, mean


def _training_table(residual, features, mask, lengths):
    rows = []
    for h in lengths:
        _, _, _, used, mean = alignment(mask, h, lengths[0])
        rows.append(np.column_stack([np.flatnonzero(used), mean(residual)] +
                                    [mean(z) for z in features.transpose(2, 0, 1)]))
    return np.vstack(rows)


def _robust_fit(rows):
    # IRLS for a smoothed absolute loss with ridge regularization.
    if not len(rows):
        raise ValueError("Too few observed training targets for fitting the spectral readout")
    target, z = rows[:, 1], rows[:, 2:]
    coef = np.zeros(z.shape[1])
    for _ in range(6):
        w = 1. / np.sqrt((target - z @ coef) ** 2 + .075 ** 2)
        coef = np.linalg.solve(z.T @ (w[:, None] * z) + .01 * len(rows) * np.eye(len(coef)),
                               z.T @ (w * target))
    return torch.from_numpy(coef)


def paired_gains(residual, proposed, flat, state, mask, lengths):
    """Compare turning on each state alone against no correction and the matched control."""
    gains = np.zeros((2, 16))
    support = np.zeros(16, dtype=int)
    for h in lengths:
        valid, t, count, used, mean = alignment(mask, h, lengths[0])
        error = mean(residual)[:, None]
        keys = 16 * t + state[:len(valid), :h][valid]

        def by_state(delta):
            values = delta[:len(valid), :h][valid]
            total = np.bincount(keys, weights=values, minlength=16 * len(count))
            return total.reshape(-1, 16)[used] / count[used, None]

        d, p = by_state(proposed), by_state(flat)
        loss = np.abs(error - d)
        gains[0] += (np.abs(error) - loss).sum(0)
        gains[1] += (np.abs(error - p) - loss).sum(0)
        support += (np.abs(d) > 1.e-10).sum(0)
    return gains, support


@torch.no_grad()
def _base(model, x, seen, device):
    q = torch.arange(1, model.horizon + 1, dtype=torch.float32, device=device)
    return torch.cat([model.temporal(a.to(device), s.to(device), q)[0].cpu()
                      for a, s in zip(x.split(512), seen.split(512))])


def load_time(model, checkpoint, args, splits):
    """Accept either the original single-flow pack or a Memo time-only run."""
    path = Path(checkpoint)
    item = torch.load(path, map_location="cpu", weights_only=True)
    if "state" in item:
        ds = "abilene" if args.dataset == "abilene_raw" else args.dataset
        if (item["mode"] != "time" or item["dataset"].lower() != ds or item["seed"] != args.seed
                or args.data_path is not None or not args.zero_is_missing
                or list(splits.columns) != [{"abilene": 12, "geant": 1}.get(ds)]
                or (args.history, args.horizon, args.hidden_size) != (96, 20, 256)
                or list(splits.bounds["train"]) != [0, 2100] or list(splits.bounds["val"]) != [2100, 2400]):
            raise ValueError("The supplied time pack does not match the original single-flow experiment")
        ratio = 3.e9 if ds == "abilene" else 1.
        if not np.isclose(splits.statistics.scale[0] / ratio, item["scale"], rtol=2e-6, atol=0.):
            raise ValueError("Training scale differs from the reference single-flow pack")
        state = item["state"]
        prefix = ""
        epoch = None
        summary = path.with_name("summary.json")
        if summary.exists():
            record = json.loads(summary.read_text(encoding="utf8"))
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["weight_sha"]:
                raise ValueError("Time checkpoint hash differs from its training record")
            epoch = record["best_epoch"]
    else:
        cfg = json.loads(path.with_name("config.json").read_text(encoding="utf8"))
        run = cfg["run"]
        fields = ("dataset", "history", "horizon", "hidden_size", "seed", "train_fraction",
                  "val_fraction", "zero_is_missing", "time_axis", "csv_header", "mat_key")
        if run["variant"] != "adaptive_v4" or run["ablation"] != "time" or any(
                run[k] != getattr(args, k) for k in fields):
            raise ValueError("Supply a matching Memo adaptive_v4 --ablation time run")
        source = Path(args.data_path or cfg["source"]["path"])
        if cfg["file_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError("Checkpoint data do not match")
        with np.load(path.with_name("training_statistics.npz")) as stats:
            np.testing.assert_array_equal(splits.columns, stats["columns"])
            np.testing.assert_allclose(splits.statistics.scale, stats["scale"])
        state = item
        prefix = "temporal." if "temporal.time_head.weight" in state else ""
        epoch = None
    model.temporal.load_state_dict({k: state[prefix + k] for k in model.temporal.state_dict()})
    return epoch


@torch.no_grad()
def cross_fitted(model, splits, device):
    model.eval()
    train = splits.windows["train"]
    start, end = splits.bounds["train"]
    lengths = horizons(train.horizon)
    x, seen, y, mask = _history(train, start + train.history, end, lengths[0])
    x, seen = torch.from_numpy(x), torch.from_numpy(seen)
    b = _base(model, x, seen, device).double()
    q = torch.arange(1, train.horizon + 1, dtype=torch.float64)
    layer = model.spectral
    actual, control = layer.features(x, b, q)
    residual = y - b.numpy()
    table = _training_table(residual, actual.numpy(), mask, lengths)
    d, p = torch.zeros_like(b), torch.zeros_like(b)
    folds = []
    # Cross-fit the readout only. The common temporal backbone is already trained.
    # A target t uses raw observations no earlier than t - (L + H - 1).
    for part in np.array_split(np.arange(len(b)), 5):
        if not len(part):
            continue
        lower = part[0] - train.history
        upper = part[-1] + train.history + 2 * (train.horizon - 1)
        keep = (table[:, 0] < lower) | (table[:, 0] > upper)
        beta = _robust_fit(table[keep])
        d[part] = layer.bounded(actual[part], b[part], beta)
        p[part] = layer.bounded(control[part], b[part], beta)
        folds.append([int(part[0]), int(part[-1]), int(keep.sum())])
    state = layer.states(x, q, d, p)
    return table, folds, (residual, d.numpy(), p.numpy(), state.numpy(), mask, lengths)


@torch.no_grad()
def fit_selective(model, splits, device, output_dir):
    table, folds, replay = cross_fitted(model, splits, device)
    gains, support = paired_gains(*replay)
    layer = model.spectral
    layer.readout.copy_(_robust_fit(table))
    layer.gain.copy_(torch.from_numpy(gains))
    layer.fitted.fill_(True)
    enabled = np.all(gains > 0, axis=0) if layer.rule == "dual" else gains[0] > 0
    record = dict(train_end_exclusive=int(splits.bounds["train"][1]), lengths=replay[-1], folds=folds,
                  support=support.tolist(), gains=gains.tolist(), enabled=enabled.tolist(), rule=layer.rule,
                  readout=layer.readout.tolist())
    (output_dir / "gate.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    torch.save(model.state_dict(), output_dir / "best.pt")
