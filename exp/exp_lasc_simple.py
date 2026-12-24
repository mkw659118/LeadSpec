"""One residual loss, one readout. Reuse the fixed path study via run_train.py."""
import csv
import json
from collections import defaultdict

import numpy as np
import torch

from exp.exp_lasc_measure import adjust, calibrate, feat, mix, score, spectrum, split
from exp.exp_lasc_supplement import OUT, SEEDS, ckpt, newnet, stream, tasks
from exp.exp_selective_lasc import _robust_fit

DEST = OUT.parent / "lasc_simple"
LENGTHS = (5, 20)
VARIANTS = ("spectral6", "spectral2", "time6", "time2", "spectral6_scaled", "time6_scaled")
METRICS = ("window", "wrmse", "NMAE", "NRMSE", "COS")


def design(x, base, spectral=True):
    """Signed endpoint components, optionally modulated by lead and forecast mismatch."""
    n = x.shape[1]
    q = np.arange(1, base.shape[1] + 1, dtype=float)
    center = x.mean(axis=1, keepdims=True)
    if spectral:
        omega = np.pi * np.arange(1, n) / n
        basis = np.sqrt(2. / n) * np.cos(np.outer(np.arange(n) + .5, omega))
        signed = ((x - center) @ basis) * basis[-1]
        slow = signed @ (1. / (1. + np.outer(omega ** 2, q)))
    else:
        # Same readout, replacing the frequency split with two running means.
        slow = np.broadcast_to(x[:, -12:].mean(axis=1, keepdims=True) - center, base.shape)
    fast = (x[:, -1:] - center) - slow
    parts = np.stack((slow, fast), axis=-1)
    lead = 2. * np.log(q) / np.log(max(2, len(q))) - 1.
    gap = (x[:, -1:] - base) / (x[:, -1:] + base + .01)
    return np.concatenate((parts, parts * lead[None, :, None], parts * gap[..., None]), axis=-1)


def features(a):
    for spectral, prefix in ((True, "spectral"), (False, "time")):
        phi = design(a["x"], a["b"], spectral)
        yield prefix + "6", phi
        yield prefix + "2", phi[:, :, :2]


def fit_simple(tr):
    mask = tr["m"]
    residual = (tr["y"] - tr["b"])[mask]
    # The first column is just an unused index for the existing IRLS interface.
    return {tag: _robust_fit(np.column_stack((np.arange(len(residual)), residual, phi[mask]))).numpy()
            for tag, phi in features(tr)}


def predict_simple(a, params, strength=None):
    out = {}
    for tag, phi in features(a):
        raw = phi @ params[tag]
        correction = adjust(a, raw[..., None])[..., 0]
        out[tag] = np.maximum(0., a["b"] + correction)
        assert np.isfinite(out[tag]).all()
        # Optional diagnostic. Reuse exactly the fitted coefficients and change
        # only the amplitude of the bounded adjustment, before the output ReLU.
        if strength is not None and tag.endswith("6"):
            out[tag + "_scaled"] = np.maximum(0., a["b"] + strength * correction)
            assert np.isfinite(out[tag + "_scaled"]).all()
    return out


def write(name, records):
    with (DEST / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def blocks(records, fields):
    out = defaultdict(list)
    for r in records:
        out[tuple(r[k] for k in fields)].append(r)
    return out


def means(records):
    return {k: float(np.mean([r[k] for r in records])) for k in METRICS}


def summarize(rows):
    # The same target may appear at several leads. Standard unaveraged errors are
    # 'window' and 'wrmse' in the original scorer. Keep its historical fields too.
    detail, summary, paired = [], [], []
    for (ds, col, model), group in blocks(rows, ("ds", "col", "model")).items():
        assert len(group) == len(LENGTHS) * len(SEEDS)
        detail.append(dict(ds=ds, col=col, model=model, **means(group)))
    for fields in (("ds", "h"), ("h",), ()):
        for keys, group in blocks(rows, fields).items():
            meta = {"ds": "all", "h": "all", **dict(zip(fields, keys))}
            for (tag,), items in blocks(group, ("model",)).items():
                summary.append(dict(**meta, model=tag, n=len(items), **means(items)))
    # Resample whole paths inside each network, retaining all seeds and horizons.
    # This describes path heterogeneity conditional on the observed test period.
    path_means = {(r["ds"], r["col"], r["model"]): r for r in detail}
    paths = sorted({(r["ds"], r["col"]) for r in detail})
    assert len(paths) == 20 and paths[9][0] != paths[10][0]
    rng = np.random.default_rng(2026)
    idx = np.concatenate([i + rng.integers(0, 10, size=(10000, 10)) for i in (0, 10)], 1)
    pairs = [(k, "base") for k in ("full", *VARIANTS)] + [
        ("spectral6", "time6"), ("spectral6", "full"), ("spectral2", "time2"),
        ("spectral6_scaled", "spectral6"), ("spectral6_scaled", "time6_scaled")]
    for candidate, ref in pairs:
        for metric in METRICS[:-1]:
            def values(tag):
                return np.array([path_means[ds, col, tag][metric] for ds, col in paths])
            base, new = values(ref), values(candidate)
            delta = base - new
            low, high = np.quantile(delta[idx].mean(axis=1), [.025, .975])
            paired.append(dict(candidate=candidate, reference=ref, metric=metric,
                               reference_mean=base.mean(), candidate_mean=new.mean(),
                               improvement=delta.mean(), relative_pct=100.*delta.mean()/base.mean(),
                               paths_better=int((delta > 0.).sum()), paths=len(paths),
                               ci_low=low, ci_high=high))
    write("summary", summary)
    write("per_path", detail)
    write("paired_gain", paired)
    for r in summary:
        if r["ds"] == r["h"] == "all":
            print(r, flush=True)


@torch.no_grad()
def run_simple(data):
    DEST.mkdir(parents=True, exist_ok=True)
    study = [t for t in tasks(data, False) if t[2:5] == (96, 100, "TQD")]
    assert len(study) == len(set(study)) == 100
    rows, fits = [], []
    for i, task in enumerate(study, 1):
        ds, col, length, pct, name, seed = task
        w = stream(ds, col, length, pct)
        state = torch.load(ckpt(task), weights_only=True, map_location="cpu")
        assert tuple(state["task"]) == task
        net = newnet(name).eval()
        net.load_state_dict(state["state"])
        tr = split(w, net, "train")
        params = fit_simple(tr)
        meta = dict(ds=ds, col=col, seed=seed)
        for tag, coef in params.items():
            assert np.isfinite(coef).all()
            fits.append(dict(**meta, model=tag, cells=int(tr["m"].sum()), coefficients=json.dumps(coef.tolist())))
        # Only the original reference fits a second objective.
        spectrum(tr)
        original = calibrate(tr)
        np.testing.assert_allclose(params["spectral6"], original[:, 0], atol=1.e-10, rtol=1.e-10)
        a = split(w, net, "test")
        spectrum(a)
        pred = predict_simple(a, params, strength=a["rho"]**2)
        adj = adjust(a, feat(a) @ original)
        np.testing.assert_allclose(pred["spectral6"], np.maximum(0., a["b"] + adj[..., 0]), atol=1.e-10)
        np.testing.assert_allclose(pred["spectral6_scaled"],
                                   np.maximum(0., a["b"] + a["rho"]**2 * adj[..., 0]), atol=1.e-10)
        pred.update(base=a["b"], full=mix(a, adj))
        rows.extend(score(a, pred, meta, hs=LENGTHS))
        if i % 20 == 0:
            print(f"Scored {i}/{len(study)} frozen backbones.", flush=True)
    # Reproduce the exact old scores with the same data, lead masks and models.
    with (OUT / "paired.csv").open(encoding="utf-8-sig", newline="") as f:
        history = {(r["ds"], int(r["col"]), int(r["seed"]), int(r["h"]), r["model"]): r
                   for r in csv.DictReader(f) if r["experiment"] == "path" and r["part"] == "test"}
    deviations = []
    for row in rows:
        if row["model"] in ("base", "full"):
            ref = history[tuple(row[k] for k in ("ds", "col", "seed", "h", "model"))]
            deviations.extend(abs(row[k] - float(ref[k])) for k in METRICS)
    assert len(deviations) == 400 * len(METRICS) and max(deviations) < 1.e-8
    print("Maximum difference from archived reference scores:", max(deviations))
    write("scores", rows)
    write("coefficients", fits)
    summarize(rows)
    return rows
