"""Single-head LASC study: new readouts only, using the archived TQD and spectral6."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from exp.exp_lasc_measure import adjust, split
from exp.exp_lasc_simple import DEST as ARCHIVE, LENGTHS, design
from exp.exp_lasc_supplement import ckpt, newnet, predict, stream, tasks, windows
from exp.exp_selective_lasc import _robust_fit

OUT = ARCHIVE.parent / "lasc_simple_leads"
Q = np.arange(1, 21)
FIXED = ("fixed1", "fixed5", "fixed10", "fixed20")
NEW = (*FIXED, "reverse", "p1", "p1.5", "p3", "p4", "hard")
MAIN = ("base", "time6", "spectral6", *NEW)
HOLD = {
    "even": tuple(range(2, 21, 2)),
    "anchors": (1, 5, 10, 15, 20),
    "first15": tuple(range(1, 16)),
}


def signature(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_archive():
    saved, coefs = {}, {}
    with (ARCHIVE / "scores.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["model"] in ("base", "time6", "spectral6"):
                key = (r["ds"], int(r["col"]), int(r["seed"]), int(r["h"]), r["model"])
                assert key not in saved
                saved[key] = (float(r["window"]), float(r["wrmse"]))
    with (ARCHIVE / "coefficients.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["model"] == "spectral6":
                coefs[r["ds"], int(r["col"]), int(r["seed"])] = np.array(json.loads(r["coefficients"]))
    assert len(saved) == 600 and len(coefs) == 100
    return saved, coefs


def response(omega, tag):
    # Only the filter changes. The lead interaction in the readout always uses true h.
    if tag == "hard":
        return (omega[:, None] <= 1. / np.sqrt(Q)[None]).astype(float)
    if tag.startswith("fixed"):
        h = np.full_like(Q, int(tag[5:]))
    elif tag == "reverse":
        h = 21 - Q
    elif tag == "spectral6" or tag.startswith("p"):
        h = Q
    else:
        raise ValueError(tag)
    p = float(tag[1:]) if tag.startswith("p") else 2.
    return 1. / (1. + np.outer(omega**p, h))


def prepare(a):
    x, b = a["x"], a["b"]
    n = x.shape[1]
    omega = np.pi * np.arange(1, n) / n
    center = x.mean(axis=1, keepdims=True)
    basis = np.sqrt(2. / n) * np.cos(np.outer(np.arange(n) + .5, omega))
    a["r"] = ((x - center) @ basis) * basis[-1]
    a["omega"] = omega
    a["endpoint"] = x[:, -1:] - center
    a["gap"] = (x[:, -1:] - b) / (x[:, -1:] + b + .01)
    return a


def features(a, tag):
    slow = a["r"] @ response(a["omega"], tag)
    parts = np.stack((slow, a["endpoint"] - slow), axis=-1)
    lead = 2. * np.log(Q) / np.log(20.) - 1.
    return np.concatenate((parts, parts * lead[None, :, None], parts * a["gap"][..., None]), axis=-1)


def fit(a, phi, observed):
    mask = a["m"] & np.isin(Q, observed)[None, :]
    y = (a["y"] - a["b"])[mask]
    rows = np.column_stack((np.arange(len(y)), y, phi[mask]))
    coef = _robust_fit(rows).numpy()
    assert np.isfinite(coef).all()
    return coef, int(mask.sum())


def corrected(a, phi, coef):
    correction = adjust(a, (phi @ coef)[..., None])[..., 0]
    assert np.all(np.abs(correction) <= .15 * (a["b"] + .1) + 1.e-12)
    return np.maximum(0., a["b"] + correction)


def eval_split(w, net, part):
    # Keep all origins down to one remaining observation for the common-target curves.
    x, seen, y, m = windows(w, part, minimum=1)
    b = predict(net, x, seen).double().numpy()
    a = prepare(dict(x=x.double().numpy(), s=seen.numpy(), y=y, m=m, b=b, k=w.factor))
    # Index by target timestamp. All 20 leads predict exactly the same y at each row.
    t = np.arange(19, len(y))
    indices = t[:, None] - Q[None, :] + 1
    valid = m[indices, Q - 1].all(axis=1)
    a["indices"] = indices[valid]
    same = y[a["indices"], Q-1]
    assert len(same) and (same == same[:, :1]).all()
    return a


def errors(y, pred, axis=None):
    d = y - pred
    mae = np.sum(np.abs(d), axis=axis) / (np.sum(np.abs(y), axis=axis) + 1.e-8)
    rmse = np.sqrt(np.sum(d*d, axis=axis)) / (np.sqrt(np.sum(y*y, axis=axis)) + 1.e-8)
    return np.stack((mae, rmse), axis=-1)


def prefix(a, pred, h):
    # This is the original unaggregated H-step metric, including the right boundary.
    n = len(pred) - h + 1
    keep = a["m"][:n, :h]
    y = a["y"][:n, :h][keep] * a["k"]
    p = pred[:n, :h][keep] * a["k"]
    return errors(y, p).tolist()


def per_lead(a, pred, leads):
    columns = np.asarray(leads) - 1
    i = a["indices"][:, columns]
    return errors(a["y"][i, columns] * a["k"], pred[i, columns] * a["k"], axis=0)


@torch.no_grad()
def one(task, saved, coefs):
    ds, col, length, pct, name, seed = task
    key = ds, col, seed
    pack = torch.load(ckpt(task), map_location="cpu", weights_only=True)
    assert tuple(pack["task"]) == task
    net = newnet(name).eval()
    net.load_state_dict(pack["state"])
    w = stream(ds, col, length, pct)
    tr = prepare(split(w, net, "train"))
    val, test = [eval_split(w, net, part) for part in ("val", "test")]
    result = dict(ds=ds, col=col, seed=seed, validation={}, main={}, leads={}, held={}, fits=[],
                  test_targets=len(test["indices"]), val_targets=len(val["indices"]))
    # Never refit or rescore archived headline rows. New per-lead curves need predictions.
    for tag in ("base", "time6", "spectral6"):
        result["main"][tag] = [saved[(*key, h, tag)] for h in LENGTHS]
    result["leads"]["base"] = per_lead(test, test["b"], Q).tolist()
    for split_name, seen_leads in HOLD.items():
        unseen = Q[~np.isin(Q, seen_leads)]
        assert len(unseen) + len(seen_leads) == 20
        base = np.asarray(result["leads"]["base"])[unseen-1]
        result["held"][split_name] = dict(seen=list(seen_leads), unseen=unseen.tolist(),
                                          validation={}, leads={"base": base.tolist()})
    for tag in ("spectral6", *NEW):
        train_phi, test_phi = [features(a, tag) for a in (tr, test)]
        if tag == "spectral6":
            np.testing.assert_allclose(test_phi, design(test["x"], test["b"]), atol=1.e-12, rtol=1.e-12)
            coef = coefs[key]
        else:
            coef, n = fit(tr, train_phi, Q)
            result["fits"].append(["all", tag, n, coef.tolist()])
        if tag in FIXED:
            val_phi = features(val, tag)
            pv = corrected(val, val_phi, coef)
            result["validation"][tag] = [prefix(val, pv, h) for h in LENGTHS]
        pt = corrected(test, test_phi, coef)
        if tag != "spectral6":
            result["main"][tag] = [prefix(test, pt, h) for h in LENGTHS]
        if tag in ("spectral6", *FIXED, "reverse"):
            result["leads"][tag] = per_lead(test, pt, Q).tolist()
        if tag in ("spectral6", *FIXED):
            for split_name, case in result["held"].items():
                coef, n = fit(tr, train_phi, case["seen"])
                result["fits"].append([split_name, tag, n, coef.tolist()])
                if tag in FIXED:
                    pv = corrected(val, val_phi, coef)
                    case["validation"][tag] = per_lead(val, pv, case["seen"]).mean(0).tolist()
                pt = corrected(test, test_phi, coef)
                case["leads"][tag] = per_lead(test, pt, case["unseen"]).tolist()
    assert len(result["fits"]) == 25
    return result


def run_leads(data, i=0, n=1):
    study = [t for t in tasks(data, False) if t[2:5] == (96, 100, "TQD")]
    assert len(study) == len(set(study)) == 100
    saved, coefs = load_archive()
    cache = OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), ARCHIVE/"scores.csv", ARCHIVE/"coefficients.csv",
             ARCHIVE.parent/"lasc_supplement"/"plan.json"]
    fingerprint = [signature(p) for p in files]
    results = []
    for j, task in enumerate(study[i::n], 1):
        path = cache / (ckpt(task).stem + ".json")
        provenance = fingerprint + [signature(ckpt(task))]
        if path.exists():
            record = json.loads(path.read_text(encoding="utf8"))
            if record["fingerprint"] != provenance:
                raise RuntimeError(f"Source or model changed. Inspect cache first: {path}")
        else:
            record = one(task, saved, coefs)
            record["fingerprint"] = provenance
            temp = path.with_suffix(".partial")
            temp.write_text(json.dumps(record, allow_nan=False), encoding="utf8")
            temp.replace(path)
        results.append(record)
        if j % 10 == 0:
            print(f"Shard {i}/{n}: {j} paired models complete", flush=True)
    if n == 1:
        from exp.exp_lasc_leads_report import summarize
        summarize(results)
    return results
