"""Train just the two-gate network, with separate validation and test passes."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from exp.exp_lasc_fusion import OUT as PRIOR, infer, source as previous_source
from exp.exp_lasc_leads import eval_split, prefix, signature
from exp.exp_lasc_supplement import ROOT, newnet, stream
from exp.exp_lead_paths import models, model_path
from layers.LASCGate import LASCGate
from layers.LASCFusion import LASCFusion
from layers.TemporalQueryDecoder import TemporalQueryDecoder

OUT = ROOT / "results" / "lasc_gate"
CK = OUT / "checkpoints"
HORIZONS = (5, 20)
STOPS = (2, 5, 10, 20)
CASES = ("dual_gate", "softmax")
LEADS = torch.arange(1, 21)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(name, entries):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


def load_inputs(data):
    assert (data["train_end"], data["val_end"], data["end"]) == (2100, 2400, 3000)
    archived = json.loads((PRIOR / "selection.json").read_text(encoding="utf8"))
    assert previous_source() == archived["source"]
    frozen = {(r["ds"], int(r["col"]), int(r["seed"])): r["sha256"]
              for r in rows(PRIOR / "checkpoints.csv")}
    layers = {}
    for r in rows(PRIOR / "harmonics.csv"):
        layer = LASCFusion(int(r["period"]))
        layer.coef.copy_(torch.tensor(json.loads(r["coef"]), dtype=torch.float64))
        layer.fitted.fill_(True)
        layers[r["ds"], int(r["col"])] = layer.eval()
    jobs = [(t, extra) for extra in (False, True) for t in models(data, extra)]
    assert len(layers) == 40 and len(frozen) == len(jobs) == 200
    return frozen, layers, jobs


def inputs(job, frozen, layers):
    task, extra = job
    ds, col, length, pct, name, seed = task
    path = model_path(task, extra)
    assert (length, pct, name) == (96, 100, "TQD")
    assert signature(path) == frozen[ds, col, seed]
    stored = torch.load(path, weights_only=True, map_location="cpu")
    assert tuple(stored["task"]) == task
    net = newnet(name).eval().requires_grad_(False)
    assert type(net) is TemporalQueryDecoder
    net.load_state_dict(stored["state"])
    return stream(*task[:4]), net, layers[ds, col], CK / path.name


@torch.no_grad()
def batch(w, net, phase, part):
    a = eval_split(w, net, part)
    first = {"train": w.history, "val": 2100, "test": 2400}[part]
    out = infer(phase, a, first)
    # Old rule predictions are retained as a reference only, never passed to the MLP.
    inputs = tuple(torch.from_numpy(out[k]) for k in ("baseline", "spectral_prediction", "fast_share"))
    return a, (*inputs, LEADS, torch.from_numpy(out["valid"])), out["prediction"]


def observations(mask):
    """Each horizon receives half the mass, using all valid cells of complete origins."""
    result = np.zeros(mask.shape, dtype=np.float64)
    for h in HORIZONS:
        use = mask[:len(mask)-h+1, :h]
        if not use.any():
            raise ValueError("No training support for a required horizon")
        result[:len(use), :h] += use / (len(HORIZONS) * use.sum())
    return result


def training_table(train):
    a, args, _ = train
    t, f, r, h, valid = args
    weight = observations(a["m"] & valid.numpy())
    idx = weight > 0
    features = LASCGate.features(t, f, r, h)[idx].float()
    return (features, t[idx].float(), f[idx].float(), torch.from_numpy(a["y"][idx]).float(),
            torch.from_numpy(weight[idx]).float())


def metrics(a, pred):
    return np.array([prefix(a, pred, h) for h in HORIZONS])


def train_gate(table, val, seed, control):
    torch.manual_seed(seed)
    gate = LASCGate(softmax_control=control)
    opt = torch.optim.Adam(gate.parameters(), lr=.01)
    z, t, f, target, w = table
    den1 = (target.abs() * w).sum().clamp_min(1.e-10)
    den2 = (target.square() * w).sum().clamp_min(1.e-10)
    av, xval, _ = val
    ref = metrics(av, av["b"]).mean(0).clip(min=1.e-10)
    trace = []
    best = float("inf")
    for epoch in range(1, max(STOPS) + 1):
        gt, gf = gate.gains(z).unbind(-1)
        error = gt * t + gf * f - target
        loss = .75 * (w * error.abs()).sum() / den1 + .25 * ((w * error.square()).sum() / den2 + 1.e-12).sqrt()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if epoch in STOPS:
            with torch.no_grad():
                pair = metrics(av, gate(*xval)["prediction"].numpy()).mean(0)
            score = float((pair / ref).mean())
            if not np.isfinite(score):
                raise ValueError("Non-finite validation error")
            trace.append([epoch, *pair.tolist(), score])
            if score < best:
                best, at = score, epoch
                state = {k: v.detach().clone() for k, v in gate.state_dict().items()}
    return dict(state=state, best=at, trace=trace)


def restore(stored, tag="dual_gate"):
    if tag not in CASES:
        raise ValueError(tag)
    gate = LASCGate(softmax_control=tag == "softmax").eval()
    gate.load_state_dict(stored[tag]["state"])
    return gate


def fingerprint():
    return [signature(p) for p in (Path(__file__), ROOT / "layers" / "LASCGate.py",
                                   PRIOR / "harmonics.csv", PRIOR / "checkpoints.csv")]


def checked(path, task, stamp):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(saved["task"]) != task or saved["source"] != stamp:
        raise RuntimeError("Gate cache belongs to a different experiment: " + str(path))
    return saved


def run(stage, data, i, n):
    if stage != "lasc-gate-fit" and (i, n) != (0, 1):
        raise ValueError("Use lasc-gate-fit for training shards, then lasc-gate-test for all paths")
    CK.mkdir(exist_ok=True, parents=True)
    stamp = fingerprint()
    frozen, layers, jobs = load_inputs(data)
    if stage != "lasc-gate-test":
        for k, job in enumerate(jobs[i::n], 1):
            task, extra = job
            path = CK / model_path(task, extra).name
            if path.exists():
                checked(path, task, stamp)
                continue
            w, net, phase, path = inputs(job, frozen, layers)
            table = training_table(batch(w, net, phase, "train"))
            val = batch(w, net, phase, "val")
            record = dict(task=task, source=stamp, cells=len(table[0]))
            for tag in CASES:
                record[tag] = train_gate(table, val, task[-1], tag == "softmax")
            tmp = path.with_suffix(".partial")
            torch.save(record, tmp)
            tmp.replace(path)
            if k % 10 == 0 or k == 1:
                print("Gate fit", i, k, "/", len(jobs[i::n]), flush=True)
    if stage != "lasc-gate-fit":
        from exp.exp_lasc_gate_report import evaluate
        evaluate(jobs, frozen, layers, stamp)
