"""Run a single sigmoid gate on the frozen inputs of the prior paired study."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from exp import exp_lasc_gate as prior
from exp.exp_lasc_leads import signature
from exp.exp_lasc_supplement import ROOT
from layers.LASCSingleGate import LASCSingleGate

OUT = ROOT / "results" / "lasc_single_gate"
CK = OUT / "checkpoints"


def save_csv(name, data):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def stamp():
    sources = prior.fingerprint()
    reference = json.loads((prior.OUT / "selection.json").read_text(encoding="utf8"))
    if sources != reference["sources"]:
        raise ValueError("Source or data mismatch with previous gate experiment")
    return sources + [signature(Path(__file__)), signature(ROOT / "layers" / "LASCSingleGate.py")]


def fit(table, validation, seed):
    """Use the same optimizer, masks, loss, stops and validation objective as the double gate."""
    torch.manual_seed(seed)
    model = LASCSingleGate()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    z, t, f, target, weight = table
    den1 = (target.abs() * weight).sum().clamp_min(1.e-10)
    den2 = (target.square() * weight).sum().clamp_min(1.e-10)
    a, inputs, _ = validation
    ref = prior.metrics(a, a["b"]).mean(0).clip(min=1.e-10)
    best = float("inf")
    trace = []
    for epoch in range(1, max(prior.STOPS) + 1):
        error = model.fuse(t, f, z)["prediction"] - target
        loss = (.75 * (weight * error.abs()).sum() / den1 +
                .25 * ((weight * error.square()).sum() / den2 + 1.e-12).sqrt())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if epoch not in prior.STOPS:
            continue
        with torch.no_grad():
            pair = prior.metrics(a, model(*inputs)["prediction"].numpy()).mean(0)
        score = float((pair / ref).mean())
        if not np.isfinite(score):
            raise ValueError("Non-finite validation error")
        trace.append([epoch, *pair.tolist(), score])
        if score < best:
            best, at = score, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return dict(state=state, best=at, trace=trace)


def checkpoint(job):
    return CK / prior.model_path(*job).name


def restore(obj):
    model = LASCSingleGate().eval()
    model.load_state_dict(obj["state"], strict=True)
    return model


def run(stage, data, i, n):
    if stage != "lasc-single-gate-fit" and (i, n) != (0, 1):
        raise ValueError("Shard only the fitting stage")
    frozen, layers, jobs = prior.load_inputs(data)
    CK.mkdir(parents=True, exist_ok=True)
    sources = stamp()
    if stage != "lasc-single-gate-test":
        for j, job in enumerate(jobs[i::n], 1):
            task, _ = job
            path = checkpoint(job)
            if path.exists():
                prior.checked(path, task, sources)
                continue
            w, net, phase, _ = prior.inputs(job, frozen, layers)
            table = prior.training_table(prior.batch(w, net, phase, "train"))
            validation = prior.batch(w, net, phase, "val")
            record = fit(table, validation, task[-1])
            record.update(task=task, source=sources, cells=len(table[0]))
            temp = path.with_suffix(".partial")
            torch.save(record, temp)
            temp.replace(path)
            if j == 1 or j % 20 == 0:
                print("Single gate fit", i, j, "/", len(jobs[i::n]), flush=True)
    if stage != "lasc-single-gate-fit":
        from exp.exp_lasc_single_gate_report import evaluate
        evaluate(jobs, frozen, layers, sources)
