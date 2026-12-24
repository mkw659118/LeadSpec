"""Post-hoc diagnostic. Freeze the mean gate before looking at the corresponding test forecasts."""
import csv
import json
import numpy as np
import torch

from exp.exp_lasc_fusion import OUT, LOCK, LENGTHS, source, fit_phase, write, blend, infer
from exp.exp_lasc_leads import prefix, signature, eval_split
from exp.exp_lasc_supplement import stream, newnet
from exp.exp_lead_paths import models, model_path
from exp.exp_lasc_leads_report import boot_indices
from exp.exp_lead_results import path_scores, intervals


def frozen_weights(out):
    # A common set of origins for all leads. No target values enter the averages.
    last = len(out["valid"]) - out["spectral_weight"].shape[1] + 1
    ok = out["valid"][:last, 0]
    w = out["spectral_weight"][:last][ok]
    if not len(w):
        raise ValueError("No usable validation windows")
    return float(w.mean()), w.mean(0)


@torch.no_grad()
def check(data):
    assert json.loads(LOCK.read_text(encoding="utf8"))["source"] == source()
    with (OUT / "checkpoints.csv").open(encoding="utf-8-sig", newline="") as f:
        digests = {(r["ds"], int(r["col"]), int(r["seed"])): r["sha256"] for r in csv.DictReader(f)}
    with (OUT / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
        reference = {(r["ds"], int(r["col"]), int(r["seed"]), int(r["h"])):
                     [float(r["NMAE"]), float(r["NRMSE"])] for r in csv.DictReader(f) if r["model"] == "fusion"}
    assert len(digests) == 200 and len(reference) == 400
    rows, weights = [], []
    for extra in (False, True):
        for task in models(data, extra):
            ds, col, length, pct, name, seed = task
            p = model_path(task, extra)
            assert signature(p) == digests.pop((ds, col, seed))
            net = newnet(name).eval().requires_grad_(False)
            net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["state"])
            w = stream(ds, col, length, pct)
            layer = fit_phase(w, ds, data["train_end"])
            val = infer(layer, eval_split(w, net, "val"), data["train_end"])
            avg, schedule = frozen_weights(val)
            meta = dict(ds=ds, col=col, seed=seed)
            weights.append(dict(**meta, mean=avg, by_lead=json.dumps(schedule.tolist())))
            a = eval_split(w, net, "test")
            out = infer(layer, a, data["val_end"])
            if len(weights) == 1:
                # Document the first complete test origin, independent of prediction quality.
                i = np.flatnonzero(a["m"].all(1))[0]
                write("example", [dict(**meta, first_target=int(data["val_end"] + i), lead=j + 1,
                                       **{k: arr[i, j] for k, arr in out.items() if k != "valid"},
                                       target=a["y"][i, j]) for j in range(a["b"].shape[1])])
            for tag, pred in [("val_mean", blend(out, avg)), ("val_lead", blend(out, schedule)),
                              ("fusion", out["prediction"])]:
                for h in LENGTHS:
                    v = prefix(a, pred, h)
                    if tag == "fusion":
                        np.testing.assert_allclose(v, reference.pop((ds, col, seed, h)), rtol=0, atol=1.e-10)
                    rows.append(dict(**meta, h=h, model=tag, NMAE=v[0], NRMSE=v[1]))
        print("Evaluated", len(weights), "frozen gate controls", flush=True)
    assert not digests and not reference
    keys, scores = path_scores(rows)
    idx = boot_indices(keys)
    samples = np.stack([np.bincount(x, minlength=len(keys)) for x in idx]) / len(keys)
    comparisons = []
    for name, values in scores.items():
        print(name, values.mean(0))
        if name != "fusion":
            comparisons.extend(intervals({}, values, scores["fusion"], samples, name, "fusion"))
    write("matched_weights", weights)
    write("matched_scores", rows)
    write("matched_paired", comparisons)
