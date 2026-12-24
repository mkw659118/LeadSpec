"""Replay fitted sensitivity variants on the validation time interval."""
import json

import numpy as np
import torch

from exp import exp_leadspec as study
from exp.exp_leadspec_collect import K, meanstd, read, save, sweep
from modules.LeadSpec import LeadSpec


@torch.no_grad()
def validate(out):
    cfg = study.load_fit(out)
    six = study.six
    old = {(r["dataset"], int(r["horizon"]), int(r["seed"]), r["variant"]):
           np.array(json.loads(r["coefficients"])) for r in study.read(study.prior.OUT / "coefficients.csv")}
    records = []
    for ds, h in study.TASKS:
        data = study.backbone.dataset(ds, h)
        x, s, y, mask = study.block(data, 2100, 2400, data.factor)
        *_, average = six.alignment(mask, h, h)
        idx = torch.arange(len(y)) + 2100
        if idx[-1] + h != 2400:
            raise ValueError("Unexpected validation interval")
        saved = [study.backbone.load((ds, h, seed)) for seed in study.SEEDS]
        reference = six.model_for(saved[0]["phase"], study.prior.PERIOD[ds], data.history)
        q = torch.arange(1, h + 1).float()
        model = LeadSpec().eval()
        cache = study.candidates(x, q, model.calibration)
        bands = six.bands(reference, x, s, idx, h)
        observed = average((y * data.factor).astype("f")).astype("f")
        for seed, job in zip(study.SEEDS, saved):
            weights = cfg["jobs"][study.code(ds, h, seed)]["weights"]
            model.tqd.load_state_dict(job["tqd"])
            model.set_coefficients(weights[study.LABEL])
            live, base = model(x, s, q, return_base=True)
            z = study.predict(x, s, base, q, live, weights, cache, True)
            results = {"TQD": base.numpy()}
            for key in (study.LABEL, *study.SWEEP):
                results[key] = z[key]
                ref = six.LABEL if key == study.LABEL else key
                cues = six.design(bands, base.numpy(), s, ref)
                name = ref if ref == six.LABEL else "6_" + ref
                results[name] = np.maximum(0., base.numpy() + cues @ old[ds, h, seed, ref])
            for label, value in results.items():
                pred = (value * data.factor).astype("f")
                scores = study.prior.metrics(observed, average(pred).astype("f"))
                records.append(dict(dataset=ds, horizon=h, seed=seed, variant=label,
                                    targets=len(observed), **study.prior.vals(scores)))
    if len(records) != study.JOBS * (3 + 2 * len(study.SWEEP)):
        raise ValueError("Incomplete validation sweep")
    study.prior.save(out / "validation_per_seed.csv", records)
    raw = read(out, "validation_per_seed")
    summary = meanstd(raw, ["dataset", "horizon", "variant"], K)
    save(out, "validation_sensitivity", sweep(summary))
    network = raw.groupby(["horizon", "seed", "variant"], sort=False)[K].mean().reset_index()
    avg = meanstd(network, ["horizon", "variant"], K)
    save(out, "network_validation_sensitivity", sweep(avg))
    print("Validated", len(records), "network scores")
