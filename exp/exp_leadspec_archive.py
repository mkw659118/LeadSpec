"""Read-only compatibility with the signed pre-rename experiment."""
import json

import numpy as np
import torch

from exp import exp_leadspec as study
from modules.LeadSpec import LeadSpec

ARCHIVE = study.ROOT / "results/pgsc4_full"
OLD_LABEL = "PGSC-4"


def read_original_fit():
    verified = json.loads((ARCHIVE / "verified.json").read_text(encoding="utf8"))
    evidence = json.loads((ARCHIVE / "evaluation.json").read_text(encoding="utf8"))
    path = ARCHIVE / "fit.json"
    if (verified["status"] != "pass" or study.sign(path) != verified["fit"]
            or verified["fit"] != evidence["fit"] or verified["scores"] != evidence["files"]["per_seed.csv"]):
        raise ValueError("Original evaluation and fit do not match")
    saved = json.loads(path.read_text(encoding="utf8"))
    for root, files in ((study.ROOT, saved["sources"]), (ARCHIVE, evidence["files"])):
        for name, digest in files.items():
            if study.sign(root / name) != digest:
                raise ValueError("Changed archive dependency: " + name)
    if saved["default"] != dict(c=study.DEFAULTS.c, ridge=study.DEFAULTS.ridge, folds=study.DEFAULTS.folds):
        raise ValueError("Archived calibration settings differ")
    return saved["jobs"]


@torch.no_grad()
def replay():
    """Recompute network forecasts with the original weights. No files are written."""
    jobs = read_original_fit()
    manifest = {r["file"]: r["sha256"] for r in study.read(ARCHIVE / "manifest.csv")}
    scores = {study.code(r["dataset"], int(r["horizon"]), int(r["seed"])): r
              for r in study.read(ARCHIVE / "per_seed.csv")
              if r["variant"] == OLD_LABEL and r["condition"] == "clean"}
    checked = windows = 0
    for ds, h in study.TASKS:
        x, s, y, _, idx, nets, scale, _ = study.get_block(ds, h, study.DEFAULTS.folds)
        q = torch.arange(1, h + 1).float()
        for seed, net in zip(study.SEEDS, nets):
            tag = study.code(ds, h, seed)
            path = ARCHIVE / "windows" / (tag + ".npz")
            if study.sign(path) != manifest[path.name]:
                raise ValueError("Changed archive predictions: " + tag)
            weights = jobs[tag]["weights"][OLD_LABEL]
            model = LeadSpec(tqd=net).set_coefficients(weights).eval()
            with np.load(path, allow_pickle=False) as ar:
                np.testing.assert_array_equal(idx.numpy(), ar["indices"])
                np.testing.assert_array_equal((y * scale).astype("f"), ar["truth"])
                for condition in study.CONDITIONS:
                    clean = condition == "clean"
                    xx, ss = (x, s) if clean else study.six.missing(x, s, idx, "block", seed)
                    pred = (model(xx, ss, q).numpy() * scale).astype("f")
                    key = OLD_LABEL if clean else "block_" + OLD_LABEL
                    np.testing.assert_array_equal(pred, ar[key], err_msg=tag)
                    if clean:
                        metrics = study.prior.score(ds, ar["truth"], pred)
                        np.testing.assert_allclose(metrics, [float(scores[tag][k]) for k in study.KEYS],
                                                   rtol=0., atol=1.e-12, err_msg=tag)
            checked += 1
            windows += len(x)
    if checked != study.JOBS:
        raise ValueError("Incomplete archive replay")
    result = dict(model=study.LABEL, status="pass", jobs=checked, windows=windows,
                  conditions=study.CONDITIONS, max_prediction_difference=0.)
    print(json.dumps(result, indent=2))
    return result
