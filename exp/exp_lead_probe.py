"""Post-selection diagnostic. Swap spectral queries with the learned coefficients frozen."""
import json
from collections import defaultdict

import numpy as np
import torch

from exp.exp_lasc_leads import corrected, eval_split, prefix, signature, LENGTHS
from exp.exp_lasc_supplement import newnet, stream
from exp.exp_lead_controls import read_trial
from exp.exp_lead_paths import models, model_path
from exp.exp_lead_search import LOCK, phi, write
from layers.LeadSpectrum import LeadSpectrum, FILTERS


def movement(a, pred, other, horizon):
    """Use the same targets and NMAE denominator as the primary metric."""
    n = len(pred) - horizon + 1
    mask = a["m"][:n, :horizon]
    delta = (pred - other)[:n, :horizon][mask] * a["k"]
    truth = a["y"][:n, :horizon][mask] * a["k"]
    return float(np.abs(delta).sum() / (np.abs(truth).sum() + 1.e-8))


@torch.no_grad()
def probe(data):
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    rows = []
    for cohort, new in (("original", False), ("extra", True)):
        for task in models(data, new):
            ds, col, length, pct, name, seed = task
            cached = read_trial(task, "lead-confirm" if new else "lead-eval")
            added = read_trial(task, "lead-match")
            checkpoint = model_path(task, new)
            assert signature(checkpoint) == cached["checkpoint"] == added["checkpoint"]
            assert cached["source"] in lock["dev_sources"]
            fitted = cached if new else read_trial(task, "lead-dev")
            coeff = {**fitted["coef"], **added["coef"]}
            test = {**cached["test"], **added["test"]}
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            assert tuple(state["task"]) == tuple(cached["task"]) == tuple(added["task"]) == task
            net = newnet(name).eval()
            net.load_state_dict(state["state"])
            a = eval_split(stream(ds, col, length, pct), net, "test")
            layer = LeadSpectrum(a["x"], a["b"])
            for tag in ("lasc6", *FILTERS):
                fixed = lock["matched_fixed"][tag]
                dynamic_x = phi(a, layer, tag)
                fixed_x = phi(a, layer, fixed)
                dyn = corrected(a, dynamic_x, np.asarray(coeff[tag]))
                swap = corrected(a, fixed_x, np.asarray(coeff[tag]))
                refit = corrected(a, fixed_x, np.asarray(coeff[fixed]))
                anchor = int(fixed.split("_f")[1]) - 1
                np.testing.assert_allclose(swap[:, anchor], dyn[:, anchor], rtol=0., atol=1.e-11)
                for j, h in enumerate(LENGTHS):
                    changing, frozen, independent = [np.array(prefix(a, p, h)) for p in (dyn, swap, refit)]
                    np.testing.assert_allclose(changing, test[tag][j], atol=1.e-11, rtol=0.)
                    np.testing.assert_allclose(independent, test[fixed][j], atol=1.e-11, rtol=0.)
                    shift = movement(a, dyn, swap, h)
                    assert abs(frozen[0] - changing[0]) <= shift + 1.e-12
                    rows.append(dict(cohort=cohort, ds=ds, col=col, seed=seed, h=h, model=tag,
                                     fixed=fixed, full_shift=movement(a, dyn, a["b"], h), query_shift=shift,
                                     frozen_NMAE=frozen[0], frozen_NRMSE=frozen[1],
                                     query_gain_NMAE=frozen[0] - changing[0],
                                     query_gain_NRMSE=frozen[1] - changing[1],
                                     refit_term_NMAE=independent[0] - frozen[0],
                                     refit_term_NRMSE=independent[1] - frozen[1]))
    assert len(rows) == 200 * 5 * len(LENGTHS)
    write("probe_detail", rows)
    groups = defaultdict(list)
    for r in rows:
        for h in ("all", r["h"]):
            groups[r["cohort"], r["model"], r["fixed"], h].append(r)
    fields = list(rows[0])[7:]
    write("probe", [dict(cohort=c, model=k, fixed=f, h=h,
                         **{key: np.mean([r[key] for r in vals]) for key in fields})
                    for (c, k, f, h), vals in groups.items()])
