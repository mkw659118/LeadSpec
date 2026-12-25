"""Per-seed experiments. No fit uses observations in the test partition."""
from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from exp import exp_leadspec_backbone_data as data
from exp.exp_selective_lasc import _history, alignment
from .calibration import Block, basis, raw
from .common import FUTURE, load_checkpoint, measures, save_npz, save_json
from .models import TRANSFER, construct
from .training import infer

C_GRID = (.5, 1., 2., 4., 8., 16.)
RIDGE_GRID = (0., .00001, .0001, .0003, .001, .003, .01, .03, .1, .3)
COMPONENTS = ("TQD", "local_only", "level_only", "last", "moving", "dynamic",
              "joint", "separate", "reverse", "coefficient", "LeadSpec")
WEIGHTS = ("constant", "level_var", "local_var", "LeadSpec")
FUTURE_METHODS = ("TQD", "local_only", "level_only", "joint", "LeadSpec")


def main_results(case):
    b, name = case.test, case.name
    base, idx, y, p = data.score(b.truth, b.initial, b.valid)
    target = cfg.SPLITS[1]+idx
    np.testing.assert_array_equal(target, np.arange(*cfg.SPLITS[1:]))
    np.testing.assert_array_equal(y, data.series(case.ds)[0][target, 0].astype("f"))
    count = np.convolve(np.ones(len(b.base), dtype=int), np.ones(case.h, dtype=int))
    archive = dict(target=target, truth=y, base=p, count=count, truth_windows=b.truth, base_windows=b.initial)
    rows = [dict(**case.info, variant=name, targets=len(idx), **base)]
    if name in TRANSFER:
        calibrated, ix, truth, pred = data.score(b.truth, case.adjusted, b.valid)
        np.testing.assert_array_equal(ix, idx)
        np.testing.assert_array_equal(truth, y)
        archive.update(calibrated=pred, coef=case.w, fold_coef=case.fold_weights, calibrated_windows=case.adjusted)
        rows.append(dict(**case.info, variant="LeadSpec" if name == "TQD" else name+"+LeadSpec",
                         targets=len(idx), **calibrated))
        print(f"  coefficients [a_level,a_local,b_level,b_local] = {case.w.tolist()}")
    save_npz(case.path/"aligned.npz", **archive)
    return rows


def controls(case):
    save_json(case.path/"readouts.json", {k: w.tolist() for k, w in case.params.items()})
    result = {"TQD": case.test.score(case.test.initial)}
    result.update({k: case.test.score(pred) for k, pred in case.controls()})
    return {k: dict(**case.info, variant=k, targets=600, **v) for k, v in result.items()}


def curves(case):
    inv, _ = basis(case.h)
    w = case.w[:2]+inv[:, None]*case.w[2:]
    return [dict(**case.info, lead=i+1, level=float(a), local=float(b)) for i, (a, b) in enumerate(w)]


def diagnostics(case):
    b = case.test
    *_, avg = alignment(b.valid, case.h, case.h)
    rows, leads = [], []
    for k, pred in (("TQD", b.initial), ("LeadSpec", case.adjusted)):
        s = b.score(pred)
        a = avg(np.abs(b.truth.astype("d")-pred)).sum()/(np.abs(avg(b.truth)).sum()+1e-8)
        rows.append(dict(**case.info, variant=k, targets=600, A=float(a), C=float(a-s["NMAE"]), **s))
        for i in range(case.h):
            leads.append(dict(**case.info, variant=k, lead=i+1, targets=len(pred),
                              **measures(b.truth[:, i], pred[:, i])))
    return rows, leads


def sensitivity(case):
    """Validation grid is reported separately. Never reselect the locked main model on test."""
    val, test = case.validation, case.test
    ref = val.score(val.initial)
    grid, out, subsets = [], [], []
    def add(axis, value, w, c=cfg.C):
        met = test.score(test.apply(w, c))
        out.append(dict(**case.info, axis=axis, value=value, targets=600, **met))
    for c in C_GRID:
        penalties = RIDGE_GRID if c == cfg.C else (RIDGE_GRID[3:] if c >= 1 else [cfg.RIDGE])
        estimates = np.mean([b.arc(b.design(c), penalties) for b in case.folds], axis=0)
        for lam, z in zip(penalties, estimates):
            w = raw(z, case.h)
            if c == cfg.C and lam == cfg.RIDGE:
                np.testing.assert_allclose(w, case.w, atol=1e-9, rtol=0)
            if c >= 1 and lam >= cfg.RIDGE:
                s = val.score(val.apply(w, c))
                cost = np.mean([s[k]/max(ref[k], 1e-12) for k in cfg.METRICS[:2]])
                grid.append(dict(**case.info, c=c, ridge=lam, objective=float(cost), **s))
            if c == cfg.C:
                add("lambda", lam, w)
            if lam == cfg.RIDGE:
                add("c", c, w, c)
    for m in range(1, 4):
        rows = []
        for ids in combinations(range(3), m):
            w = case.fold_weights[list(ids)].mean(0)
            met = test.score(test.apply(w))
            rows.append(met)
            subsets.append(dict(**case.info, M=m, folds="+".join(str(cfg.FOLDS[k][0]) for k in ids),
                                targets=600, **met))
        out.append(dict(**case.info, axis="M", value=float(m), targets=600,
                        **{k: float(np.mean([r[k] for r in rows])) for k in cfg.METRICS}))
    return grid, out, subsets


@torch.no_grad()
def later(args, case):
    """Frozen Abilene TQD. Align within each week, retain zero targets in evaluation."""
    net = construct("TQD", case.h, 256, args.train["batch_size"], torch.device("cpu"))
    net.load_state_dict(load_checkpoint(case.path/"main"/"best.pt", "cpu"), strict=True)
    q = torch.arange(1, case.h+1, dtype=torch.float32)
    scale = case.test.scale
    joined = {"tail": [], "later": []}
    by_week = []
    with np.load(FUTURE, allow_pickle=False) as ar:
        for week, (values, start) in enumerate(zip(ar["values"], ar["starts"]), 2):
            part = "tail" if week == 2 else "later"
            present = (np.isfinite(values) & (values > 0))[:, None]
            src = SimpleNamespace(values=values[:, None], observed=present, history=cfg.HISTORY,
                                  horizon=case.h, statistics=SimpleNamespace(scale=[scale]))
            xx, flags, _, _ = _history(src, int(start), len(values), case.h)
            x, seen = torch.from_numpy(xx), torch.from_numpy(flags)
            forecast = infer(net, x, seen, q, "cpu", 512)
            ids = int(start)+np.arange(len(x))[:, None]+np.arange(case.h)
            targets = values[ids]/scale
            b = Block(scale, x, seen, targets, np.isfinite(targets), forecast)
            *_, avg = alignment(b.valid, case.h, case.h)
            y = values[start:].astype("f").astype("d")
            aligned = {"truth": y, "week": np.full(len(y), week), "target": np.arange(start, len(values))}
            for k in FUTURE_METHODS:
                pred = b.initial if k == "TQD" else b.apply(case.params[k])
                p = avg(pred).astype("f").astype("d")
                aligned[k] = p
                by_week.append(dict(**case.info, period=part, week=week, variant=k, targets=len(y),
                                    zero_targets=int((y == 0).sum()), **measures(y, p)))
            joined[part].append(aligned)
    results = []
    for part, arr in joined.items():
        pool = {k: np.concatenate([r[k] for r in arr]) for k in arr[0]}
        y = pool["truth"]
        if len(y) != {"tail": 1032, "later": 41472}[part]:
            raise ValueError("Cross-period scoring lost targets")
        save_npz(case.path/(part+"_aligned.npz"), **pool)
        for k in FUTURE_METHODS:
            results.append(dict(**case.info, period=part, variant=k, targets=len(y),
                                zero_targets=int((y == 0).sum()), **measures(y, pool[k])))
    return results, by_week
