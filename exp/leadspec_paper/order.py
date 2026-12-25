"""Lead permutation controls, with both frozen and re-estimated coefficients."""
from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np

from modules.LeadSpecARC import assemble
from .calibration import basis, raw


@lru_cache(maxsize=4)
def orders(h, smoke):
    rng = np.random.default_rng(20261224)
    original = tuple(range(h))
    reverse = original[::-1]
    shift = original[1:]+original[:1]
    if h == 5:
        mixed = [p for p in itertools.permutations(original) if p != original]
        keep = [p for p in mixed if p[0] == 0]
    elif h == 20:
        mixed, keep = [], []
        while len(mixed) < 200:
            p = tuple(int(i) for i in rng.permutation(h))
            if p not in (original, reverse, shift) and p not in mixed:
                mixed.append(p)
        while len(keep) < 50:
            p = (0, *(int(i) for i in rng.permutation(original[1:])))
            if p != original and p not in keep:
                keep.append(p)
    else:
        raise ValueError(h)
    if smoke:
        mixed, keep = mixed[:2], keep[:1]
    rows = []
    for j, perm in enumerate(dict.fromkeys([reverse, shift]+mixed+keep)):
        rows.append(dict(horizon=h, order_id=j, permutation=" ".join(str(i+1) for i in perm),
                         reverse=int(perm == reverse), shift=int(perm == shift),
                         shuffle=int(perm in mixed), keep_first=int(perm in keep)))
    return rows


def refit(case, changed):
    """Re-estimate on the same three past-only blocks, keeping four parameters per arm."""
    inv, phi = basis(case.h)
    coeffs = []
    for b, w in zip(case.folds, case.fold_weights):
        z = b.design()
        y = b.design(order=changed)
        common = b.fit(y[..., ::2])[0]
        retained = np.array([w[0]+inv.mean()*w[2], inv.std()*w[2]])
        level, local = y.copy(), y.copy()
        level[..., 3] = z[..., 3]
        local[..., 2] = z[..., 2]
        coeffs.append([raw(assemble(common, b.fit(level)[0]), case.h),
                       raw(assemble(retained, b.fit(local)[0]), case.h),
                       raw(assemble(common, b.fit(y)[0]), case.h)])
    return np.mean(coeffs, axis=0)


def experiment(case, smoke):
    rows = []
    original = np.arange(case.h)
    for desc in orders(case.h, smoke):
        i = desc["order_id"]
        perm = np.fromstring(desc["permutation"], dtype=int, sep=" ")-1
        both = np.column_stack([perm, perm])
        params = refit(case, both)
        for j, arm in enumerate(("level", "local", "both")):
            grid = both.copy()
            if j < 2:
                grid[:, 1-j] = original
            for mode, w in (("frozen", case.w), ("refit", params[j])):
                metrics = case.test.score(case.test.apply(w, order=grid))
                rows.append(dict(**case.info, mode=mode, arm=arm, order_id=i, targets=600,
                                 a1=w[0], a2=w[1], b1=w[2], b2=w[3], **metrics))
        if (i+1) % 25 == 0:
            print(f"  {i+1} permutations complete", flush=True)
    return rows
