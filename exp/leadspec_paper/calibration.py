"""Locked four-coefficient LeadSpec head and paired controls."""
from __future__ import annotations

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from exp import exp_leadspec_backbone_data as data
from exp.exp_pgsc6_variants import fit_readouts
from layers.LeadSpec import LeadSpecCalibration
from modules.LeadSpecShared import SharedCalibration
from modules.LeadSpecARC import assemble
from .common import describe_job
from .models import TRANSFER


def basis(h):
    inv = 1./np.arange(1., h+1)
    return inv, (inv-inv.mean())/inv.std()


def raw(w, h):
    inv, _ = basis(h)
    a, b = np.asarray(w).reshape(2, 2)
    return np.r_[a-b*inv.mean()/inv.std(), b/inv.std()]


class Block:
    """A single contiguous, non-overlapping partition with [origin, lead] arrays."""
    def __init__(self, scale, x, seen, y, valid, base):
        self.scale, self.x, self.seen, self.y, self.valid = scale, x, seen, y, valid
        self.base = base.astype("d")
        self.h = self.base.shape[1]
        self.truth = (scale*y).astype("f")
        self.initial = (scale*self.base).astype("f")
        self.cache = {}
        if y.shape != self.base.shape or valid.shape != y.shape or not np.isfinite(base).all():
            raise ValueError("Prediction grid mismatch")

    def residuals(self, c=cfg.C, ref="shared"):
        key = (c, ref)
        if key in self.cache:
            return self.cache[key]
        q = torch.arange(1, self.h+1, dtype=torch.double)
        if ref == "shared":
            slow = SharedCalibration(self.h, c=c, history=cfg.HISTORY).smooth(self.x, q)
        elif ref == "dynamic":
            slow = LeadSpecCalibration(cfg.HISTORY, c).smooth(self.x, q)
        elif ref == "moving":
            widths = (4*q).long().clamp(1, self.x.shape[1])
            slow = (self.x.double().log1p().flip(1).cumsum(1)[:, widths-1]/widths).expm1().clamp_min(0.)
        else:
            raise KeyError(ref)
        u = LeadSpecCalibration.features(self.x, self.seen, torch.from_numpy(self.base), slow).numpy()
        self.cache[key] = u
        return u

    def design(self, c=cfg.C, ref="shared", coef_penalty=False, order=None):
        u = self.residuals(c, ref)
        inv, phi = basis(self.h)
        grid = inv if coef_penalty else phi
        q = grid[:, None] if order is None else grid[order]
        return np.concatenate((u, u*q), axis=2)

    def fit(self, z, penalties=(cfg.RIDGE,)):
        return np.asarray(fit_readouts(z, self.y, self.base, self.valid, True, penalties))

    def arc(self, z, penalties=(cfg.RIDGE,)):
        return np.stack([assemble(a, j) for a, j in zip(self.fit(z[..., ::2], penalties),
                                                         self.fit(z, penalties))])

    def apply(self, w, c=cfg.C, ref="shared", order=None):
        inv, _ = basis(self.h)
        q = inv[:, None] if order is None else inv[order]
        pred = self.base + (self.residuals(c, ref)*(w[:2]+q*w[2:])).sum(2)
        return (np.maximum(pred, 0.)*self.scale).astype("f")

    def score(self, p):
        return data.score(self.truth, p, self.valid)[0]


def estimates(block):
    """Return raw [a_level, a_local, b_level, b_local] in the 1/h basis."""
    z, h = block.design(), block.h
    fit = lambda a: block.fit(a)[0]
    level, local, joint = fit(z[..., ::2]), fit(z[..., 1::2]), fit(z)
    def partial(level_var, local_var):
        cols = [0, 1] + ([2] if level_var else []) + ([3] if local_var else [])
        lev = [0, 2] if level_var else [0]
        w = np.zeros(4)
        w[cols] = fit(z[..., cols])
        w[lev] = fit(z[..., lev])
        return w
    zero = np.zeros(2)
    params = dict(LeadSpec=assemble(level, joint), joint=joint,
                  level_only=np.column_stack([level, zero]).ravel(),
                  local_only=np.column_stack([zero, local]).ravel(),
                  separate=np.column_stack([level, local]).ravel(),
                  reverse=np.column_stack([joint[::2], local]).ravel(),
                  last=np.repeat(fit(z[..., ::2]+z[..., 1::2]), 2),
                  moving=block.arc(block.design(ref="moving"))[0],
                  dynamic=block.arc(block.design(ref="dynamic"))[0],
                  constant=partial(False, False), level_var=partial(True, False),
                  local_var=partial(False, True))
    ans = {k: raw(v, h) for k, v in params.items()}
    ans["coefficient"] = block.arc(block.design(coef_penalty=True))[0]
    return ans


class Case:
    def __init__(self, args, job):
        self.name, self.ds, self.h, self.seed = job
        self.path = args.root/"jobs"/describe_job(*job)
        self.info = dict(model=self.name, dataset=self.ds, horizon=self.h, seed=self.seed)
        stop, cut, end = cfg.SPLITS
        def get(key, left, right, scale_at, field="forecast"):
            scale = data.scale_at(self.ds, scale_at)
            with np.load(self.path/key/"pred.npz", allow_pickle=False) as ar:
                if float(ar["scale"]) != scale:
                    raise ValueError("Mismatched normalizer")
                pred = ar[field]
            return Block(scale, *data.windows(self.ds, self.h, left, right, scale), pred)
        self.test = get("main", cut, end, stop)
        self.validation = get("main", stop, cut, stop, "validation")
        if not self.test.valid.all() or self.test.valid.shape != (end-cut-self.h+1, self.h):
            raise ValueError("Incomplete rolling test grid")
        if self.name in TRANSFER:
            self.folds = [get(f"fold_{a}", a, b, a-cfg.VALID_LENGTH) for a, b in cfg.FOLDS]
            self.fold_weights = np.stack([data.fit_block(b.x, b.seen, b.y, b.valid, torch.from_numpy(b.base))
                                          for b in self.folds])
            self.w = self.fold_weights.mean(0)
            self.adjusted = self.test.apply(self.w)
            if self.name == "TQD":
                co = [estimates(b) for b in self.folds]
                self.params = {k: np.mean([d[k] for d in co], axis=0) for k in co[0]}
                np.testing.assert_allclose(self.params["LeadSpec"], self.w, rtol=1e-9, atol=1e-10)

    def controls(self):
        for k, w in self.params.items():
            ref = k if k in ("moving", "dynamic") else "shared"
            yield k, self.test.apply(w, ref=ref)
