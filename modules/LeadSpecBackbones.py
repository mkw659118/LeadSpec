"""A common [window, lead] interface for traffic predictors and the locked LeadSpec head."""
import contextlib
import importlib
import io
from types import SimpleNamespace

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from modules.LeadSpecARC import estimate_fold
from modules.LeadSpecShared import SharedCalibration


def make_backbone(name, horizon):
    if name not in cfg.BACKBONES[1:]:
        raise ValueError("Expected a trainable baseline, got "+name)
    options = SimpleNamespace(pred_len=horizon, **cfg.MODEL_CONFIG)
    model = importlib.import_module("baselines."+name).Model
    # The original Fourier implementation prints the sampled frequency indices.
    with contextlib.redirect_stdout(io.StringIO()):
        return model(options)


def forecast(model, history, horizon):
    """Use history only. No future marks, covariates or decoder truth."""
    y = model(history.unsqueeze(-1), None, None, None)
    if y.shape != (len(history), horizon, 1):
        raise ValueError("Unexpected backbone output shape: "+str(y.shape))
    return y[..., 0].clamp_min(0.)


def _features(history, seen, base):
    h = base.shape[1]
    q = torch.arange(1, h+1, dtype=torch.double)
    ref = SharedCalibration(h, c=cfg.C, history=cfg.HISTORY).smooth(history, q)
    u = SharedCalibration.features(history, seen, base.double(), ref).numpy()
    return u


def fit_block(history, seen, truth, valid, base):
    """Fit on one forward-held-out training interval, never the outer validation/test."""
    u = _features(history, seen, base)
    inv = 1./np.arange(1., base.shape[1]+1)
    phi = (inv-inv.mean())/inv.std()
    # Orthonormal basis: ridge on these coefficients equals mean-square lead weight.
    z = np.concatenate((u, u*phi[None,:,None]), axis=2)
    w = estimate_fold(z, truth, base.double().numpy(), valid, penalties=[cfg.RIDGE])[0]
    a, b = w.reshape(2, 2)
    return np.r_[a-inv.mean()*b/inv.std(), b/inv.std()]


def correct(history, seen, base, coefficients):
    """Both raw and corrected outputs are nonnegative in normalized units."""
    h = base.shape[1]
    weights = np.asarray(coefficients, dtype=float)
    if weights.shape != (4,) or not np.isfinite(weights).all():
        raise ValueError("Expected four finite LeadSpec coefficients")
    layer = SharedCalibration(h, c=cfg.C, history=cfg.HISTORY)
    layer.coef.copy_(torch.from_numpy(weights.reshape(2,2)))
    return layer(history, seen, base.double(), torch.arange(1,h+1)).numpy()
