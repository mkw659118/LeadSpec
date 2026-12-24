"""Prediction-level LASC. The temporal decoder is external and stays frozen."""
from __future__ import annotations

import math
import torch
from torch import nn


class LASCFusion(nn.Module):
    """Fit three harmonic pairs once, then mix two nonnegative forecasts.

    Values are in the TQD training-mean units. Each start is the zero-based
    index of the FIRST forecast target on the same grid as the training data.
    flow contains the same causal imputations as the TQD input.
    """

    def __init__(self, period: int):
        super().__init__()
        if period < 7 or int(period) != period:
            raise ValueError("Three harmonics require an integer period of at least 7")
        self.register_buffer("period", torch.tensor(int(period)))
        self.register_buffer("coef", torch.zeros(6, dtype=torch.float64))
        self.register_buffer("fitted", torch.tensor(False))

    def _basis(self, index):
        angle = index.remainder(self.period).double()[..., None] * (2 * math.pi / self.period.double())
        phase = angle * torch.arange(1, 4, device=angle.device)
        return torch.cat((phase.cos(), phase.sin()), dim=-1)

    @torch.no_grad()
    def fit(self, train, observed):
        """Only pass the normalized training prefix. Missing positions keep their indices."""
        y = torch.as_tensor(train, dtype=torch.float64, device=self.coef.device)
        valid = torch.as_tensor(observed, dtype=torch.bool, device=y.device)
        if y.ndim != 1 or y.shape != valid.shape:
            raise ValueError("Expected one training series and its observation mask")
        valid = valid & torch.isfinite(y) & (y >= 0)
        if valid.sum() < 7:
            raise ValueError("Insufficient observed training points")
        z = y[valid].log1p()
        a = self._basis(torch.where(valid)[0])
        # Fit an intercept by centering. The local level is reconstructed at prediction time.
        a = a - a.mean(0)
        if torch.linalg.matrix_rank(a) != 6:
            raise ValueError("Insufficient phase coverage")
        self.coef.copy_(torch.linalg.lstsq(a, z - z.mean(), driver="gels").solution)
        self.fitted.fill_(True)
        return self

    def forward(self, flow, seen, base, starts, leads, *, use_phase=True):
        if not self.fitted:
            raise RuntimeError("Fit or load the training harmonics before inference")
        x, b = flow.double(), base.double()
        h = torch.as_tensor(leads, device=x.device, dtype=torch.float64)
        t = torch.as_tensor(starts, device=x.device)
        if (x.ndim != 2 or x.size(1) < 2 or seen.shape != x.shape or t.shape != (len(x),)
                or h.ndim != 1 or not h.numel() or b.shape != (len(x), len(h))
                or not torch.isfinite(h).all() or (h <= 0).any()
                or not torch.isfinite(t).all() or (t != t.floor()).any()):
            raise ValueError("Check history, mask, first target indices, baseline and positive leads")
        length = x.size(1)
        j = torch.arange(length, dtype=torch.float64, device=x.device)
        residual = x.log1p()
        future = torch.zeros_like(b)
        if use_phase:
            # The only future input here is the requested index, never a measured value.
            residual = residual - self._basis(t[:, None] + j - length) @ self.coef.double()
            future = self._basis(t[:, None] + h - 1) @ self.coef.double()

        level = residual.mean(1, keepdim=True)
        omega = j[1:] * (math.pi / length)
        dct = torch.cos(torch.outer(j + .5, omega)) * math.sqrt(2. / length)
        c = (residual - level) @ dct
        # Extrapolate the seasonal phase and retain a smoother local level at longer leads.
        smooth = (1 + torch.outer(omega.square(), (4 * h).square())).reciprocal()
        local = level + (c * dct[-1]) @ smooth
        spectral = torch.expm1(local + future).clamp_min(0.)

        # Complement of the original LASC response. No trainable routing network.
        high = 1 - (1 + torch.outer(omega.square(), h)).reciprocal()
        power = c.square()
        share = (power @ high / power.sum(1, keepdim=True).clamp_min(1.e-12)).clamp(0., 1.)
        balance = (b + .005) / (b + spectral + .01)
        valid = (seen[:, -1:] > 0) & ((seen > 0).sum(1, keepdim=True) >= 2)
        weight = share * balance * valid
        pred = (1 - weight) * b + weight * spectral
        return dict(prediction=pred.to(base.dtype), baseline=base,
                    spectral_prediction=spectral.to(base.dtype), spectral_weight=weight.to(base.dtype),
                    fast_share=share.to(base.dtype), balance=balance.to(base.dtype), valid=valid)
