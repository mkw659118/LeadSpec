"""One continuous spectral correction for the shared single-OD time decoder."""

from __future__ import annotations

import math

import torch
from torch import nn


class ContinuousLASC(nn.Module):
    """Share one DCT across lead-conditioned signed features and a squared lag correlation."""

    def __init__(self, training_horizon):
        super().__init__()
        self.log_span = math.log(max(2, training_horizon))
        # Two training objectives on the same six features. No per-lead or state parameters.
        self.register_buffer("coef", torch.zeros(6, 2, dtype=torch.float64))
        self.register_buffer("fitted", torch.tensor(False))

    def response(self, flow, base, q, interval=1.):
        """Return [N,H,6] signed features and [N,H] squared lag correlations."""
        x, base, q = flow.double(), base.double(), q.double()
        n = x.shape[1]
        grid = torch.arange(n, device=x.device, dtype=x.dtype)
        angles = (math.pi / n) * grid[1:]
        dct = math.sqrt(2. / n) * torch.cos(torch.outer(grid + .5, angles))
        detail = (x - x.mean(dim=1, keepdim=True)) @ dct
        power = detail.square()
        omega = angles / interval

        # The normalized cosine moment is the lag correlation on the DCT even extension.
        # Squaring measures strength, so a reliable sign reversal also carries information.
        norm = power.sum(1, keepdim=True).clamp_min(1.e-24)
        rho = (power @ torch.cos(torch.outer(q, omega)).T) / norm
        weight = rho.clamp(-1., 1.).square()

        slow_filter = 1. / (1. + torch.outer(q, omega.square()))
        signed = detail * dct[-1]
        low = signed @ slow_filter.T
        total = signed.sum(1, keepdim=True)
        response = torch.stack((low, total - low), dim=-1)
        # A bounded mismatch between the most recent level and the proposed future level.
        # No temporal differencing, input states or hand-chosen horizon boundaries.
        mismatch = (x[:, -1:] - base) / (x[:, -1:] + base + .01)
        distance = 2. * q.log() / self.log_span - 1.
        modulation = torch.stack((torch.ones_like(base), distance.expand_as(base), mismatch), dim=-1)
        features = (modulation[..., None] * response[:, :, None, :]).flatten(2)
        return features, weight

    def forward(self, flow, seen, base, q, interval=1.):
        features, weight = self.response(flow, base, q, interval)
        limit = .15 * (base.double() + .1)
        calibrated = limit[..., None] * torch.tanh((features @ self.coef) / limit[..., None])
        point, aligned = calibrated.unbind(-1)
        # Avoid treating an imputed endpoint as a new observation.
        available = (seen[:, -1:] > 0) & (seen.sum(1, keepdim=True) >= 2)
        point, aligned = point * available, aligned * available
        correction = point + weight * (aligned - point)
        return dict(baseline=base, correction=correction.to(base.dtype),
                    spectral_weight=weight.to(base.dtype),
                    point_adjustment=point.to(base.dtype), aligned_adjustment=aligned.to(base.dtype))
