"""Prediction-gain-aware spectral calibration, downstream of a frozen TQD."""
import math

import torch
from torch import nn

from layers.LASCFusion import LASCFusion


class PGSC(nn.Module):
    """Three small linear gain estimates and one agreement gate. No horizon table."""

    def __init__(self, period, folds=3):
        super().__init__()
        # Reuse the six training-only seasonal coefficients and the original time grid.
        self.season = LASCFusion(period)
        self.register_buffer("readout", torch.zeros(folds, 9, dtype=torch.float64))
        self.register_buffer("strength", torch.ones((), dtype=torch.float64))

    def features(self, flow, seen, base, starts, leads):
        """Use only the history and the request. The same transformation applies to every h."""
        x = flow.double()
        h = torch.as_tensor(leads, dtype=x.dtype, device=x.device)
        index = torch.as_tensor(starts, device=x.device)
        if (not self.season.fitted or x.ndim != 2 or seen.shape != x.shape or x.shape[1] < 2 or
                h.ndim != 1 or not h.numel() or not torch.isfinite(h).all() or (h <= 0).any() or
                base.shape != (len(x), len(h)) or index.shape != (len(x),)):
            raise ValueError("Check fitted season, history, indices and positive leads")
        length = x.shape[1]
        j = torch.arange(length, dtype=x.dtype, device=x.device)
        signal = x.log1p() - self.season._basis(index[:, None]+j-length) @ self.season.coef
        future = self.season._basis(index[:, None]+h-1) @ self.season.coef
        omega = j[1:] * (math.pi / length)
        dct = torch.outer(j+.5, omega).cos() * math.sqrt(2./length)
        level = signal.mean(1, keepdim=True)
        coef = (signal-level) @ dct
        response = (1 + torch.outer(omega, 4*h).square()).reciprocal()
        slow = (level + (coef*dct[-1]) @ response + future).expm1().clamp_min(0)
        power = coef.square()
        removed = power @ (1-response)
        rms = (removed/length).clamp_min(0.).sqrt()
        share = removed / power.sum(1, keepdim=True).clamp_min(1.e-12)
        # Three signed/scale cues; only their incremental value over TQD is fitted.
        bands = torch.stack((slow-base, x[:, -1:]-slow, rms), dim=-1)
        context = torch.stack((torch.ones_like(share), h.reciprocal().expand_as(share), share-.5), -1)
        z = (context.unsqueeze(-1)*bands.unsqueeze(-2)).flatten(-2)
        valid = ((seen[:, -1:] > 0) & ((seen > 0).sum(1, keepdim=True) >= 2))
        return z.masked_fill(~valid.unsqueeze(-1), 0.)

    def calibrate(self, base, features):
        # The proposal is large only when several historical fits support it.
        changes = features @ self.readout.T
        delta = changes.mean(-1)
        agreement = (delta.square()/(changes.square().mean(-1)+1.e-8)).clamp(0., 1.)
        gate = self.strength*agreement
        prediction = (base+gate*delta).clamp_min(0.)
        return dict(prediction=prediction.to(base.dtype), gate=gate, delta=delta)

    def forward(self, flow, seen, base, starts, leads):
        return self.calibrate(base, self.features(flow, seen, base, starts, leads))
