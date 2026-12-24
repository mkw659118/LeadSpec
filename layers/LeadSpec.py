"""Lead-time-aware spectral calibration for a supplied time-domain forecast."""
import math

import torch
from torch import nn

from configs.LeadSpecConfig import DEFAULTS


class LeadSpecCalibration(nn.Module):
    """DCT endpoint and two residuals. Rows of coef are (a1, a2) and (b1, b2).

    Inputs use the training mean as scale. Only c and coef are persistent, so
    the original calibration state dictionaries can be loaded with strict=True.
    """

    def __init__(self, history=DEFAULTS.history, c=DEFAULTS.c):
        super().__init__()
        if history < 2 or int(history) != history or not math.isfinite(c) or c <= 0:
            raise ValueError("Positive response scale and at least two samples required")
        j = torch.arange(history, dtype=torch.float64)
        omega = j[1:] * (math.pi / history)
        dct = torch.outer(j + .5, omega).cos() * math.sqrt(2. / history)
        self.register_buffer("omega", omega, persistent=False)
        self.register_buffer("endpoint", dct * dct[-1], persistent=False)
        self.register_buffer("coef", torch.zeros(2, 2, dtype=j.dtype))
        self.register_buffer("c", torch.tensor(float(c), dtype=j.dtype))

    def grid(self, leads):
        q = torch.as_tensor(leads, device=self.omega.device, dtype=self.omega.dtype)
        if q.ndim != 1 or not len(q) or not torch.isfinite(q).all() or (q <= 0).any():
            raise ValueError("Leads must be a vector of positive finite numbers")
        return q

    def smooth(self, flow, leads, fixed=False):
        """Compute the filtered log endpoint directly, without an inverse DCT of all L samples."""
        if flow.ndim != 2 or flow.size(1) != len(self.endpoint):
            raise ValueError("Unexpected history dimension")
        q = self.grid(leads)
        response = (1 + torch.outer(self.omega, self.c * q).square()).reciprocal()
        if fixed:
            response = response.mean(dim=1, keepdim=True).expand_as(response)
        x = flow.to(self.omega).log1p()
        mu = x.mean(1, keepdim=True)
        return (mu + (x - mu) @ (self.endpoint @ response)).expm1().clamp_min(0.)

    @staticmethod
    def features(flow, seen, base, slow):
        if flow.shape != seen.shape or base.shape != slow.shape or len(base) != len(flow):
            raise ValueError("Inconsistent history, mask or forecast shapes")
        valid = (seen[:, -1:] > 0) & ((seen > 0).sum(1, keepdim=True) >= 2)
        residuals = torch.stack((slow - base, flow[:, -1:] - slow), dim=-1)
        return residuals.masked_fill(~valid.unsqueeze(-1), 0.)

    def forward(self, flow, seen, base, leads):
        q = self.grid(leads)
        z = self.features(flow, seen, base, self.smooth(flow, q))
        weights = self.coef[0] + self.coef[1] / q[:, None]
        return (base + (z * weights).sum(-1)).clamp_min(0.).to(base.dtype)
