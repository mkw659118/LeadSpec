"""Stability-aware response on LeadSpec's DCT grid."""
import math

import torch

from configs.SASCConfig import DEFAULTS
from layers.LeadSpec import LeadSpecCalibration


class SASCCalibration(LeadSpecCalibration):
    """Change only the endpoint filter. Inherit the masks, residuals and readout."""

    def __init__(self, history=DEFAULTS.history, c=DEFAULTS.c, beta=DEFAULTS.beta):
        super().__init__(history, c)
        if history < 6 or not math.isfinite(beta) or beta < 0:
            raise ValueError("SASC requires L >= 6 and finite beta >= 0")
        self.register_buffer("beta", self.c.new_tensor(float(beta)))
        # Four overlapping half-windows, including both edges. Zero padding after
        # local demeaning is implicit in the truncated full-length DCT basis.
        length = history // 2
        starts = torch.linspace(0, history - length, 4).round().long()
        j = torch.arange(length)
        self.register_buffer("locations", starts[:, None] + j, persistent=False)
        basis = torch.outer(j.double() + .5, self.omega).cos() * math.sqrt(2. / history)
        self.register_buffer("local_basis", basis, persistent=False)

    def stability(self, log_flow):
        """Amplitude mean / (mean + population std + epsilon), [batch, L-1]."""
        parts = log_flow.to(self.omega)[:, self.locations]
        amp = ((parts - parts.mean(-1, keepdim=True)) @ self.local_basis).abs()
        mu = amp.mean(1)
        return mu / (mu + amp.std(1, unbiased=False) + 1e-8)

    def smooth(self, flow, leads, fixed=False):
        if flow.ndim != 2 or flow.size(1) != len(self.endpoint):
            raise ValueError("Unexpected history dimension")
        q = self.grid(leads)
        x = flow.to(self.omega).log1p()
        mu = x.mean(1, keepdim=True)
        scaled = self.c * self.omega / (1 + self.beta * self.stability(x))
        gain = (1 + (scaled.unsqueeze(-1) * q).square()).reciprocal()
        if fixed:
            gain = gain.mean(2, keepdim=True).expand_as(gain)
        signed = (x - mu) @ self.endpoint
        log_endpoint = mu + torch.bmm(signed.unsqueeze(1), gain).squeeze(1)
        return log_endpoint.expm1().clamp_min(0.)
