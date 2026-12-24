"""Five endpoint filters sharing LeadSpec's two residuals and four coefficients."""
import math

import torch

from configs.LeadSpecConfig import DEFAULTS
from layers.LeadSpec import LeadSpecCalibration
from layers.SASC import SASCCalibration

KINDS = ("centered", "sqrt_lead", "leave_last", "log_variance", "energy")


class SpectralFilter(SASCCalibration):
    """Vary only the smoothed level S. All additional statistics use the input window."""

    def __init__(self, kind, history=DEFAULTS.history, c=DEFAULTS.c):
        if kind not in KINDS:
            raise ValueError("Unknown filter: " + str(kind))
        super().__init__(history, c, beta=1.)
        self.kind = kind
        if kind == "energy":
            t = torch.arange(history, dtype=self.omega.dtype) + .5
            basis = torch.outer(t, self.omega).cos() * math.sqrt(2. / history)
            self.register_buffer("basis", basis, persistent=False)

    def smooth(self, flow, leads, fixed=False):
        if flow.ndim != 2 or flow.size(1) != len(self.endpoint):
            raise ValueError("Unexpected history dimension")
        q = self.grid(leads)
        if self.kind == "sqrt_lead":
            return LeadSpecCalibration.smooth(self, flow, q.sqrt(), fixed)

        x = flow.to(self.omega).log1p()
        mu = x.mean(1, keepdim=True)
        freq = self.c * self.omega
        if self.kind == "centered":
            # Retain the geometric mean scale c while redistributing it across bins.
            r = self.stability(x)
            freq = freq * (r.mean(1, keepdim=True) - r).exp()
        elif self.kind == "energy":
            power = ((x - mu) @ self.basis).square()
            persistence = (power @ self.omega.cos()) / (power.sum(1) + 1e-8)
            q = q.pow(1. - .5 * persistence[:, None, None])

        gain = (1 + (freq.unsqueeze(-1) * q).square()).reciprocal()
        if fixed:
            gain = gain.mean(-1, keepdim=True).expand_as(gain)
        if gain.ndim == 3:
            signed = (x - mu) @ self.endpoint
            level = mu + torch.bmm(signed.unsqueeze(1), gain).squeeze(1)
        else:
            kernel = 1. / x.shape[1] + self.endpoint @ gain
            if self.kind == "leave_last":
                # Remove the last value, including its DC contribution.
                weights = kernel[:-1]
                level = x[:, :-1] @ (weights / weights.sum(0, keepdim=True))
            else:
                mean = x @ kernel
                variance = (x.square() @ kernel - mean.square()).clamp_min(0.)
                level = mean + .5 * variance
        return level.expm1().clamp_min(0.)
