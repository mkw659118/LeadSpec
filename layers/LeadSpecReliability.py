"""Experimental calibration only. The published configuration and LeadSpec class stay unchanged."""
import math
import torch
from layers.LeadSpec import LeadSpecCalibration


class ReliabilityCalibration(LeadSpecCalibration):
    """Use the rejected spectrum to scale the existing two-residual correction."""

    def __init__(self, history=96, c=4.):
        super().__init__(history, c)
        t = torch.arange(history, dtype=self.omega.dtype) + .5
        basis = torch.outer(t, self.omega).cos() * math.sqrt(2./history)
        self.register_buffer("basis", basis, persistent=False)

    def confidence(self, flow, leads, slow):
        q = self.grid(leads)
        u = flow.to(self.omega).log1p()
        spectrum = (u-u.mean(1, keepdim=True)) @ self.basis
        gain = (1 + torch.outer(self.omega, self.c*q).square()).reciprocal()
        # Parseval: mean squared residual in the log history, one scale per lead.
        variance = (spectrum.square() @ (1-gain).square()) / u.shape[1]
        departure = u[:, -1:] - slow.log1p()
        return torch.sqrt((variance+1e-12)/(variance+departure.square()+1e-12))

    def forward(self, flow, seen, base, leads):
        q = self.grid(leads)
        slow = self.smooth(flow, q)
        reliability = self.confidence(flow, q, slow)
        z = self.features(flow, seen, base, slow)
        weights = self.coef[0] + self.coef[1] / q[:, None]
        return (base + reliability * (z*weights).sum(-1)).clamp_min(0.).to(base.dtype)
