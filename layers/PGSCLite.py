"""Two fitted scalars for spectral correction of a frozen temporal forecast."""
import math

import torch
from torch import nn


class PGSCLite(nn.Module):
    """Precompute the last sample of the DCT smoother for any requested leads."""

    def __init__(self, history, leads):
        super().__init__()
        h = torch.as_tensor(leads, dtype=torch.float64)
        if history < 2 or h.ndim != 1 or not h.numel() or not torch.isfinite(h).all() or (h <= 0).any():
            raise ValueError("Expected a history of at least two samples and positive leads")
        j = torch.arange(history, device=h.device, dtype=h.dtype)
        omega = j[1:] * (math.pi/history)
        basis = ((j+.5)[:, None]*omega).cos() * math.sqrt(2./history)
        response = (1 + torch.outer(omega, 4*h).square()).reciprocal()
        # DC + AC basis times the last inverse-DCT row. No learned filter table.
        kernel = 1./history + (basis*basis[-1]) @ response
        self.register_buffer("kernel", kernel, persistent=False)
        self.register_buffer("decay", h.square().reciprocal(), persistent=False)
        self.register_buffer("coef", h.new_zeros(2))

    def features(self, flow, seen, base):
        if (flow.ndim != 2 or flow.shape != seen.shape or flow.shape[1] != self.kernel.shape[0]
                or base.shape != (len(flow),len(self.decay))):
            raise ValueError("Inconsistent history, observation mask or TQD prediction shape")
        z = flow.to(self.kernel).log1p()
        smooth = (z @ self.kernel).clamp_min(0)
        gap = smooth.expm1() - base
        local = (z[:, -1:]-smooth)*self.decay
        valid = (seen[:, -1:] > 0) & ((seen > 0).sum(1, keepdim=True) >= 2)
        return torch.stack((gap,local),-1).masked_fill(~valid.unsqueeze(-1),0.)

    def forward(self, flow, seen, base):
        correction = self.features(flow,seen,base) @ self.coef
        return (base + correction).clamp_min(0).to(base.dtype)
