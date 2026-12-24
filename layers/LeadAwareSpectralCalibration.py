"""Lead-aware spectral calibration of a single OD flow's temporal baseline."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class LeadAwareSpectralCalibration(nn.Module):
    """Estimate a bounded adjustment from fast and slow historical fluctuations."""

    def __init__(self, hidden_size: int, ablation: str = "none"):
        super().__init__()
        self.ablation = ablation
        self.window = nn.Linear(hidden_size, 3)
        nn.init.normal_(self.window.weight, std=0.01)
        nn.init.zeros_(self.window.bias)
        self.register_buffer("centers", torch.tensor([3., 10., 32.]))
        self.band = nn.Parameter(torch.zeros(3))
        self.coef = nn.Parameter(torch.zeros(4, 6))
        self.window.weight.requires_grad_(ablation not in {"fixed", "global", "time"})
        self.window.bias.requires_grad_(ablation not in {"fixed", "time"})
        self.band.requires_grad_(ablation not in {"fixedband", "spread", "time"})
        self.coef.requires_grad_(ablation != "time")

    def _tapers(self, hidden: Tensor, seen: Tensor, interval: float) -> tuple[Tensor, Tensor]:
        """History alone controls the three decay scales, shared across all leads."""
        if self.ablation == "fixed":
            tau = self.centers.expand(len(hidden), -1)
        else:
            change = self.window.bias if self.ablation == "global" else self.window(hidden)
            tau = (self.centers * torch.exp(math.log(2) * change.tanh())).expand(len(hidden), -1)
        age = torch.arange(seen.size(1) - 1, -1, -1, device=seen.device, dtype=seen.dtype) * interval
        scores = (-age / tau[:, :, None]).masked_fill(seen[:, None] == 0, -torch.inf)
        available = seen.any(dim=1)[:, None, None]
        # An OD may have no observations in a particular window.
        mass = torch.where(available, scores, 0.0).softmax(-1) * available
        return tau, mass

    def _energy(self, flow: Tensor, mass: Tensor, q: Tensor, interval: float) -> Tensor:
        """Read three pairs of fast and slow band strengths for each requested lead."""
        z = (flow + 0.2).log()[:, None]
        centered = z - (mass * z).sum(-1, keepdim=True)
        if self.ablation == "spread":
            rms = ((mass * centered.square()).sum(-1) + 1e-8).sqrt()
            mad = (mass * centered.abs()).sum(-1)
            return torch.stack((rms, mad), -1).flatten(1)[:, None].expand(-1, len(q), -1)

        # Non-DC DCT-II on actual samples. No interpolation of spectral input.
        n = flow.size(-1)
        j = torch.arange(n, device=flow.device, dtype=flow.dtype)
        k = j[1:]
        dct = math.sqrt(2 / n) * torch.cos((math.pi / n) * torch.outer(j + 0.5, k))
        power = ((mass.clamp_min(1e-30).sqrt() * centered) @ dct).square()
        log_frequency = (math.pi * k / (n * interval)).log()
        a, b, c = self.band.unbind()
        slow = (c - 2 * a.tanh().exp() * log_frequency - b.tanh().exp() * q.log()[:, None]).sigmoid()
        weights = torch.stack((1 - slow, slow), -1).permute(1, 0, 2).flatten(1)
        rms = (power @ weights + 1e-8).sqrt().reshape(-1, 3, len(q), 2)
        return rms.transpose(1, 2).reshape(-1, len(q), 6)

    def forward(self, flow: Tensor, seen: Tensor, hidden: Tensor, base: Tensor,
                q: Tensor, interval: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
        """Return correction [N,H], time constants [N,3] and effective sample counts [N,3]."""
        tau, mass = self._tapers(hidden, seen, interval)
        energy = self._energy(flow, mass, q, interval)

        # In training-interval units, q <= 1 leaves the temporal estimate untouched.
        u = base + 0.1
        anchor = (1 - q.reciprocal()).clamp_min(0)
        position = q.log() / math.log(20) - 0.5
        scores = energy @ self.coef.T
        raw = anchor * u.sqrt() * (scores[:, :, 0] + u * scores[:, :, 1]
                                    + position * (scores[:, :, 2] + u * scores[:, :, 3]))
        limit = 0.15 * u
        correction = limit * (raw / limit).tanh()
        effective = torch.where(mass.any(-1), 1 / mass.square().sum(-1).clamp_min(1e-12), 0.0)
        return correction, tau, effective
