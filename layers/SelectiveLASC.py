"""Selective LASC. Real and flat responses share the same per-band L2 energy."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class SelectiveLASC(nn.Module):
    """Six fitted coefficients with 8 (aligned) or 16 (gain/dual) decision states."""

    def __init__(self, rule="dual"):
        super().__init__()
        if rule not in ("dual", "gain", "aligned"):
            raise ValueError("Gate rule must be dual, gain or aligned")
        self.rule = rule
        self.register_buffer("readout", torch.zeros(6, dtype=torch.float64))
        self.register_buffer("gain", torch.zeros(2, 16, dtype=torch.float64))
        self.register_buffer("fitted", torch.tensor(False))

    @staticmethod
    def bands(flow: Tensor, q: Tensor, interval: float):
        """Return DCT detail, true and energy-matched flat transfer functions, endpoint basis."""
        n = flow.size(-1)
        x = flow.double()
        grid = torch.arange(n, device=x.device, dtype=x.dtype)
        omega = math.pi * grid[1:] / n
        dct = math.sqrt(2. / n) * torch.cos(torch.outer(grid + .5, omega))
        detail = (x - x.mean(1, keepdim=True)) @ dct
        slow = 1. / (1. + q.double()[:, None] * (omega / interval).square())
        weight = torch.stack((slow, 1. - slow), dim=1)  # [H,2,L-1]
        power = detail.square()
        energy = (power @ weight.flatten(0, 1).square().T).reshape(len(x), len(q), 2)
        total = power.sum(-1)[:, None, None]
        flat = (energy / total.clamp_min(1e-30)).sqrt()
        return detail, weight, flat, dct[-1]

    def features(self, flow, base, q, interval=1.):
        detail, weight, flat, endpoint = self.bands(flow, q, interval)
        signed = detail * endpoint
        observed = (signed @ weight.flatten(0, 1).T).reshape(len(flow), len(q), 2)
        control = signed.sum(-1)[:, None, None] * flat
        lead = q.double().clamp_min(1.)
        anchor = 1. - lead.reciprocal()
        position = 2. * lead.log() / math.log(20.) - 1.
        level = (base.double() - 1.) / (base.double() + 1.)

        def expand(signal):
            u = signal * anchor[None, :, None]
            return torch.cat((u, u * position[None, :, None], u * level[..., None]), -1)

        return expand(observed), expand(control)

    @staticmethod
    def bounded(features, base, beta):
        limit = .15 * (base.double() + .1)
        return limit * ((features @ beta) / limit).tanh()

    def states(self, flow, q, proposed, flat, interval=1.):
        # Direction, distance, response relative to the equal-energy control, local level.
        width = max(1, math.ceil(12. / interval))
        elevated = flow[:, -1:] >= flow[:, -width:].double().mean(1, keepdim=True)
        stronger = proposed.sign() * flat < proposed.abs()
        if self.rule == "aligned":
            stronger = torch.zeros_like(stronger)
        return (8 * (proposed > 0).long() + 4 * (q >= 8).long()
                + 2 * stronger.long() + elevated.long())

    def forward(self, flow, seen, base, q, interval=1.):
        real, control = self.features(flow, base, q, interval)
        candidate = self.bounded(real, base, self.readout)
        flat = self.bounded(control, base, self.readout)
        state = self.states(flow, q, candidate, flat, interval)
        supported = (seen[:, -1:] > 0) & (seen.sum(1, keepdim=True) >= 2) & (q > 1)
        supported = supported & (candidate.abs() > 1e-10)
        time_gate = supported & (self.gain[0, state] > 0)
        gate = time_gate & (self.gain[1, state] > 0) if self.rule == "dual" else time_gate
        candidate = candidate.to(base.dtype)
        return dict(baseline=base, proposed=candidate, flat=flat.to(base.dtype), state=state,
                    gate=gate, correction=candidate * gate,
                    time_gate=time_gate)
