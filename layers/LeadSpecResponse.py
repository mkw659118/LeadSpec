"""Optional spectral ablations for LeadSpec-ARC. The released model is untouched."""
import math

import torch

from layers.LeadSpec import LeadSpecCalibration


def response(omega, q, c, family, fixed=False):
    """Return DCT multipliers for the background and the recent signal, in that order."""
    w = omega[:, None]
    def lowpass(scale):
        return (1. + (w * scale).square()).reciprocal()
    base = lowpass(c*q)
    raw = torch.ones_like(base)
    if family == "arc":
        recent = raw
    elif family == "sqrt":
        base, recent = lowpass(c*q.sqrt()), raw
    elif family in ("geometric", "harmonic", "arithmetic", "geo_local"):
        # Combine a query-specific lead with the common task span, in sample units.
        # For a dense forecast the last lead equals the forecast horizon.
        H = q.max()
        if family == "arithmetic":
            tau = (q+H)*.5
        elif family == "harmonic":
            tau = 2*q*H/(q+H)
        else:
            tau = (q*H).sqrt()
        base, recent = lowpass(c*tau), raw
        if family == "geo_local":
            recent = base+(1.-base)*lowpass((q-1.).clamp_min(0.).sqrt())
    elif family in ("local", "dual", "dual_sqrt"):
        # Keep the DC mode. Only attenuate the high-pass component of the
        # recent signal, leaving the background used for the level error intact.
        if family == "local":
            base = lowpass(c).expand_as(base)
        gap = (q-1.).clamp_min(0.)
        if family == "dual_sqrt":
            gap = gap.sqrt()
        recent = base + (1.-base) * lowpass(gap)
    else:
        raise ValueError("Unknown response " + family)
    if fixed:
        base, recent = (a.mean(1, keepdim=True).expand_as(a) for a in (base, recent))
    return base, recent


class TrialCalibration(LeadSpecCalibration):
    """Work with (background - TQD, filtered recent - background)."""
    def __init__(self, family, c, fixed=False, history=96):
        super().__init__(history, c)
        self.family, self.fixed = family, fixed

    def signals(self, flow, leads):
        q = self.grid(leads)
        a, b = response(self.omega, q, self.c, self.family, self.fixed)
        log = flow.to(self.omega).log1p()
        mu = log.mean(1, keepdim=True)
        def reconstruct(g):
            return (mu+(log-mu) @ (self.endpoint @ g)).expm1().clamp_min(0.)
        background = reconstruct(a)
        if self.family in ("arc", "sqrt", "geometric", "harmonic", "arithmetic"):
            latest = flow[:, -1:].to(log).expand_as(background)
        else:
            latest = reconstruct(b)
        return background, latest

    @staticmethod
    def pair(seen, baseline, background, recent):
        ok = (seen[:, -1:] > 0) & ((seen > 0).sum(1, keepdim=True) >= 2)
        pair = torch.stack((background-baseline, recent-background), dim=-1)
        return pair.masked_fill(~ok.unsqueeze(-1), 0.)

    def forward(self, flow, seen, base, leads):
        q = self.grid(leads)
        u = self.pair(seen, base, *self.signals(flow, q))
        w = self.coef[0]+self.coef[1]/q[:, None]
        return (base+(u*w).sum(-1)).clamp_min(0.).to(base.dtype)

