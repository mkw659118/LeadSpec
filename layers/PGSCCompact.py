"""One spectral correction per requested lead, without PGSC's consensus gate."""
import math

import torch
from torch import nn

from layers.LASCFusion import LASCFusion


class PGSCCompact(nn.Module):
    """Six calibration coefficients by default. Optional share term for the 9-coefficient control."""

    def __init__(self, period, history=96, with_share=False):
        super().__init__()
        self.season = LASCFusion(period)
        self.register_buffer("coef", torch.zeros(3 if with_share else 2, 3, dtype=torch.float64))
        if history < 2:
            raise ValueError("Expected at least two history samples")
        j = torch.arange(history, dtype=torch.float64)
        omega = j[1:] * (math.pi/history)
        self.register_buffer("j", j, persistent=False)
        self.register_buffer("omega", omega, persistent=False)
        self.register_buffer("basis", torch.outer(j+.5,omega).cos()*math.sqrt(2./history),persistent=False)

    def bands(self, flow, seen, base, starts, leads):
        """Return the three original spectral cues and, only for the control, a power ratio."""
        x = flow.to(self.j)
        h = torch.as_tensor(leads, dtype=x.dtype, device=x.device)
        i = torch.as_tensor(starts, device=x.device)
        if (not self.season.fitted or x.ndim!=2 or x.size(1)!=len(self.j) or seen.shape!=x.shape
                or h.ndim!=1 or not h.numel() or not torch.isfinite(h).all() or (h<=0).any()
                or base.shape!=(len(x),len(h)) or i.shape!=(len(x),)):
            raise ValueError("Check fitted season, window dimensions and positive leads")
        past = self.season._basis(i[:,None]+self.j-len(self.j)) @ self.season.coef
        future = self.season._basis(i[:,None]+h-1) @ self.season.coef
        r = x.log1p()-past
        level = r.mean(1,keepdim=True)
        spectrum = (r-level) @ self.basis
        smooth = (1+torch.outer(self.omega,4*h).square()).reciprocal()
        slow = (level+(spectrum*self.basis[-1])@smooth+future).expm1().clamp_min(0.)
        power = spectrum.square()
        removed = power @ (1-smooth)
        rms = (removed/len(self.j)).clamp_min(0.).sqrt()
        cues = torch.stack((slow-base,x[:,-1:]-slow,rms),dim=-1)
        valid = (seen[:,-1:]>0) & ((seen>0).sum(1,keepdim=True)>=2)
        cues = cues.masked_fill(~valid.unsqueeze(-1),0.)
        ratio = removed/power.sum(1,keepdim=True).clamp_min(1.e-12) if len(self.coef)==3 else None
        return cues,h,ratio

    def forward(self, flow, seen, base, starts, leads):
        cues,h,ratio = self.bands(flow,seen,base,starts,leads)
        weight = self.coef[0]+self.coef[1]/h[:,None]
        if ratio is not None:
            weight = weight+(ratio-.5).unsqueeze(-1)*self.coef[2]
        return (base+(cues*weight).sum(-1)).clamp_min(0.).to(base.dtype)
