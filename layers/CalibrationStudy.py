"""Alternative readouts for LeadSpec. The temporal model and DCT response are inherited."""
import torch

from configs.LeadSpecConfig import DEFAULTS
from layers.LeadSpec import LeadSpecCalibration


class StudyCalibration(LeadSpecCalibration):
    """D=x_last-T, R=S-T. Two stage readout or residualized spectral innovation."""

    def __init__(self, variant, horizon, config=DEFAULTS):
        super().__init__(config.history, config.c)
        if variant not in ("hier", "incr") or int(horizon) != horizon or horizon < 1:
            raise ValueError("Expected hier or incr and an integer horizon")
        self.variant = variant
        self.register_buffer("rho", self.omega.new_zeros(int(horizon) if variant == "incr" else 0))

    def forward(self, flow, seen, base, leads):
        q = self.grid(leads)
        r, local = self.features(flow, seen, base, self.smooth(flow, q)).unbind(-1)
        d = r + local
        u, v = (self.coef[0] + self.coef[1] / q[:, None]).unbind(-1)
        if self.variant == "hier":
            correction = u * d
            remainder = r - correction
        else:
            if (q != q.long()).any() or (q > len(self.rho)).any():
                raise ValueError("Increment calibration requires a fitted lead index")
            correction = u * d
            remainder = r - self.rho[q.long()-1] * d
        return (base + correction + v * remainder).clamp_min(0.).to(base.dtype)
