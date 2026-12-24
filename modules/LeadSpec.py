"""LeadSpec: a temporal query decoder followed by lead-time-aware calibration."""
import torch
from torch import nn

from configs.LeadSpecConfig import DEFAULTS
from layers.LeadSpec import LeadSpecCalibration
from layers.TemporalQueryDecoder import TemporalQueryDecoder


class LeadSpec(nn.Module):
    """Predict [batch, horizon] from normalized flow, observation mask and lead times.

    TQD uses the original float32 inputs. The spectral residual is added in
    float64 before the caller restores the data scale, as in the paper runs.
    """

    def __init__(self, config=DEFAULTS, *, tqd=None):
        super().__init__()
        self.tqd = TemporalQueryDecoder(config.hidden_size) if tqd is None else tqd
        self.calibration = LeadSpecCalibration(config.history, config.c)

    @torch.no_grad()
    def set_coefficients(self, values):
        weights = torch.as_tensor(values, dtype=self.calibration.coef.dtype,
                                  device=self.calibration.coef.device)
        if weights.shape not in ((4,), (2, 2)) or not torch.isfinite(weights).all():
            raise ValueError("Expected four finite coefficients in a1, a2, b1, b2 order")
        self.calibration.coef.copy_(weights.reshape(2, 2))
        return self

    def forward(self, flow, seen, leads, *, return_base=False):
        q = self.calibration.grid(leads).to(flow)
        base = self.tqd(flow, seen, q)[0].double()
        prediction = self.calibration(flow, seen, base, q)
        return (prediction, base) if return_base else prediction
