"""Research variants loaded with a shared frozen TQD and small JSON calibration records."""
import torch

from configs.LeadSpecConfig import DEFAULTS
from layers.CalibrationStudy import StudyCalibration
from modules.LeadSpec import LeadSpec


class CalibratedLeadSpec(LeadSpec):
    def __init__(self, variant, horizon, *, tqd=None, config=DEFAULTS):
        super().__init__(config, tqd=tqd)
        self.tqd.requires_grad_(False).eval()
        self.calibration = StudyCalibration(variant, horizon, config)

    @classmethod
    @torch.no_grad()
    def from_job(cls, job, variant, *, tqd):
        model = cls(variant, job["horizon"], tqd=tqd)
        if variant == "incr":
            rho = torch.as_tensor(job["rho"]["dynamic"], dtype=torch.float64)
            if rho.shape != model.calibration.rho.shape or not torch.isfinite(rho).all():
                raise ValueError("Missing or invalid projection coefficients")
            model.calibration.rho.copy_(rho)
        return model.set_coefficients(job["weights"][variant]).eval()
