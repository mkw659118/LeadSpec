"""Frozen LeadSpec with an experimental readout loaded from a weight-study fit record."""
from configs.LeadSpecConfig import DEFAULTS
from configs.LeadWeightConfig import MODELS, SHAPES
from layers.LeadWeight import LeadWeightCalibration
from modules.LeadSpec import LeadSpec


class LeadWeight(LeadSpec):
    def __init__(self, name, horizon, *, tqd=None, config=DEFAULTS):
        super().__init__(config,tqd=tqd)
        if name in MODELS:
            bg,loc,_ = MODELS[name]
        elif name in SHAPES:
            bg,loc = SHAPES[name]
        else:
            raise ValueError("Unrecognized weight experiment")
        self.tqd.requires_grad_(False).eval()
        self.calibration = LeadWeightCalibration(horizon,bg,loc,config)

    @classmethod
    def from_job(cls,job,name,*,tqd):
        return cls(name,job["horizon"],tqd=tqd).set_coefficients(job["weights"][name]).eval()
