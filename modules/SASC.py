"""SASC is LeadSpec with a stability-dependent spectral response."""
from configs.SASCConfig import DEFAULTS
from layers.SASC import SASCCalibration
from modules.LeadSpec import LeadSpec


class SASC(LeadSpec):
    def __init__(self, config=DEFAULTS, *, tqd=None):
        super().__init__(config, tqd=tqd)
        self.calibration = SASCCalibration(config.history, config.c, config.beta)
