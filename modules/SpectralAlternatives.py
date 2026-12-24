"""Inference with frozen TQD and an alternative frequency filter."""
from configs.LeadSpecConfig import DEFAULTS
from layers.SpectralAlternatives import SpectralFilter
from modules.LeadSpec import LeadSpec


class SpectralAlternative(LeadSpec):
    def __init__(self, kind, c=DEFAULTS.c, *, tqd=None):
        super().__init__(tqd=tqd)
        self.calibration = SpectralFilter(kind, DEFAULTS.history, c)

    @classmethod
    def from_checkpoint(cls, checkpoint, kind, c):
        """Use one saved readout from a study checkpoint loaded on CPU."""
        key = f"{kind}_c{c:g}"
        model = cls(kind, c)
        model.tqd.load_state_dict(checkpoint["tqd"])
        return model.set_coefficients(checkpoint["weights"][key]).eval()
