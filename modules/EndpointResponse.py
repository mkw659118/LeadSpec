"""Deploy a held-out endpoint filter with the original LeadSpec decoder and readout."""
from layers.EndpointResponse import EndpointResponse
from modules.LeadSpec import LeadSpec


class EndpointForecast(LeadSpec):
    def __init__(self, law="cumulative", c=4., *, tqd=None):
        super().__init__(tqd=tqd)
        self.calibration = EndpointResponse(law, c)

    @classmethod
    def from_study(cls, checkpoint, job, law="cumulative", c=4.):
        """Use a study checkpoint and its corresponding job from mechanism/fit.json."""
        model = cls(law, c)
        model.tqd.load_state_dict(checkpoint["tqd"])
        return model.set_coefficients(job["weights"][f"{law}_c{c:g}"]).eval()
