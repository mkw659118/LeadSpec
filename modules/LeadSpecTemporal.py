"""Time-only baselines using the frozen [B,L,C] training interface."""
from types import SimpleNamespace

from configs import LeadSpecBackbonesConfig as c
from configs.LeadSpecTemporalConfig import OPTIONS
from baselines.NLinear import Model as LinearCore


class NLinear(LinearCore):
    """The local LinearCore is a bare projection. Normalize by the history endpoint."""
    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        last = x_enc[:, -1:, :].detach()
        return super().forward(x_enc-last, None, None, None, mask) + last


def make_temporal(name, horizon):
    if name not in OPTIONS or horizon not in c.HORIZONS:
        raise ValueError((name, horizon))
    opts = SimpleNamespace(pred_len=horizon, **c.MODEL_CONFIG, **OPTIONS[name])
    if name == "NLinear":
        return NLinear(opts)
    if name == "PMDformer":
        from baselines.PMDformer import Model
        return Model(opts)
    if name == "HMformer":
        from baselines.HMformer import HMformer
        return HMformer(opts)
    raise ValueError(name)
