"""Small prediction gate for frozen TQD and the spectral arm of LASC."""
import math

import torch
from torch import nn


class LASCGate(nn.Module):
    """Predict two independent sigmoid gains for each window and lead.

    Input tensors are [batch, leads], except for the shared vector of positive
    lead queries and an optional [batch, 1] validity flag. The softmax option
    is a matched training control only.
    """

    def __init__(self, *, softmax_control=False):
        super().__init__()
        self.softmax_control = softmax_control
        self.net = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))
        # An energy-aware starting point. The two rows are untied after initialization.
        with torch.no_grad():
            self.net[0].weight[:3].copy_(torch.eye(3))
            self.net[0].bias.zero_()
            self.net[2].weight.copy_(torch.tensor([[-1.25, -1., 0., 0.], [1.25, 1., 0., 0.]]))
            self.net[2].bias.copy_(torch.tensor([1.2, -1.2]))

    @staticmethod
    def features(temporal, spectral, fast_share, leads):
        h = torch.as_tensor(leads, device=temporal.device, dtype=temporal.dtype)
        if (temporal.ndim != 2 or spectral.shape != temporal.shape or fast_share.shape != temporal.shape
                or h.shape != (temporal.shape[1],) or not h.numel()
                or not torch.isfinite(h).all() or (h <= 0).any()):
            raise ValueError("Expected two forecasts, energy shares and matching positive leads")
        relative_gap = (temporal - spectral) / (temporal + spectral + .01)
        # Use the training grid as scale even when requested leads are sparse or reordered.
        distance = (2 * h.log() / math.log(20.) - 1).expand_as(temporal)
        return torch.stack((2 * fast_share - 1, relative_gap, distance), dim=-1)

    def gains(self, features):
        logits = self.net(features.to(self.net[0].weight.dtype))
        if self.softmax_control:
            # Equal predictions at initialization for both experiments.
            return (logits / 2).softmax(-1)
        return logits.sigmoid()

    def forward(self, temporal, spectral, fast_share, leads, valid=None):
        x = self.features(temporal, spectral, fast_share, leads)
        g_t, g_f = self.gains(x).to(temporal.dtype).unbind(-1)
        if valid is not None:
            if valid.shape not in ((len(temporal), 1), temporal.shape):
                raise ValueError("Invalid history availability mask")
            g_t = torch.where(valid.bool(), g_t, torch.ones_like(g_t))
            g_f = torch.where(valid.bool(), g_f, torch.zeros_like(g_f))
        pred = g_t * temporal + g_f * spectral
        return dict(prediction=pred, temporal_gate=g_t, spectral_gate=g_f)
