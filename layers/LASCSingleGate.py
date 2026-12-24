"""One dynamic residual gate for a frozen TQD and a frozen spectral forecast."""
import torch
from torch import nn

from layers.LASCGate import LASCGate


class LASCSingleGate(nn.Module):
    """One sigmoid per origin and lead. The signed projection is shared over all cells."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 1))
        self.projection = nn.Parameter(torch.tensor([-1., 1.]))
        # Match the previous energy-aware start. Neither projection weight is tied.
        with torch.no_grad():
            self.net[0].weight[:3].copy_(torch.eye(3))
            self.net[0].bias.zero_()
            self.net[2].weight.copy_(torch.tensor([[1.25, 1., 0., 0.]]))
            self.net[2].bias.fill_(-1.2)

    def fuse(self, temporal, spectral, features, valid=None):
        gate = self.net(features.to(self.net[0].weight.dtype)).squeeze(-1).sigmoid().to(temporal.dtype)
        if valid is not None:
            if valid.shape not in (temporal.shape, (len(temporal), 1)):
                raise ValueError("Expected history validity per row or per prediction")
            gate = gate.masked_fill(~valid.bool(), 0.)
        # Two fixed-after-fitting coefficients, not two input-dependent gates.
        delta = self.projection[0] * temporal + self.projection[1] * spectral
        prediction = (temporal + gate * delta).clamp_min(0.)
        return dict(prediction=prediction, gate=gate, delta=delta)

    def forward(self, temporal, spectral, fast_share, leads, valid=None):
        # Reuse the feature definition only. No dual-gate forward pass is needed.
        features = LASCGate.features(temporal, spectral, fast_share, leads)
        return self.fuse(temporal, spectral, features, valid)
