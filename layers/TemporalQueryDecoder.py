"""Shared time-query decoder for a single OD flow."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _time_inputs(flow: Tensor, seen: Tensor, interval: float) -> tuple[Tensor, Tensor]:
    """Read 34 historical features and five trailing means on the training time grid."""
    # At another cadence use only observations at or before each reference timestamp.
    length = flow.shape[-1]
    if interval != 1.0:
        count = min(96, max(1, math.ceil(length * interval)))
        lags = torch.arange(count - 1, -1, -1, device=flow.device)
        indices = length - 1 - (lags / interval).ceil().long()
        # A leading incomplete interval has the oldest value but no observed flag.
        flow = flow[:, indices.clamp_min(0)]
        seen = seen[:, indices.clamp_min(0)] * (indices >= 0)
    log_flow = torch.log1p(flow)
    # Only the short, fixed-width MLP inputs require padding for very small histories.
    recent = torch.nn.functional.pad(log_flow[:, -12:], (max(0, 12 - flow.size(1)), 0))
    flags = torch.nn.functional.pad(seen[:, -4:], (max(0, 4 - flow.size(1)), 0))
    features = [recent, flags]
    for width in (3, 6, 12, 24, 48, 96):
        features.extend((
            torch.log1p(flow[:, -width:].mean(1, keepdim=True)),
            log_flow[:, -width:].std(1, keepdim=True, unbiased=False),
            seen[:, -width:].mean(1, keepdim=True) - 1,
        ))
    levels = torch.stack([flow[:, -width:].mean(1) for width in (1, 3, 8, 24, 96)], dim=1)
    return torch.cat(features, dim=1), levels


class TemporalQueryDecoder(nn.Module):
    """Estimate a level for each requested lead and encode the shared history."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(34, hidden_size), nn.SiLU())
        self.dropout = nn.Dropout(0.3)
        # Four basis functions, each predicting five mixture logits and an offset.
        self.time_head = nn.Linear(hidden_size, 4 * 6)
        self.register_buffer("log_knots", torch.tensor([1., 3., 8., 20.]).log(), persistent=False)

    def forward(self, flow: Tensor, seen: Tensor, q: Tensor,
                interval: float = 1.0) -> tuple[Tensor, Tensor]:
        """Map history [N,L] and leads [H] in training intervals to baseline [N,H] and context."""
        features, levels = _time_inputs(flow, seen, interval)
        hidden = self.encoder(features)
        # The position of a lead in the request and the total number of leads never enter.
        distance = (q.log()[:, None] - self.log_knots) / 0.60
        basis = (-0.5 * distance.square()).softmax(dim=1)
        prior = torch.stack((2.6 - q / 5, 1 - q / 12, 0.1 * q - 1,
                             -0.8 + q / 14, -1 + q / 15), dim=1)
        parts = self.time_head(self.dropout(hidden)).reshape(-1, 4, 6)
        logits = basis @ parts
        weights = (logits[:, :, :5] + prior).softmax(-1)
        base = ((weights * levels[:, None]).sum(-1) + 0.25 * logits[:, :, 5]).relu()
        return base, hidden
