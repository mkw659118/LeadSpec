"""State-conditioned GRUs for whole-matrix traffic forecasting."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def state_paths(p0: Tensor, enter: Tensor, stay: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Occupancy and conditional first entry given a regular origin, along dimension 1."""
    p = p0
    occupancy = []
    for a, b in zip(enter.unbind(1), stay.unbind(1)):
        p = (1 - p) * a + p * b
        occupancy.append(p)
    survive = (1 - enter).cumprod(1)
    first = enter * torch.cat((torch.ones_like(enter[:, :1]), survive[:, :-1]), 1)
    return torch.stack(occupancy, 1), first, survive[:, -1]


class HMMResidualForecast(nn.Module):
    """Independent encoders with shared parameters across OD pairs and a transition head."""

    def __init__(self, horizon: int, hidden_size: int = 32, ablation: str = "none"):
        super().__init__()
        if min(horizon, hidden_size) < 1:
            raise ValueError("horizon and hidden_size must be positive")
        if ablation not in {"none", "no_residual", "no_bias", "no_soft"}:
            raise ValueError(f"unknown ablation: {ablation}")
        self.horizon = horizon
        self.ablation = ablation
        self.regular_encoder = nn.GRU(3, hidden_size, batch_first=True)
        self.high_encoder = nn.GRU(5, hidden_size, batch_first=True)
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.bias = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1, bias=False))
        self.regular_head = nn.Linear(hidden_size, horizon)
        self.high_head = nn.Linear(2 * hidden_size, horizon)
        self.transition_head = nn.Linear(3 * hidden_size, 2 * horizon)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Input [B,L,M,5] in order u, observed, gamma, r, delta_u. No future labels."""
        if x.ndim != 4 or x.shape[-1] != 5 or x.shape[1] == 0:
            raise ValueError("Expected [B,L,M,5] with nonempty history")
        batch, length, width, _ = x.shape
        history = x.transpose(1, 2).reshape(-1, length, 5)
        if self.ablation == "no_residual":
            history = history.clone()
            history[:, :, 3] = 0
        mask = history[..., 1] > 0.5
        last = (mask.long() * torch.arange(length, device=x.device)).amax(dim=1)
        index = torch.arange(batch * width, device=x.device)
        regular_seq, _ = self.regular_encoder(history[..., :3].contiguous())
        regular = regular_seq[index, last]
        high_seq, _ = self.high_encoder(history)
        final = high_seq[index, last]
        scores = (self.key(high_seq) * self.query(final)[:, None]).sum(-1)
        scores = scores / math.sqrt(high_seq.shape[-1])
        if self.ablation != "no_bias":
            scores = scores + self.bias(history[..., 2:]).squeeze(-1)
        # Finite sentinel avoids NaNs when the entire window is missing.
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(dim=1)
        weights = weights.masked_fill(~mask, 0)
        context = torch.bmm(weights[:, None], high_seq).squeeze(1)
        high = torch.cat((final, context), dim=1)

        def unfold(y):
            return y.reshape(batch, width, self.horizon).transpose(1, 2)

        mu_n = unfold(F.softplus(self.regular_head(regular)))
        mu_h = unfold(F.softplus(self.high_head(high)))
        logits = self.transition_head(torch.cat((regular, high), dim=1))
        enter_logits, stay_logits = (unfold(z) for z in logits.chunk(2, dim=1))
        enter, stay = enter_logits.sigmoid(), stay_logits.sigmoid()
        p, first, survival = state_paths(x[:, -1, :, 2], enter, stay)
        return {
            "prediction": (1 - p) * mu_n + p * mu_h,
            "mu_regular": mu_n, "mu_high": mu_h, "state_probability": p,
            "enter_probability": enter, "stay_probability": stay,
            "first_entry": first, "no_entry": survival,
            "enter_logits": enter_logits, "stay_logits": stay_logits,
            "attention": weights.reshape(batch, width, length),
        }


def state_loss(output, y, valid, gamma, pairs, flow_loss="huber", soft=True):
    """Fuse point, conditional, occupancy and filtered state-pair supervision."""
    def error(estimate):
        if flow_loss == "mse":
            return (estimate - y).square()
        if flow_loss == "huber":
            return F.smooth_l1_loss(estimate, y, beta=0.25, reduction="none")
        raise ValueError("flow_loss must be mse or huber")

    def average(values, weight):
        return (values * weight).sum() / weight.sum().clamp_min(1e-8)

    valid = valid.float()
    loss = average(error(output["prediction"]), valid)
    if soft:
        loss = loss + 0.5 * (
            average(error(output["mu_regular"]), valid * (1 - gamma))
            + average(error(output["mu_high"]), valid * gamma)
        )
    p = output["state_probability"].clamp(1e-6, 1 - 1e-6)
    occupancy = F.binary_cross_entropy(p, gamma, reduction="none")
    a, b = output["enter_logits"], output["stay_logits"]
    nn_, nh, hn, hh = pairs.unbind(-1)
    transition = nn_ * F.softplus(a) + nh * F.softplus(-a)
    transition = transition + hn * F.softplus(b) + hh * F.softplus(-b)
    return loss + average(occupancy, valid) + average(transition, valid)
