"""Multi-step level forecasting with optional threshold-aware attention."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


VARIANTS = (
    "direct_gru",
    "direct_gru_event",
    "shared",
    "dual",
    "dual_attention",
    "dual_excess_attention",
    "dual_full_attention",
)

_INPUT_FEATURES = 6
_FLOW_CHANNEL = 0
_OBSERVATION_CHANNEL = 4


class ThresholdAttention(nn.Module):
    """Pool valid history, with one or both threshold-related biases."""

    def __init__(self, hidden_size: int, *, use_excess: bool, use_rise: bool):
        super().__init__()
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.scale = math.sqrt(hidden_size)
        # softplus(-2.25) gives an initial coefficient of about 0.1.
        self.excess_weight = nn.Parameter(torch.tensor(-2.25)) if use_excess else None
        self.rise_weight = nn.Parameter(torch.tensor(-2.25)) if use_rise else None

    def forward(
        self, states: Tensor, traffic: Tensor, observed: Tensor, threshold: Tensor
    ) -> tuple[Tensor, Tensor]:
        query = self.query(states[:, -1]).float().unsqueeze(1)
        keys = self.key(states).float()
        scores = (query * keys).sum(dim=-1) / self.scale

        if self.excess_weight is not None:
            past_excess = (traffic - threshold[:, None]).clamp_min(0.0)
            past_excess = past_excess.masked_fill(~observed, 0.0)
            scores = scores + F.softplus(self.excess_weight) * torch.log1p(past_excess)

        if self.rise_weight is not None:
            observed_pairs = observed[:, 1:] & observed[:, :-1]
            rise = (traffic[:, 1:] - traffic[:, :-1]).clamp_min(0.0)
            rise = rise.masked_fill(~observed_pairs, 0.0)
            rise = torch.cat((torch.zeros_like(traffic[:, :1]), rise), dim=1)
            scores = scores + F.softplus(self.rise_weight) * torch.log1p(rise)

        scores = scores.masked_fill(~observed, -torch.inf)
        has_observations = observed.any(dim=1, keepdim=True)
        scores = torch.where(has_observations, scores, 0.0)
        weights = torch.softmax(scores, dim=1).masked_fill(~observed, 0.0)
        context = (weights.to(states.dtype).unsqueeze(-1) * states).sum(dim=1)
        return context, weights


class ForecastModel(nn.Module):
    """Encode each OD history with parameters shared across variables."""

    def __init__(
        self,
        horizon: int,
        hidden_size: int = 32,
        variant: str = "dual_full_attention",
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown model variant {variant!r}. Choose from {VARIANTS}.")
        if horizon < 1 or hidden_size < 1:
            raise ValueError("horizon and hidden_size must be positive.")

        self.horizon = horizon
        self.encoder = nn.GRU(_INPUT_FEATURES, hidden_size, batch_first=True)
        self.direct_head = None
        self.regular_head = None
        self.high_encoder = None
        self.attention = None
        self.event_head = None
        self.excess_head = None

        if variant in {"direct_gru", "direct_gru_event"}:
            self.direct_head = nn.Linear(hidden_size, horizon)
            if variant == "direct_gru_event":
                self.event_head = nn.Linear(hidden_size, horizon)
            return

        self.regular_head = nn.Linear(hidden_size, horizon)
        if variant != "shared":
            self.high_encoder = nn.GRU(_INPUT_FEATURES, hidden_size, batch_first=True)

        high_size = hidden_size
        if variant in {"dual_attention", "dual_excess_attention", "dual_full_attention"}:
            self.attention = ThresholdAttention(
                hidden_size,
                use_excess=variant in {"dual_excess_attention", "dual_full_attention"},
                use_rise=variant == "dual_full_attention",
            )
            high_size += hidden_size
        self.event_head = nn.Linear(high_size, horizon)
        self.excess_head = nn.Linear(high_size, horizon)

    def forward(self, x: Tensor, threshold: Tensor) -> dict[str, Tensor]:
        """Return normalized forecasts [B, H, M] and optional diagnostics."""
        if x.ndim != 4 or x.shape[-1] != _INPUT_FEATURES or x.shape[1] < 1:
            raise ValueError("x must have shape [B, L, M, 6] with a nonempty history.")
        batch, steps, variables, features = x.shape
        if threshold.shape != (batch, variables):
            raise ValueError("threshold must have shape [B, M].")

        history = x.transpose(1, 2).reshape(batch * variables, steps, features)
        states, _ = self.encoder(history)
        regular_state = states[:, -1]

        def by_horizon(value: Tensor) -> Tensor:
            return value.reshape(batch, variables, self.horizon).transpose(1, 2)

        if self.direct_head is not None:
            output = {"prediction": by_horizon(F.softplus(self.direct_head(regular_state)))}
            if self.event_head is not None:
                output["event_logits"] = by_horizon(self.event_head(regular_state))
            return output

        high_states = states
        if self.high_encoder is not None:
            high_states, _ = self.high_encoder(history)
        high_state = high_states[:, -1]
        output: dict[str, Tensor] = {}
        if self.attention is not None:
            context, weights = self.attention(
                high_states,
                history[..., _FLOW_CHANNEL].float(),
                history[..., _OBSERVATION_CHANNEL] > 0.5,
                threshold.reshape(-1).float(),
            )
            high_state = torch.cat((high_state, context), dim=-1)
            output["attention"] = weights.reshape(batch, variables, steps)

        limit = threshold[:, None, :]
        mu_regular = limit * by_horizon(torch.sigmoid(self.regular_head(regular_state)))
        event_logits = by_horizon(self.event_head(high_state))
        excess = by_horizon(F.softplus(self.excess_head(high_state)))
        probability = torch.sigmoid(event_logits)
        output.update(
            prediction=(1.0 - probability) * mu_regular + probability * (limit + excess),
            event_logits=event_logits,
            mu_regular=mu_regular,
            excess=excess,
        )
        return output


def _mse(prediction: Tensor, target: Tensor) -> Tensor:
    # Summation is defined for empty groups and keeps the gradient attached.
    residual = prediction.float() - target.float()
    return residual.square().sum() / max(target.numel(), 1)


def forecast_loss(
    output: dict[str, Tensor],
    target: Tensor,
    event: Tensor,
    valid: Tensor,
    threshold: Tensor,
) -> Tensor:
    """Compute the objective from normalized targets and raw-level event labels."""
    valid = valid.bool()
    event = event.bool()
    if "mu_regular" in output:
        regular = valid & ~event
        high = valid & event
        loss = _mse(output["mu_regular"][regular], target[regular])
        limit = threshold[:, None, :].expand_as(target)
        excess_target = (target[high] - limit[high]).clamp_min(0.0)
        loss = loss + _mse(output["excess"][high], excess_target)
    else:
        loss = _mse(output["prediction"][valid], target[valid])

    if "event_logits" in output:
        logits = output["event_logits"][valid].float()
        loss = loss + F.binary_cross_entropy_with_logits(
            logits, event[valid].float(), reduction="sum"
        ) / max(logits.numel(), 1)
    return loss
