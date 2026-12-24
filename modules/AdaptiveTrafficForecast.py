"""V4 forecasts a single OD flow with a temporal baseline and a spectral correction."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from configs.DualBranchConfig import V4_ABLATIONS
from layers.ContinuousLASC import ContinuousLASC
from layers.LeadAwareSpectralCalibration import LeadAwareSpectralCalibration
from layers.SelectiveLASC import SelectiveLASC
from layers.TemporalQueryDecoder import TemporalQueryDecoder


class AdaptiveTrafficForecast(nn.Module):
    """Use the Memo window format [B,L,1,6]. Any extra columns are processed independently."""

    def __init__(self, horizon: int, hidden_size: int = 256, ablation: str = "none", *,
                 selective=False, gate_rule="dual", continuous=False):
        super().__init__()
        if ablation not in ("none", *V4_ABLATIONS):
            raise ValueError(f"Unknown adaptive_v4 ablation {ablation!r}")
        if min(horizon, hidden_size) < 1:
            raise ValueError("horizon and hidden_size must be positive")
        self.horizon = horizon
        self.ablation = ablation
        self.temporal = TemporalQueryDecoder(hidden_size)
        if (selective or continuous) and ablation != "none":
            raise ValueError("Use the matched controls for calibrated forecasts")
        if continuous:
            if selective or gate_rule != "dual":
                raise ValueError("Continuous LASC does not accept a state gate")
            self.spectral = ContinuousLASC(horizon)
        elif selective:
            self.spectral = SelectiveLASC(gate_rule)
        else:
            self.spectral = LeadAwareSpectralCalibration(hidden_size, ablation)

    def forward(self, x: Tensor, threshold: Tensor | None = None, *,
                leads=None, interval: float = 1.0) -> dict[str, Tensor]:
        """Predict levels at positive leads in current samples. Interval is current/training cadence."""
        if x.ndim != 4 or x.size(-1) != 6 or x.size(1) < 2:
            raise ValueError("Expected [batch, history >= 2, variables, 6]")
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be finite and positive")
        if leads is None:
            q = torch.arange(1, self.horizon + 1, device=x.device, dtype=x.dtype)
        else:
            requested = tuple(float(h) for h in leads)
            if not requested or not all(math.isfinite(h) and h > 0 for h in requested):
                raise ValueError("Use positive finite forecast leads")
            q = x.new_tensor(requested)
        q = q * interval
        batch, length, variables, _ = x.shape

        def by_lead(value):
            return value.reshape(batch, variables, len(q)).transpose(1, 2)

        # The threshold and event channels are evaluation metadata only.
        flow = x[..., 0].transpose(1, 2).reshape(-1, length)
        seen = x[..., 4].transpose(1, 2).reshape(-1, length)
        base, hidden = self.temporal(flow, seen, q, interval)
        if isinstance(self.spectral, (SelectiveLASC, ContinuousLASC)):
            if variables != 1:
                raise ValueError("LASC expects one OD series")
            if not self.spectral.fitted:
                return {"prediction": by_lead(base)}
            parts = self.spectral(flow, seen, base, q, interval)
            parts["prediction"] = (base + parts["correction"]).relu()
            return {key: by_lead(value) for key, value in parts.items()}
        if self.ablation == "time":
            return {"prediction": by_lead(base)}

        correction, tau, effective = self.spectral(flow, seen, hidden, base, q, interval)
        return {
            "prediction": by_lead((base + correction).relu()),
            "baseline": by_lead(base),
            "correction": by_lead(correction),
            "tau": tau.reshape(batch, variables, 3),
            "effective_samples": effective.reshape(batch, variables, 3),
        }

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Accept the original flat V4 checkpoints as well as module-prefixed ones."""
        for name, module in self.named_children():
            for key in module.state_dict():
                old, new = prefix + key, prefix + name + "." + key
                if old in state_dict and new not in state_dict:
                    state_dict[new] = state_dict.pop(old)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    # Old diagnostic scripts read these attributes on the top-level model.
    @property
    def coef(self):
        return self.spectral.coef

    @property
    def centers(self):
        return self.spectral.centers

    @property
    def window(self):
        return self.spectral.window

    @property
    def band(self):
        return self.spectral.band
