"""Fit one continuous calibration layer on the training split of one OD stream."""

import json

import numpy as np
import torch

from exp.exp_selective_lasc import _base, _history, _robust_fit, _training_table, horizons


def fit_readout(features, residual, mask, lengths):
    # Both columns see the same data, once per origin and once per target timestamp.
    point_rows = np.column_stack((np.zeros(mask.sum()), residual[mask], features[mask]))
    target_rows = _training_table(residual, features, mask, lengths)
    return torch.stack((_robust_fit(point_rows), _robust_fit(target_rows)), dim=1)


@torch.no_grad()
def fit_continuous(model, splits, device, output_dir):
    model.eval()
    window = splits.windows["train"]
    first, end = splits.bounds["train"]
    lengths = horizons(window.horizon)
    x, seen, y, mask = _history(window, first + window.history, end, lengths[0])
    if not mask.any():
        raise ValueError("No valid single-flow targets for calibration")
    x, seen = torch.from_numpy(x), torch.from_numpy(seen)
    base = _base(model, x, seen, device).double()
    q = torch.arange(1, window.horizon + 1, dtype=torch.float64)
    features, _ = model.spectral.response(x, base, q)
    coef = fit_readout(features.numpy(), y - base.numpy(), mask, lengths)
    if not torch.isfinite(coef).all():
        raise FloatingPointError("Non-finite spectral coefficients")
    model.spectral.coef.copy_(coef)
    model.spectral.fitted.fill_(True)
    record = dict(train_end_exclusive=int(end), lengths=lengths, valid_cells=int(mask.sum()),
                  columns=["per_origin", "per_target"], coefficients=coef.tolist())
    (output_dir / "spectral.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    torch.save(model.state_dict(), output_dir / "best.pt")
