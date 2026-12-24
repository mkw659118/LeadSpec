"""External P95 evaluation kept separate from latent high-state inference."""

import numpy as np

from exp.exp_metrics_level import _average_precision, _ratio, select_alert_thresholds


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def _fit_logistic(x, y):
    """Small ridge-logistic readout with intercept, no test-set estimates."""
    design = np.column_stack([np.ones(len(y)), x])
    weights = np.zeros(design.shape[1])
    weights[0] = np.log((y.sum() + 0.5) / ((~y).sum() + 0.5))
    if y.all() or not y.any():
        return weights
    penalty = np.eye(design.shape[1]) * len(y) * 0.001
    penalty[0, 0] = 0
    for _ in range(30):
        p = _sigmoid(design @ weights)
        grad = design.T @ (p - y) + penalty @ weights
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + penalty
        step = np.linalg.solve(hessian, grad)
        weights -= step / max(1.0, np.linalg.norm(step) / 2)
        if np.linalg.norm(step) < 1e-7:
            break
    return weights


def _features(data, lead):
    q = data["threshold"]
    scale = np.where(q > 0, q, data["scale"])
    last = np.where(data["origin_observed"], data["origin_value"], 0)
    return np.stack((
        np.log1p(last / scale), np.log1p(data["prediction"][:, lead] / scale),
        data["origin_gamma"], data["state_probability"][:, lead],
        data["first_entry"][:, :lead + 1].sum(axis=1),
    ), axis=-1)


def alert_probabilities(data, weights):
    """Apply frozen lead-specific P95 and zero-activity readouts without truth."""
    result = np.empty_like(data["prediction"], dtype=np.float32)
    for lead, params in enumerate(weights):
        features = _features(data, lead)
        for group, mask in enumerate((data["threshold"] > 0, data["threshold"] == 0)):
            coef = params[group]
            result[:, lead][mask] = _sigmoid(coef[0] + features[mask] @ coef[1:])
    return result


def calibrate_alerts(validation, test):
    """Fit on early validation targets and select thresholds on disjoint later targets."""
    origins = validation["origin_idx"]
    horizon = validation["truth"].shape[1]
    boundary = (origins[0] + 1 + origins[-1] + horizon) // 2
    early = origins + horizon <= boundary
    late = origins >= boundary
    if not early.any() or not late.any():
        # Short validation sets still support regression and raw risk ranking.
        return {"weights": np.empty((0, 2, 6))}, None
    q = validation["threshold"]
    weights = np.zeros((horizon, 2, 6))
    for lead in range(horizon):
        valid = validation["valid"][:, lead] & early[:, None]
        labels = validation["truth"][:, lead] > q
        features = _features(validation, lead)
        for group, mask in enumerate((q > 0, q == 0)):
            use = mask & valid
            weights[lead, group] = _fit_logistic(features[use], labels[use])
    validation["probability"] = alert_probabilities(validation, weights)
    test["probability"] = alert_probabilities(test, weights)
    selection = dict(validation, valid=validation["valid"] & late[:, None, None])
    return {"weights": weights, "last_fit_target": boundary}, select_alert_thresholds(selection)


def _candidates(data):
    q = data["threshold"]
    eligible = (q > 0) & data["origin_observed"] & (data["origin_value"] <= q)
    eligible &= data["valid"].all(axis=1)
    rows, cols = np.nonzero(eligible)
    scores = {"forecast_over_p95": data["prediction"][rows, :, cols].max(axis=1) / q[rows, cols]}
    if "first_entry" in data:
        scores["latent_first_entry"] = 1.0 - data["no_entry"][eligible]
    if "probability" in data:
        scores["max_alert_probability"] = data["probability"][rows, :, cols].max(axis=1)
    return scores, rows, cols


def window_metrics(validation, test, budget=0.03):
    """One alarm per reachable true onset. Report online gates and offline equal budgets."""
    if not 0 < budget < 1:
        raise ValueError("budget must be in (0, 1)")
    validation_scores = _candidates(validation)[0] if validation is not None else None
    scores, rows, cols = _candidates(test)
    exceed = test["truth"][rows, :, cols] > test["threshold"][rows, cols, None]
    positive = exceed.any(axis=1)
    lead = exceed.argmax(axis=1) + 1
    event_id = (test["origin_idx"][rows] + lead) * test["truth"].shape[-1] + cols
    reachable = len(np.unique(event_id[positive]))
    results = []
    for key, score in scores.items():
        ap = _average_precision(score, positive)
        top = np.zeros(len(score), dtype=bool)
        top[np.argsort(-score, kind="stable")[:int(len(score) * budget)]] = True
        comparisons = []
        if validation_scores is not None:
            val = validation_scores[key]
            k = int(len(val) * budget)
            gate = np.sort(val)[-k] if k else np.inf
            comparisons.append(("validation_gate", score >= gate, gate if k else None))
        comparisons.append(("offline_topk", top, None))
        for protocol, alarm, gate in comparisons:
            hits = alarm & positive
            # Origins are chronological. The earliest alert has the longest lead.
            _, first = np.unique(event_id[hits], return_index=True)
            leads = lead[hits][first]
            results.append({
                "score": key, "protocol": protocol, "budget": budget,
                "gate": gate,
                "candidates": len(score), "positive_windows": int(positive.sum()),
                "ap": ap, "alerts": int(alarm.sum()), "alert_rate": _ratio(alarm.sum(), len(score)),
                "reachable_episodes": reachable, "hit_episodes": len(first),
                "episode_recall": _ratio(len(first), reachable),
                "mean_lead": float(leads.mean()) if len(first) else None,
                "mean_lead_including_misses": _ratio(leads.sum(), reachable),
                "false_alerts": int((alarm & ~positive).sum()),
                "duplicates": int(hits.sum() - len(first)),
            })
    return results
