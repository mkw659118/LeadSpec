"""Flow-level and event metrics for rolling multivariate forecasts."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _validate_predictions(p: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    prediction = np.asarray(p["prediction"])
    if prediction.ndim != 3:
        raise ValueError("prediction must have shape [N, H, M]")

    samples, horizon, variables = prediction.shape
    if horizon == 0 or variables == 0:
        raise ValueError("prediction must contain at least one lead and variable")

    shapes = {
        "prediction": prediction.shape,
        "truth": prediction.shape,
        "valid": prediction.shape,
        "threshold": (samples, variables),
        "scale": (variables,),
        "origin_idx": (samples,),
        "origin_value": (samples, variables),
        "origin_observed": (samples, variables),
    }
    if "probability" in p:
        shapes["probability"] = prediction.shape
    if "high_mean" in p:
        shapes["high_mean"] = prediction.shape
    if "fixed_threshold" in p:
        shapes["fixed_threshold"] = (variables,)

    arrays = {}
    for name, shape in shapes.items():
        array = np.asarray(p[name])
        if array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
        if name in {"valid", "origin_observed"}:
            if array.dtype != np.bool_ and not np.all((array == 0) | (array == 1)):
                raise ValueError(f"{name} must contain booleans or binary values")
            array = array.astype(bool, copy=False)
        elif array.dtype.kind not in "fiu":
            raise ValueError(f"{name} must be real-valued")
        arrays[name] = array

    origins = arrays["origin_idx"]
    if origins.dtype.kind not in "iu" or np.unique(origins).size != samples:
        raise ValueError("origin_idx must contain unique, integer time indices")
    scale = arrays["scale"]
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("scale must be finite and positive for every variable")
    if "fixed_threshold" in arrays:
        fixed_threshold = arrays["fixed_threshold"]
        if not np.all(np.isfinite(fixed_threshold) & (fixed_threshold >= 0)):
            raise ValueError("fixed_threshold must be finite and non-negative")
    if not np.all(np.isfinite(arrays["origin_value"][arrays["origin_observed"]])):
        raise ValueError("origin_value must be finite at observed origins")
    return arrays


def _lead_groups(arrays: Mapping[str, np.ndarray], lead: int):
    valid = arrays["valid"][:, lead]
    truth = arrays["truth"][:, lead]
    threshold = arrays["threshold"]
    used_thresholds = threshold[valid]
    if not np.all(np.isfinite(used_thresholds) & (used_thresholds >= 0)):
        raise ValueError(f"Forecast lead {lead + 1} has an invalid threshold")
    if not np.all(np.isfinite(truth[valid])):
        raise ValueError(f"Forecast lead {lead + 1} has a non-finite valid target")

    events = valid & (threshold > 0)
    high = events & (truth > threshold)
    regular = events & ~high
    activity = valid & (threshold == 0)
    return valid, truth, high, regular, activity


def _probabilities(arrays: Mapping[str, np.ndarray], lead: int, valid: np.ndarray):
    if "probability" not in arrays:
        return None
    probability = arrays["probability"][:, lead]
    used = probability[valid]
    if not np.all(np.isfinite(used) & (used >= 0) & (used <= 1)):
        raise ValueError(f"Forecast lead {lead + 1} has an invalid probability")
    return probability


def _ranked_counts(scores: np.ndarray, labels: np.ndarray):
    # Finish each group of tied scores before computing precision or F1.
    order = np.argsort(-scores.astype(np.float64, copy=False), kind="stable")
    sorted_scores = scores[order]
    group_ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), order.size - 1]
    positives = np.cumsum(labels[order], dtype=np.int64)[group_ends]
    return sorted_scores[group_ends], group_ends + 1, positives


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    positives = np.count_nonzero(labels)
    if positives == 0:
        return None
    _, predicted, true_positives = _ranked_counts(scores, labels)
    new_positives = np.diff(true_positives, prepend=0)
    return float(np.sum((new_positives / positives) * (true_positives / predicted)))


def _mean(values: np.ndarray) -> float | None:
    return float(np.mean(values, dtype=np.float64)) if values.size else None


def _ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def select_alert_thresholds(p: Mapping[str, np.ndarray]) -> np.ndarray:
    """Fit one probability threshold per lead on validation data only."""
    arrays = _validate_predictions(p)
    thresholds = np.full(arrays["prediction"].shape[1], np.nan)
    for lead in range(thresholds.size):
        valid, _, high, regular, _ = _lead_groups(arrays, lead)
        probability = _probabilities(arrays, lead, valid)
        if probability is None or not high.any():
            continue
        events = high | regular
        scores, predicted, true_positives = _ranked_counts(probability[events], high[events])
        f1 = 2 * true_positives / (predicted + np.count_nonzero(high))
        # Scores are descending, so argmax selects the highest tied threshold.
        thresholds[lead] = scores[np.argmax(f1)]
    return thresholds


def _masked_macro_mean(errors: np.ndarray, mask: np.ndarray) -> float | None:
    counts = np.count_nonzero(mask, axis=0)
    any_valid = counts > 0
    if not any_valid.any():
        return None
    totals = np.sum(errors, where=mask, axis=0, dtype=np.float64)
    return float(np.mean(totals[any_valid] / counts[any_valid]))


def _episode_count(high: np.ndarray, order: np.ndarray, consecutive: np.ndarray) -> int:
    if order.size == 0:
        return 0
    ordered = high[order]
    continued = ordered[:-1] & consecutive[:, None]
    return int(np.count_nonzero(ordered[0]) + np.count_nonzero(ordered[1:] & ~continued))


def _alert_metrics(
    probability: np.ndarray | None,
    gate: float,
    high: np.ndarray,
    regular: np.ndarray,
    first_cross: np.ndarray,
    continued: np.ndarray,
    recovered: np.ndarray,
) -> dict:
    available = probability is not None and np.isfinite(gate)
    if not available:
        return dict.fromkeys(
            (
                "alert_threshold", "precision", "recall", "fpr", "tp", "fp",
                "fn", "tn", "first_cross_recall", "continued_recall", "recovered_fpr",
            )
        )
    alerted = probability >= gate
    tp = int(np.count_nonzero(alerted & high))
    fp = int(np.count_nonzero(alerted & regular))
    fn = int(np.count_nonzero(~alerted & high))
    tn = int(np.count_nonzero(~alerted & regular))
    return {
        "alert_threshold": float(gate),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "fpr": _ratio(fp, fp + tn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "first_cross_recall": _ratio(
            np.count_nonzero(alerted & first_cross), np.count_nonzero(first_cross)
        ),
        "continued_recall": _ratio(
            np.count_nonzero(alerted & continued), np.count_nonzero(continued)
        ),
        "recovered_fpr": _ratio(
            np.count_nonzero(alerted & recovered), np.count_nonzero(recovered)
        ),
    }


def evaluate(
    p: Mapping[str, np.ndarray], *, alert_thresholds: np.ndarray | None = None
) -> list[dict]:
    """Score forecasts in the original units and keep lead times separate."""
    arrays = _validate_predictions(p)
    horizon = arrays["prediction"].shape[1]
    if alert_thresholds is None:
        alert_thresholds = np.full(horizon, np.nan)
    else:
        alert_thresholds = np.asarray(alert_thresholds, dtype=np.float64)
        if alert_thresholds.shape != (horizon,):
            raise ValueError("alert_thresholds must have one value per forecast lead")
        valid_gates = np.isnan(alert_thresholds) | ((alert_thresholds >= 0) & (alert_thresholds <= 1))
        if not np.all(valid_gates):
            raise ValueError("Each probability threshold must be NaN or between 0 and 1")

    threshold = arrays["threshold"]
    eligible_origin = arrays["origin_observed"] & (threshold > 0)
    origin_high = eligible_origin & (arrays["origin_value"] > threshold)
    origin_regular = eligible_origin & ~origin_high
    previous_regular = origin_regular.copy()
    order = np.argsort(arrays["origin_idx"])
    consecutive = np.diff(arrays["origin_idx"][order]) == 1

    results = []
    for lead, gate in enumerate(alert_thresholds):
        valid, truth, high, regular, activity = _lead_groups(arrays, lead)
        prediction = arrays["prediction"][:, lead]
        if not np.all(np.isfinite(prediction[valid])):
            raise ValueError(f"Forecast lead {lead + 1} has a non-finite valid prediction")
        probability = _probabilities(arrays, lead, valid)

        error = np.zeros_like(truth, dtype=np.float64)
        np.subtract(prediction, truth, out=error, where=valid, dtype=np.float64)
        absolute_error = np.abs(error)
        mean_square = _mean(np.square(error[valid]))
        high_error, regular_error = error[high], error[regular]

        first_cross = high & previous_regular
        previous_regular &= regular
        continued = high & origin_high
        transitioned = high & origin_regular
        recovered = regular & origin_high
        event_mask = high | regular

        conditional_mae = None
        if "high_mean" in arrays:
            high_mean = arrays["high_mean"][:, lead][high]
            if not np.all(np.isfinite(high_mean)):
                raise ValueError(f"Forecast lead {lead + 1} has a non-finite high-flow estimate")
            conditional_mae = _mean(np.abs(high_mean - truth[high]))

        if probability is None:
            _, columns = np.nonzero(event_mask)
            margin = np.subtract(prediction[event_mask], threshold[event_mask], dtype=np.float64)
            event_scores = margin / arrays["scale"][columns]
            activity_ap = brier = activity_brier = None
        else:
            event_scores = probability[event_mask]
            brier = _mean(np.square(event_scores - high[event_mask]))
            activity_scores = probability[activity]
            activity_labels = truth[activity] > 0
            activity_ap = _average_precision(activity_scores, activity_labels)
            activity_brier = _mean(np.square(activity_scores - activity_labels))

        valid_count = int(np.count_nonzero(valid))
        high_count = int(np.count_nonzero(high))
        regular_count = int(np.count_nonzero(regular))
        results.append({
            "horizon": lead + 1,
            "valid_count": valid_count,
            "high_count": high_count,
            "regular_count": regular_count,
            "high_rate": _ratio(high_count, high_count + regular_count),
            "high_variable_count": int(np.count_nonzero(high.any(axis=0))),
            "high_episode_count": _episode_count(high, order, consecutive),
            "mae": _mean(absolute_error[valid]),
            "rmse": float(np.sqrt(mean_square)) if mean_square is not None else None,
            "mae_macro": _masked_macro_mean(absolute_error, valid),
            "high_mae": _mean(absolute_error[high]),
            "high_mae_macro": _masked_macro_mean(absolute_error, high),
            "underestimate": _mean(np.maximum(-high_error, 0)),
            "overestimate": _mean(np.maximum(regular_error, 0)),
            "conditional_mae": conditional_mae,
            "ap": _average_precision(event_scores, high[event_mask]),
            "brier": brier,
            "activity_count": int(np.count_nonzero(activity)),
            "activity_positive_count": int(np.count_nonzero(activity & (truth > 0))),
            "activity_ap": activity_ap,
            "activity_brier": activity_brier,
            "first_cross_count": int(np.count_nonzero(first_cross)),
            "first_cross_mae": _mean(absolute_error[first_cross]),
            "continued_count": int(np.count_nonzero(continued)),
            "continued_mae": _mean(absolute_error[continued]),
            "transitioned_count": int(np.count_nonzero(transitioned)),
            "transitioned_mae": _mean(absolute_error[transitioned]),
            "recovered_count": int(np.count_nonzero(recovered)),
            "recovered_overestimate": _mean(np.maximum(error[recovered], 0)),
            **_alert_metrics(probability, gate, high, regular, first_cross, continued, recovered),
        })
        if "fixed_threshold" in arrays:
            fixed = arrays["fixed_threshold"]
            fixed_high = valid & (fixed > 0) & (truth > fixed)
            fixed_error = error[fixed_high]
            results[-1].update(
                fixed_reference_high_count=int(np.count_nonzero(fixed_high)),
                fixed_reference_high_mae=_mean(np.abs(fixed_error)),
                fixed_reference_high_underestimate=_mean(np.maximum(-fixed_error, 0)),
            )
    return results


def _check_comparison_metadata(
    reference: Mapping[str, np.ndarray],
    candidate: Mapping[str, np.ndarray],
    variables: int,
) -> None:
    dataset_ids = [np.asarray(archive.get("dataset_id")) for archive in (reference, candidate)]
    if any(value.shape != () or value.dtype.kind not in "SU" for value in dataset_ids):
        raise ValueError("Both archives must contain a scalar dataset_id")
    if dataset_ids[0] != dataset_ids[1]:
        raise ValueError("Both archives must use the same dataset_id")

    common_keys = [key for key in ("columns", "variable_ids") if key in reference and key in candidate]
    if not common_keys:
        raise ValueError("Both archives must share either columns or variable_ids metadata")
    for key in common_keys:
        identifiers = [np.asarray(archive[key]) for archive in (reference, candidate)]
        if any(values.shape != (variables,) for values in identifiers):
            raise ValueError(f"{key} must provide one identifier per variable")
        if not np.array_equal(*identifiers):
            raise ValueError(f"Both archives must use the same ordered {key}")


def _comparison_fixed_threshold(arrays: Mapping[str, np.ndarray], *, reference: bool):
    threshold = arrays["threshold"]
    if "fixed_threshold" in arrays and not reference:
        return arrays["fixed_threshold"]

    # Older fixed runs archived the same vector at every forecast origin.
    fixed = arrays.get("fixed_threshold", threshold[0])
    if not np.all(threshold == fixed):
        if reference:
            raise ValueError("The reference archive must use a fixed threshold for every origin")
        raise ValueError("A rolling candidate archive must contain its original fixed_threshold")
    if not np.all(np.isfinite(fixed) & (fixed >= 0)):
        raise ValueError("The comparison threshold must be finite and non-negative")
    return fixed


def compare_fixed_high(
    reference: Mapping[str, np.ndarray], candidate: Mapping[str, np.ndarray]
) -> list[dict]:
    """Compare point forecasts on common valid positions using the fixed reference."""
    first = _validate_predictions(reference)
    second = _validate_predictions(candidate)
    if first["prediction"].shape[1:] != second["prediction"].shape[1:]:
        raise ValueError("Both archives must use the same horizon and number of variables")
    _, horizon, variables = first["prediction"].shape
    _check_comparison_metadata(reference, candidate, variables)

    origins, first_idx, second_idx = np.intersect1d(
        first["origin_idx"], second["origin_idx"], assume_unique=True, return_indices=True
    )
    if not origins.size:
        raise ValueError("No shared forecast origins")
    fixed_threshold = _comparison_fixed_threshold(first, reference=True)
    if not np.array_equal(fixed_threshold, _comparison_fixed_threshold(second, reference=False)):
        raise ValueError("Both archives must have the same training-set fixed threshold")

    rows = []
    for lead in range(horizon):
        valid = first["valid"][first_idx, lead] & second["valid"][second_idx, lead]
        truth = first["truth"][first_idx, lead][valid]
        candidate_truth = second["truth"][second_idx, lead][valid]
        if not np.isfinite(truth).all() or not np.array_equal(truth, candidate_truth):
            raise ValueError(f"Forecast lead {lead + 1} has different valid targets across archives")

        paired_threshold = np.broadcast_to(fixed_threshold, valid.shape)[valid]
        high = (paired_threshold > 0) & (truth > paired_threshold)
        row = {
            "horizon": lead + 1,
            "common_origin_count": int(origins.size),
            "common_valid_count": int(truth.size),
            "fixed_reference_high_count": int(np.count_nonzero(high)),
        }
        for name, arrays, indices in (("reference", first, first_idx), ("candidate", second, second_idx)):
            predicted = arrays["prediction"][indices, lead][valid]
            if not np.isfinite(predicted).all():
                raise ValueError(f"Forecast lead {lead + 1} has a non-finite common prediction")
            error = np.subtract(predicted, truth, dtype=np.float64)
            high_error = error[high]
            row[f"{name}_mae"] = _mean(np.abs(error))
            row[f"{name}_fixed_reference_high_mae"] = _mean(np.abs(high_error))
            row[f"{name}_fixed_reference_high_underestimate"] = _mean(np.maximum(-high_error, 0))

        for metric in ("mae", "fixed_reference_high_mae", "fixed_reference_high_underestimate"):
            reference_value = row[f"reference_{metric}"]
            candidate_value = row[f"candidate_{metric}"]
            row[f"{metric}_diff"] = (
                candidate_value - reference_value if reference_value is not None else None
            )
        rows.append(row)
    return rows
