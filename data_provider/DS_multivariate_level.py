"""Chronological windows and causal thresholds for level forecasting."""

from dataclasses import dataclass

import numpy as np

from configs.DualBranchConfig import WindowConfig
from data_provider.series_source import SeriesData


@dataclass(frozen=True)
class TrainingStatistics:
    threshold: np.ndarray
    scale: np.ndarray
    fill: np.ndarray
    available: np.ndarray


def fit_training_statistics(values, observed, quantile, scale_quantile=0.90):
    available = observed.any(axis=0)
    seen = np.where(observed, values, np.nan)
    threshold = np.zeros(values.shape[1], dtype=np.float64)
    fill = np.zeros_like(threshold)
    if available.any():
        threshold[available] = np.nanquantile(seen[:, available], quantile, axis=0)
        fill[available] = np.nanmedian(seen[:, available], axis=0)

    if scale_quantile is None:
        # V4 uses the training mean in each OD and zero before the first observation.
        totals = np.where(observed, values, 0.0).sum(axis=0, dtype=np.float64)
        scale = np.divide(totals, observed.sum(axis=0), out=np.ones_like(totals), where=totals > 0)
        return TrainingStatistics(threshold, scale, np.zeros_like(fill), available)

    positive = observed & (values > 0)
    has_positive = positive.any(axis=0)
    scale = np.ones_like(threshold)
    if has_positive.any():
        positive_values = np.where(positive[:, has_positive], values[:, has_positive], np.nan)
        scale[has_positive] = np.nanquantile(positive_values, scale_quantile, axis=0)
        scale[~has_positive] = np.median(scale[has_positive])
    return TrainingStatistics(threshold, scale, fill, available)


def fit_rolling_thresholds(
    values, observed, segment_ids, quantile, rolling_steps, min_coverage, carry_steps
):
    """Return thresholds and statuses 0 (unavailable), 1 (fresh), 2 (carried)."""
    values = np.asarray(values, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    segment_ids = np.asarray(segment_ids)
    if values.ndim != 2 or observed.shape != values.shape:
        raise ValueError("values and observed must have the same [time, variable] shape")
    if segment_ids.shape != (len(values),):
        raise ValueError("segment_ids must have one entry per time step")
    if not 0 < quantile < 1 or not 0 < min_coverage <= 1:
        raise ValueError("Invalid rolling quantile or minimum observation coverage")
    if rolling_steps < 1 or carry_steps < 0:
        raise ValueError("Rolling window must be positive and carry limit nonnegative")

    thresholds = np.zeros_like(values)
    status = np.zeros(values.shape, dtype=np.uint8)
    if rolling_steps > len(values):
        return thresholds, status

    observed = observed & np.isfinite(values)
    min_valid = int(np.ceil(rolling_steps * min_coverage))
    _, width = values.shape
    # Sorted windows are copied in tiles. Keep temporary memory bounded for wide data.
    window_budget = max(1, 1_000_000 // rolling_steps)
    column_batch = min(width, max(1, window_budget // 16))
    if not column_batch:
        return thresholds, status
    row_batch = max(1, window_budget // column_batch)
    breaks = np.flatnonzero(segment_ids[:-1] != segment_ids[1:]) + 1
    boundaries = np.r_[0, breaks, len(values)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        first_origin = start + rolling_steps - 1
        if first_origin >= stop:
            continue
        segment = slice(start, stop)
        origins = slice(first_origin, stop)
        for column_start in range(0, width, column_batch):
            columns = slice(column_start, column_start + column_batch)
            windows = np.lib.stride_tricks.sliding_window_view(
                values[segment, columns], rolling_steps, axis=0
            )
            masks = np.lib.stride_tricks.sliding_window_view(
                observed[segment, columns], rolling_steps, axis=0
            )
            segment_thresholds = thresholds[origins, columns]
            segment_status = status[origins, columns]
            for row_start in range(0, len(windows), row_batch):
                rows = slice(row_start, row_start + row_batch)
                window_mask = masks[rows]
                counts = np.count_nonzero(window_mask, axis=-1)
                eligible = counts >= min_valid
                if not eligible.any():
                    continue
                samples = np.where(window_mask[eligible], windows[rows][eligible], np.inf)
                ranks = (counts[eligible] - 1) * quantile
                lower = np.floor(ranks).astype(np.intp)
                upper = np.ceil(ranks).astype(np.intp)
                if np.all(lower == lower[0]) and np.all(upper == upper[0]):
                    samples.partition((lower[0], upper[0]), axis=1)
                else:
                    samples.sort(axis=1)
                entries = np.arange(len(samples))
                left, right = samples[entries, lower], samples[entries, upper]
                fraction = ranks - lower
                spread = right - left
                segment_thresholds[rows][eligible] = np.where(
                    fraction < 0.5,
                    left + spread * fraction,
                    right - spread * (1.0 - fraction),
                )
                segment_status[rows][eligible] = 1

        if carry_steps:
            last_fresh = np.full(width, first_origin - carry_steps - 1, dtype=np.intp)
            last_threshold = np.zeros(width, dtype=values.dtype)
            for origin in range(first_origin, stop):
                fresh = status[origin] == 1
                last_fresh[fresh] = origin
                last_threshold[fresh] = thresholds[origin, fresh]
                carry = ~fresh & ((origin - last_fresh) <= carry_steps)
                thresholds[origin, carry] = last_threshold[carry]
                status[origin, carry] = 2
    return thresholds, status


def _segment_ids(series):
    segment_ids = np.zeros(series.values.shape[0], dtype=np.int64)
    if series.timestamps is not None and series.sampling_minutes is not None:
        cadence_ns = round(series.sampling_minutes * 60 * 1_000_000_000)
        if cadence_ns < 1:
            raise ValueError("sampling interval is below timestamp precision")
        timestamps = series.timestamps.astype("datetime64[ns]").astype(np.int64)
        gaps = np.diff(timestamps) != cadence_ns
        segment_ids[1:] = np.cumsum(gaps)
    return segment_ids


def level_features(history, history_observed, statistics, threshold):
    """Build one [history, variables, 6] input from past values and training statistics."""
    row_positions = np.arange(len(history))[:, None]
    last_observed = np.maximum.accumulate(
        np.where(history_observed, row_positions, -1), axis=0
    )
    previous = np.take_along_axis(history, last_observed.clip(min=0), axis=0)
    filled = np.where(last_observed >= 0, previous, statistics.fill)
    scale = statistics.scale
    normalized_threshold = (threshold / scale).astype(np.float32)
    excess = np.maximum(filled - threshold, 0) / scale

    features = np.stack(
        (
            filled / scale,
            np.minimum(filled, threshold) / scale,
            excess,
            history_observed & (history > threshold),
            history_observed,
            np.broadcast_to(normalized_threshold, history.shape),
        ),
        axis=-1,
    ).astype(np.float32)
    return features, normalized_threshold


class LevelWindows:
    """Dataset protocol used by PyTorch DataLoader and by NumPy audit tools."""

    def __init__(self, values, observed, statistics, origins, window, rolling=None, state=None):
        self.values = values
        self.observed = observed
        self.statistics = statistics
        self.state = state
        self.history = window.history
        self.horizon = window.horizon
        self.rolling_thresholds, self.rolling_status = rolling if rolling is not None else (None, None)
        self.origins = origins
        if self.rolling_status is not None:
            self.origins = origins[np.any(self.rolling_status[origins] > 0, axis=1)]
        self.dropped_threshold_origins = len(origins) - len(self.origins)

    def thresholds_at(self, origins):
        """Return raw thresholds and their availability for the requested origins."""
        if self.rolling_thresholds is not None:
            return self.rolling_thresholds[origins], self.rolling_status[origins]
        shape = np.shape(origins) + self.statistics.threshold.shape
        return (
            np.broadcast_to(self.statistics.threshold, shape),
            np.broadcast_to(self.statistics.available.astype(np.uint8), shape),
        )

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        origin = int(self.origins[index])
        history_slice = slice(origin + 1 - self.history, origin + 1)
        target_slice = slice(origin + 1, origin + 1 + self.horizon)
        if self.state is not None:
            sample = {"x": self.state.features[history_slice], "origin_idx": np.int64(origin)}
            if target_slice.stop <= len(self.state.transitions):
                valid = self.observed[target_slice] & self.statistics.available
                target = np.where(valid, self.values[target_slice] / self.statistics.scale, 0.0)
                sample.update(
                    y=target.astype(np.float32),
                    valid=valid,
                    gamma=self.state.features[target_slice, :, 2],
                    pairs=self.state.transitions[target_slice],
                )
            return sample

        history = self.values[history_slice]
        history_observed = self.observed[history_slice]
        statistics = self.statistics

        threshold, threshold_status = self.thresholds_at(origin)
        features, normalized_threshold = level_features(history, history_observed, statistics, threshold)
        truth = self.values[target_slice]
        valid = self.observed[target_slice] & (threshold_status > 0)
        target = np.where(valid, truth / statistics.scale, 0).astype(np.float32)
        return {
            "x": features,
            "y": target,
            "event": valid & (truth > threshold),
            "valid": valid,
            "threshold": normalized_threshold,
            "origin_idx": np.int64(origin),
        }


@dataclass(frozen=True)
class DatasetSplits:
    windows: dict
    bounds: dict
    statistics: TrainingStatistics
    variable_ids: tuple
    columns: np.ndarray
    segment_count: int


def build_datasets(series: SeriesData, window: WindowConfig, *, hmm_iterations=None,
                   ewma_alpha=0.2, mean_scale=False) -> DatasetSplits:
    total, width = series.values.shape
    if window.target_cols is None:
        columns = np.arange(width, dtype=np.int64)
        values = series.values
        observed = series.observed
    else:
        columns = np.asarray(window.target_cols, dtype=np.int64)
        if (
            columns.ndim != 1
            or not columns.size
            or np.any((columns < 0) | (columns >= width))
            or len(set(columns)) != len(columns)
        ):
            raise ValueError(f"target columns must be unique indices in [0, {width})")
        values = series.values[:, columns]
        observed = series.observed[:, columns]

    train_end = int(total * window.train_fraction)
    val_end = train_end + int(total * window.val_fraction)
    if not 0 < train_end < val_end < total:
        raise ValueError("the configured split leaves an empty partition")
    bounds = {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, total)}
    scale_quantile = 0.50 if hmm_iterations is not None else 0.90
    stats = fit_training_statistics(
        values[:train_end], observed[:train_end], window.quantile,
        scale_quantile=None if mean_scale else scale_quantile,
    )
    if not stats.available.any():
        raise ValueError("the selected columns have no observed training values")

    segment_ids = _segment_ids(series)
    state = None
    if hmm_iterations is not None:
        from data_provider.hmm_features import build_state_data

        if window.threshold_mode != "fixed":
            raise ValueError("Use a fixed external reference for HMM runs. Rolling is a baseline.")
        state = build_state_data(
            values, observed, segment_ids, train_end, stats.scale, hmm_iterations, ewma_alpha,
        )
    rolling = None
    if window.threshold_mode == "rolling":
        rolling = fit_rolling_thresholds(
            values, observed & stats.available, segment_ids, window.quantile,
            window.rolling_steps, window.rolling_min_coverage, window.rolling_carry_steps,
        )

    windows = {}
    for name, (start, end) in bounds.items():
        origins = np.arange(
            max(window.history - 1, start - 1), end - window.horizon, window.stride,
            dtype=np.int64,
        )
        continuous = (
            segment_ids[origins + 1 - window.history] == segment_ids[origins + window.horizon]
        )
        windows[name] = LevelWindows(values, observed, stats, origins[continuous], window,
                                     rolling, state)
    return DatasetSplits(
        windows,
        bounds,
        stats,
        tuple(series.variable_ids[index] for index in columns),
        columns,
        int(segment_ids[-1]) + 1,
    )
