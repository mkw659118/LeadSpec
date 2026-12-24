"""Load traffic series into a common time × variable representation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    path: Path
    format: str | None = None
    mat_key: str = "data"
    time_axis: int = 0
    has_header: bool = False
    zero_is_missing: bool = False
    timestamps_path: Path | None = None
    sampling_minutes: float | None = None
    unit: str | None = None
    observation_mask_path: Path | None = None


@dataclass(frozen=True)
class SeriesData:
    dataset_id: str
    values: np.ndarray
    observed: np.ndarray
    variable_ids: tuple[str, ...]
    timestamps: np.ndarray | None
    sampling_minutes: float | None
    unit: str | None


def _read_csv(
    path: Path, has_header: bool = False
) -> tuple[np.ndarray, tuple[str, ...] | None]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        columns = tuple(value.strip() for value in next(reader, [])) if has_header else None
        width = len(columns) if columns is not None else None
        rows = []
        for row in reader:
            if width is None:
                width = len(row)
            if not row or len(row) != width:
                raise ValueError(f"{path}: inconsistent CSV width on line {reader.line_num}")
            try:
                rows.append([float(value) if value.strip() else np.nan for value in row])
            except ValueError as exc:
                raise ValueError(f"{path}: non-numeric value on line {reader.line_num}") from exc
    if not rows:
        raise ValueError(f"{path}: expected at least one non-empty data row")
    if columns is not None and (
        any(not name for name in columns) or len(set(columns)) != len(columns)
    ):
        raise ValueError(f"{path}: CSV column names must be non-empty and unique")
    return np.asarray(rows, dtype=np.float64), columns


def _read_mat(path: Path, key: str, time_axis: int) -> np.ndarray:
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise ImportError("MAT input requires SciPy in the active Python environment") from exc

    variables = loadmat(path, variable_names=[key])
    if key not in variables:
        raise ValueError(f"{path}: MAT variable {key!r} was not found")
    values = variables[key]
    if values.dtype.kind not in "fiu" or not values.size:
        raise ValueError(f"{path}: MAT variable {key!r} must be a non-empty real numeric array")
    if not -values.ndim <= time_axis < values.ndim:
        raise ValueError(f"{path}: time_axis={time_axis} is invalid for shape {values.shape}")
    time_first = np.moveaxis(values, time_axis, 0)
    return np.asarray(time_first, dtype=np.float64).reshape(time_first.shape[0], -1, order="C")


def _read_observation_mask(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    mask = np.load(path, allow_pickle=False) if path.suffix.lower() == ".npy" else _read_csv(path)[0]
    if mask.shape != shape or not np.isin(mask, (0, 1)).all():
        raise ValueError(f"{path}: expected a binary observation mask with shape {shape}")
    return mask.astype(bool)


def _read_timestamps(path: Path, count: int) -> np.ndarray:
    """Read a one-column ISO 8601 file or a NumPy datetime/string array."""
    if path.suffix.lower() == ".npy":
        raw = np.load(path, allow_pickle=False)
    else:
        with path.open(encoding="utf-8-sig", newline="") as source:
            raw = np.asarray(list(csv.reader(source, strict=True)))

    if raw.shape not in {(count,), (count, 1)}:
        raise ValueError(f"{path}: expected one timestamp for each of the {count} data rows")
    raw = raw.reshape(count)
    if raw.dtype.kind == "M":
        timestamps = raw.astype("datetime64[ns]")
    elif raw.dtype.kind == "U":
        # NumPy does not retain time zone offsets. Normalize the timestamp first.
        parsed = []
        try:
            for value in raw:
                text = value.strip()
                if text.endswith("Z"):
                    text = text[:-1] + "+00:00"
                timestamp = datetime.fromisoformat(text)
                if timestamp.tzinfo is not None:
                    timestamp = timestamp.astimezone(timezone.utc).replace(tzinfo=None)
                parsed.append(np.datetime64(timestamp, "ns"))
            timestamps = np.asarray(parsed, dtype="datetime64[ns]")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: timestamps must be valid ISO 8601 values") from exc
    else:
        raise ValueError(f"{path}: expected timestamps as ISO 8601 strings or datetime64 values")
    if np.isnat(timestamps).any() or np.any(timestamps[1:] <= timestamps[:-1]):
        raise ValueError(f"{path}: timestamps must be valid and strictly increasing")
    return timestamps


def load_series(spec: DatasetSpec) -> SeriesData:
    """Load all series, preserving the input column order and explicit masks."""
    path = Path(spec.path)
    file_format = (
        path.suffix.lstrip(".") if spec.format in (None, "auto") else spec.format
    ).lower()
    if file_format == "csv":
        if spec.time_axis != 0:
            raise ValueError(f"{path}: CSV input requires time_axis=0")
        values, columns = _read_csv(path, spec.has_header)
    elif file_format == "mat":
        values = _read_mat(path, spec.mat_key, spec.time_axis)
        columns = None
    else:
        raise ValueError(f"{path}: unsupported dataset format {file_format!r}")

    if spec.observation_mask_path is not None:
        observed = _read_observation_mask(Path(spec.observation_mask_path), values.shape)
    else:
        observed = ~np.isnan(values)
        if spec.zero_is_missing:
            observed &= values != 0
    actual = values[observed]
    if not np.isfinite(actual).all() or np.any(actual < 0):
        raise ValueError(f"{path}: observed traffic values must be finite and non-negative")

    timestamps = None
    if spec.timestamps_path is not None:
        timestamps = _read_timestamps(Path(spec.timestamps_path), values.shape[0])
    if spec.sampling_minutes is not None and (
        not np.isfinite(spec.sampling_minutes) or spec.sampling_minutes <= 0
    ):
        raise ValueError("sampling_minutes must be finite and positive")
    variable_ids = columns if columns is not None else tuple(map(str, range(values.shape[1])))
    return SeriesData(
        dataset_id=spec.dataset_id,
        values=values,
        observed=observed,
        variable_ids=variable_ids,
        timestamps=timestamps,
        sampling_minutes=spec.sampling_minutes,
        unit=spec.unit,
    )
