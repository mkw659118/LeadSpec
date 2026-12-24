"""Dataset presets and window settings for the shared forecasting entry point."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data_provider.series_source import DatasetSpec


PROJECT_ROOT = Path(__file__).resolve().parents[1]
V4_ABLATIONS = ("fixed", "global", "time", "spread", "fixedband")
CALIBRATED_VARIANTS = ("continuous_lasc", "selective_lasc")
TIME_FREQUENCY_VARIANTS = ("adaptive_v4", *CALIBRATED_VARIANTS)
# Zero-based OD indices matching the single-flow DATP-Net comparison files.
V4_TARGET_COLS = {"abilene": (12,), "abilene_raw": (12,), "geant": (1,)}
ABILENE_FILE = ("Abilene", "Abilene_12_12_3000.csv")
DATASET_FILES = {
    "abilene": ABILENE_FILE,
    "abilene_raw": ABILENE_FILE,  # Keep the original CLI alias after the file rename.
    "geant": ("Geant", "Geant_23_23_3000.csv"),
    "seattle": ("Seattle", "Seattle.mat"),
    "seattle_single": ("Seattle", "Seattle_single.csv"),
}


@dataclass(frozen=True)
class WindowConfig:
    history: int = 36
    horizon: int = 6
    stride: int = 1
    train_fraction: float = 0.7
    val_fraction: float = 0.1
    quantile: float = 0.95
    target_cols: tuple | None = None
    threshold_mode: str = "fixed"
    rolling_steps: int = 144
    rolling_min_coverage: float = 0.8
    rolling_carry_steps: int = 24

    def __post_init__(self):
        if min(self.history, self.horizon, self.stride) < 1:
            raise ValueError("history, horizon and stride must be positive")
        if not 0 < self.train_fraction or not 0 < self.val_fraction:
            raise ValueError("train and validation fractions must be positive")
        if not self.train_fraction + self.val_fraction < 1:
            raise ValueError("train and validation fractions must sum to less than one")
        if not 0 < self.quantile < 1:
            raise ValueError("quantile must be between zero and one")
        if self.threshold_mode not in ("fixed", "rolling"):
            raise ValueError("threshold_mode must be fixed or rolling")
        if self.rolling_steps < 1 or self.rolling_carry_steps < 0:
            raise ValueError("rolling steps must be positive and carry steps non-negative")
        if not 0 < self.rolling_min_coverage <= 1:
            raise ValueError("rolling min coverage must be in (0, 1]")


def dataset_spec(args):
    """Resolve dataset-specific defaults and explicit command-line overrides."""
    default_path = PROJECT_ROOT.joinpath("datasets", *DATASET_FILES[args.dataset])
    sampling_minutes, unit = args.sampling_minutes, args.unit
    # The published realOD columns are source-major. Do not relabel custom inputs.
    if args.dataset in ("abilene", "abilene_raw") and args.data_path is None:
        if sampling_minutes is None:
            sampling_minutes = 5.0
        if unit is None:
            unit = "100 bytes / 5 minutes"
    return DatasetSpec(
        dataset_id=args.dataset,
        path=args.data_path or default_path,
        mat_key=args.mat_key,
        time_axis=args.time_axis,
        has_header=args.csv_header,
        zero_is_missing=args.zero_is_missing,
        timestamps_path=args.timestamps_path,
        sampling_minutes=sampling_minutes,
        unit=unit,
        observation_mask_path=args.observation_mask_path,
    )
