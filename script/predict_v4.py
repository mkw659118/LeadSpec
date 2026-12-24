"""Restore a Memo adaptive_v4 checkpoint and query any set of future leads."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from data_provider.DS_multivariate_level import TrainingStatistics, _segment_ids, level_features
from data_provider.series_source import DatasetSpec, load_series
from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast


def predict(run_dir, origin=None, data_path=None, device="cpu", *, horizon=None, leads=None,
            interval_ratio=1.0, timestamps_path=None, observation_mask_path=None, gate_rule=None):
    """Use only the history ending at origin. A replacement file is already at the new cadence."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    run, source = config["run"], config["source"]
    if run["variant"] not in ("adaptive_v4", "selective_lasc", "continuous_lasc"):
        raise ValueError("Select a saved time-frequency forecasting run")
    if not math.isfinite(interval_ratio) or interval_ratio <= 0:
        raise ValueError("interval_ratio must be finite and positive")
    if leads is not None and horizon is not None:
        raise ValueError("Choose either horizon or leads")
    if leads is None:
        horizon = run["horizon"] if horizon is None else horizon
        leads = range(1, horizon + 1)
    leads = tuple(leads)
    if not leads or not all(isinstance(h, (int, np.integer)) and h > 0 for h in leads):
        raise ValueError("Use one or more positive integer leads")

    if data_path is not None:
        source["path"] = data_path
        if interval_ratio != 1 and source["sampling_minutes"] is not None:
            source["sampling_minutes"] *= interval_ratio
    for key, replacement in [("timestamps_path", timestamps_path),
                             ("observation_mask_path", observation_mask_path)]:
        if replacement is not None:
            source[key] = replacement
        elif data_path is not None and source[key] is not None:
            raise ValueError(f"Supply {key} for the replacement data")
    for key in ("path", "timestamps_path", "observation_mask_path"):
        if source[key] is not None:
            source[key] = Path(source[key])
    series = load_series(DatasetSpec(**source))
    with np.load(run_dir / "training_statistics.npz", allow_pickle=False) as saved:
        cols = saved["columns"]
        if series.values.shape[1] != config["audit"]["raw_shape"][1]:
            raise ValueError("Supply data in the original column order and width")
        if not np.array_equal(np.asarray(series.variable_ids)[cols], saved["variable_ids"]):
            raise ValueError("Variable identifiers and training columns must agree")
        stats = TrainingStatistics(**{key: saved[key] for key in ("threshold", "scale", "fill", "available")})

    if origin is None:
        origin = len(series.values) - 1
    # For a native file, integer ratios can simulate a coarser cadence anchored at origin.
    stride = 1
    if data_path is None:
        if interval_ratio != int(interval_ratio):
            raise ValueError("Provide a resampled --data-path for a non-integer interval ratio")
        stride = int(interval_ratio)
    length = max(2, math.ceil(run["history"] / interval_ratio))
    start = origin - (length - 1) * stride
    if start < 0 or origin >= len(series.values):
        raise ValueError("Need a full history ending at the selected origin")
    segments = _segment_ids(series)
    if segments[start] != segments[origin]:
        raise ValueError("History crosses a gap in timestamps")
    history = slice(start, origin + 1, stride)
    values = series.values[history, :][:, cols]
    observed = series.observed[history, :][:, cols]
    features, _ = level_features(values, observed, stats, stats.threshold)
    if gate_rule is not None and run["variant"] != "selective_lasc":
        raise ValueError("Only selective_lasc supports --gate-rule")
    if gate_rule is not None and (gate_rule == "aligned") != (run.get("gate_rule") == "aligned"):
        raise ValueError("Aligned runs use a different state table. Select a matching checkpoint.")
    model = AdaptiveTrafficForecast(run["horizon"], run["hidden_size"], run["ablation"],
                                    selective=run["variant"] == "selective_lasc",
                                    continuous=run["variant"] == "continuous_lasc",
                                    gate_rule=gate_rule or run.get("gate_rule", "dual"))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    with torch.inference_mode():
        result = model(torch.from_numpy(features[None]).to(device), leads=leads, interval=interval_ratio)
    output = {key: value.cpu().numpy() for key, value in result.items()}
    for key in ("prediction", "baseline", "correction", "proposed", "flat",
                "point_adjustment", "aligned_adjustment"):
        if key in output:
            output[key] = output[key] * stats.scale
    native_steps = np.asarray(leads) * interval_ratio
    output.update(
        origin_idx=np.array([origin]), target_indices=origin + stride * np.asarray(leads),
        leads=np.asarray(leads), native_steps=native_steps,
        extrapolated=(native_steps < 1) | (native_steps > run["horizon"]),
        scale=stats.scale, columns=cols, available=stats.available,
        history_observed=observed.any(axis=0),
    )
    nodes = math.isqrt(len(cols))
    if nodes * nodes == len(cols) and run["target_cols"] is None:
        output["matrix"] = output["prediction"].reshape(1, len(leads), nodes, nodes)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--origin", type=int, help="Last observed row, zero-based")
    parser.add_argument("--data-path", type=Path, help="Replacement data at the requested cadence")
    parser.add_argument("--timestamps-path", type=Path)
    parser.add_argument("--observation-mask-path", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gate-rule", choices=("dual", "gain", "aligned"),
                        help="Override the saved LASC gate decision rule without refitting.")
    query = parser.add_mutually_exclusive_group()
    query.add_argument("--horizon", type=int)
    query.add_argument("--leads", type=int, nargs="+")
    parser.add_argument("--interval-ratio", type=float, default=1.,
                        help="Current sampling period divided by the training period")
    parser.add_argument("--save", type=Path, help="New .npz file")
    options = vars(parser.parse_args())
    save = options.pop("save")
    result = predict(**options)
    if save:
        with save.open("xb") as handle:
            np.savez_compressed(handle, **result)
    print(json.dumps({
        "origin": int(result["origin_idx"][0]), "target_indices": result["target_indices"].tolist(),
        "shape": result["prediction"].shape, "matrix": getattr(result.get("matrix"), "shape", None),
        "gate": result["gate"][0, :, 0].tolist() if "gate" in result else None,
        "spectral_weight": result["spectral_weight"][0, :, 0].tolist() if "spectral_weight" in result else None,
        "extrapolated_leads": result["leads"][result["extrapolated"]].tolist(),
        "saved": str(save) if save else None,
    }, indent=2))


if __name__ == "__main__":
    main()
