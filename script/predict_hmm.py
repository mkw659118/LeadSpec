"""Restore an HMM forecast from saved weights and a chronological data prefix."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_provider.DS_multivariate_level import _segment_ids
from data_provider.hmm_features import filter_features
from data_provider.series_source import DatasetSpec, load_series
from exp.hmm_alerts import alert_probabilities
from modules.HMMResidualForecast import HMMResidualForecast


def predict(run_dir, origin=None, data_path=None, device="cpu"):
    """Use observations through the zero-based origin. No future targets are required."""
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    run, source = config["run"], config["source"]
    if run["variant"] != "hmm_residual":
        raise ValueError("Select a saved hmm_residual run")
    if data_path is not None:
        source["path"] = data_path
    for name in ("path", "timestamps_path", "observation_mask_path"):
        if source[name] is not None:
            source[name] = Path(source[name])
    series = load_series(DatasetSpec(**source))
    with np.load(run_dir / "training_statistics.npz") as bundle:
        cols = bundle["columns"]
        scale, q = bundle["scale"], bundle["threshold"]
        if not np.array_equal(np.asarray(series.variable_ids)[cols], bundle["variable_ids"]):
            raise ValueError("Variable identifiers and training columns must agree")
    if series.values.shape[1] != config["audit"]["raw_shape"][1]:
        raise ValueError("Supply data in the original column order and width")
    if origin is None:
        origin = len(series.values) - 1
    if not config["audit"]["partitions"]["val"]["bounds"][1] - 1 <= origin < len(series.values):
        raise ValueError("Use an origin at or beyond the last validation observation")
    stop = origin + 1
    segments = _segment_ids(series)[:stop]
    if stop < run["history"] or segments[-run["history"]] != segments[-1]:
        raise ValueError("Need a complete, time-contiguous input window")
    values, observed = series.values[:stop, cols], series.observed[:stop, cols]
    with np.load(run_dir / "hmm.npz") as params:
        features, _ = filter_features(values, observed, segments, scale, params, run["ewma_alpha"])
    model = HMMResidualForecast(run["horizon"], run["hidden_size"], run["ablation"])
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    with torch.inference_mode():
        raw = model(torch.from_numpy(features[None, -run["history"]:]).to(device))
    output = {name: value.cpu().numpy() for name, value in raw.items()
              if name not in ("enter_logits", "stay_logits")}
    for name in ("prediction", "mu_regular", "mu_high"):
        output[name] = output[name] * scale
    output.update(
        origin_gamma=features[-1:, :, 2], origin_value=values[-1:],
        origin_observed=observed[-1:], threshold=q[None], scale=scale, columns=cols,
        origin_idx=np.array([origin]), target_indices=stop + np.arange(run["horizon"]),
    )
    with np.load(run_dir / "calibration.npz") as bundle:
        if bundle["weights"].size:
            output["probability"] = alert_probabilities(output, bundle["weights"])
    nodes = int(np.sqrt(len(cols)))
    if nodes * nodes == len(cols) and run["target_cols"] is None:
        output["matrix"] = output["prediction"].reshape(1, run["horizon"], nodes, nodes)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--origin", type=int, help="Zero-based index. Defaults to the final row")
    parser.add_argument("--data-path", type=Path, help="Original data with optional appended rows")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save", type=Path, help="New .npz file for the chosen forecast")
    args = parser.parse_args()
    output = predict(args.run_dir, args.origin, args.data_path, args.device)
    if args.save:
        with args.save.open("xb") as handle:
            np.savez_compressed(handle, **output)
    print(json.dumps({
        "origin": int(output["origin_idx"][0]), "target_indices": output["target_indices"].tolist(),
        "shape": output["prediction"].shape, "matrix": getattr(output.get("matrix"), "shape", None),
        "saved": str(args.save) if args.save else None,
    }, indent=2))


if __name__ == "__main__":
    main()
