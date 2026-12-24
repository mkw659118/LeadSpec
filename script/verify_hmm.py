"""Train and compare on both networks, or independently check archived runs.

From E:/Memo: python -m script.verify_hmm --device auto
To skip training: python -m script.verify_hmm --runs <run_dir> <run_dir> ...
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import run_train
from configs.DualBranchConfig import PROJECT_ROOT
from exp.exp_dual_branch import _write_metrics
from exp.exp_metrics_level import evaluate
from exp.hmm_alerts import alert_probabilities, window_metrics


def check_state(directory, archive):
    """Recompute paths and fusion from persisted arrays, independently of the GRUs."""
    p = archive["origin_gamma"].astype(np.float64)
    survival = np.ones_like(p)
    for h in range(archive["prediction"].shape[1]):
        a = archive["enter_probability"][:, h].astype(np.float64)
        b = archive["stay_probability"][:, h]
        if not ((a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)).all():
            raise ValueError("invalid transition probability")
        p = (1 - p) * a + p * b
        np.testing.assert_allclose(p, archive["state_probability"][:, h], atol=2e-6)
        np.testing.assert_allclose(survival * a, archive["first_entry"][:, h], atol=2e-6)
        survival *= 1 - a
    np.testing.assert_allclose(survival, archive["no_entry"], atol=2e-6)
    p = archive["state_probability"]
    fused = (1 - p) * archive["regular_mean"] + p * archive["high_mean"]
    np.testing.assert_allclose(fused, archive["prediction"], rtol=2e-6, atol=1e-9)
    if "probability" in archive:
        with np.load(directory / "calibration.npz") as cal:
            expected = alert_probabilities(archive, cal["weights"])
        np.testing.assert_allclose(expected, archive["probability"], atol=2e-6)


def verify(directory, references):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with np.load(directory / "predictions.npz", allow_pickle=False) as pack:
        data = dict(pack)
    dataset, variant = str(data["dataset_id"]), str(data["variant"])
    if config["window"].get("threshold_mode", "fixed") != "fixed":
        raise ValueError("Only fixed external thresholds are comparable")
    keys = ("threshold", "truth", "valid", "columns", "origin_idx", "origin_observed", "origin_value")
    if dataset not in references:
        references[dataset] = {key: data[key] for key in keys}
        references[dataset]["sha256"] = config["file_sha256"]
    reference = references[dataset]
    if reference["sha256"] != config["file_sha256"]:
        raise ValueError(f"Dataset changed for {dataset}")
    for key in keys:
        np.testing.assert_array_equal(data[key], reference[key], err_msg=f"{dataset} {key}")
    if variant == "hmm_residual":
        check_state(directory, data)
    rows = evaluate(data, alert_thresholds=data.get("alert_thresholds"))
    with (directory / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        saved = list(csv.DictReader(handle))
    if len(saved) != len(rows):
        raise ValueError("Unexpected forecast horizon")
    for row, previous in zip(rows, saved):
        for k, value in row.items():
            if value is None:
                if previous[k] != "":
                    raise ValueError(f"Expected empty metric {k} in {directory}")
            else:
                np.testing.assert_allclose(value, float(previous[k]), rtol=1e-7, atol=1e-12)

    warnings = window_metrics(None, data)
    by_score = {item["score"]: item for item in warnings}
    primary = by_score["forecast_over_p95"]
    valid = data["valid"]
    q = data["threshold"][:, None, :]
    high = (q > 0) & valid & (data["truth"] > q)
    error = np.abs(data["prediction"] - data["truth"])
    if not np.isfinite(error[valid]).all():
        raise FloatingPointError("Invalid forecast")
    best = None
    if (directory / "validation.csv").exists():
        with (directory / "validation.csv").open(encoding="utf-8") as f:
            best = min(csv.DictReader(f), key=lambda v: float(v["validation_final_step_mae"]))
    meta = {"dataset": dataset, "variant": variant, "seed": int(data["seed"]),
            "ablation": config["run"].get("ablation", "none"),
            "flow_loss": config["run"].get("flow_loss") if variant == "hmm_residual" else None}
    result = {
        **meta, "best_epoch": int(best["epoch"]) if best else None,
        "windows": len(error), "horizon": len(rows), "columns": error.shape[2],
        "all_mae": float(error[valid].mean()),
        "all_rmse": float(np.sqrt(np.mean(error[valid] ** 2))),
        "high_mae": float(error[high].mean()) if high.any() else None,
        "last_mae": rows[-1]["mae"], "last_rmse": rows[-1]["rmse"],
        "last_high_mae": rows[-1]["high_mae"], "last_first_recall": rows[-1]["first_cross_recall"],
        "last_high_recall": rows[-1]["recall"], "last_fpr": rows[-1]["fpr"],
        "last_brier": rows[-1]["brier"], "window_ap": primary["ap"],
        "episode_recall_at_3pct": primary["episode_recall"], "mean_lead": primary["mean_lead"],
        "raw_entry_ap": by_score.get("latent_first_entry", {}).get("ap"),
        "directory": directory.name,
    }
    return result, [{**meta, **v, "directory": directory.name} for v in warnings]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, help="Run directories to verify without training")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "hmm_validation")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--flow-loss", choices=("huber", "mse"), default="huber")
    parser.add_argument("--with-ablation", action="store_true", help="Also retrain without residuals")
    args = parser.parse_args()
    directories = args.runs or []
    if not directories:
        for name in ("abilene", "geant"):
            variants = [("persistence", "none"), ("dual_full_attention", "none"),
                        ("hmm_residual", "none")]
            if args.with_ablation:
                variants.append(("hmm_residual", "no_residual"))
            for variant, ablation in variants:
                run = run_train.main([
                    "--mode", "train", "--dataset", name, "--variant", variant,
                    "--device", args.device, "--epochs", str(args.epochs),
                    "--patience", str(args.patience), "--batch-size", str(args.batch_size),
                    "--seed", str(args.seed), "--flow-loss", args.flow_loss,
                    "--ablation", ablation, "--output-dir", str(args.output_dir),
                ])
                directories.append(Path(run["directory"]))

    results, warnings, references = [], [], {}
    for directory in directories:
        row, details = verify(directory, references)
        results.append(row)
        warnings.extend(details)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_metrics(args.output_dir / "comparison.csv", results)
    _write_metrics(args.output_dir / "warning_comparison.csv", warnings)


if __name__ == "__main__":
    main()
