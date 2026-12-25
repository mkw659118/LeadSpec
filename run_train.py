"""Training entry point for LeadSpec and the project's other forecasting models."""

import argparse
import json
from pathlib import Path
import sys


def _paper_request(args):
    return "--mode=leadspec-paper" in args or any(
        a == "--mode" and b == "leadspec-paper" for a, b in zip(args, args[1:])
    )


# Dispatch before the legacy imports so the server bundle needs only paper dependencies.
if __name__ == "__main__" and _paper_request(sys.argv[1:]):
    from exp.leadspec_paper.cli import main as paper_main
    raise SystemExit(paper_main(sys.argv[1:]))


import numpy as np

from configs.DualBranchConfig import (
    CALIBRATED_VARIANTS, DATASET_FILES, PROJECT_ROOT, TIME_FREQUENCY_VARIANTS,
    V4_ABLATIONS, V4_TARGET_COLS, WindowConfig, dataset_spec,
)
from configs.LeadSpecConfig import NAME as LEADSPEC, STAGES as LEADSPEC_STAGES, normalize_args
from configs.LeadSpecARCConfig import MODE as ARC_MODE, NAME as ARC_NAME, VARIANTS as ARC_NAMES, normalize_arc
from configs.SASCConfig import NAME as SASC, DEFAULTS as SASC_DEFAULTS, normalize_sasc
from data_provider.DS_multivariate_level import build_datasets
from data_provider.series_source import load_series
from exp.exp_dual_branch import audit_summary, run_once
from exp.exp_metrics_level import evaluate


def get_experiment_name(config):
    name = f"{config.dataset}-{config.variant}-seed{config.seed}"
    if config.variant in (LEADSPEC, SASC, ARC_NAME):
        return f"{name}-L{config.history}-H{config.horizon}"
    if config.variant == "hmm_residual":
        return f"{name}-{config.flow_loss}-{config.ablation}"
    if config.variant in TIME_FREQUENCY_VARIANTS:
        name = f"{name}-L{config.history}-H{config.horizon}-{config.ablation}"
        if config.variant == "selective_lasc":
            name += "-" + config.gate_rule
    if config.threshold_mode == "rolling":
        return f"{name}-rolling{config.rolling_steps}"
    return name


def run_experiments(config, spec, window, datamodule, summary):
    import torch

    from modules.DualBranchForecast import VARIANTS, ForecastModel

    if config.variant not in ("persistence", "hmm_residual", *TIME_FREQUENCY_VARIANTS) and config.variant not in VARIANTS:
        raise ValueError(f"Unknown model variant: {config.variant}")
    if min(config.epochs, config.patience, config.batch_size, config.hidden_size, config.rounds) < 1:
        raise ValueError("epochs, patience, batch size, hidden size and rounds must be positive")
    if not np.isfinite(config.lr) or config.lr <= 0:
        raise ValueError("learning rate must be finite and positive")
    for name, partition in summary["partitions"].items():
        if not partition["windows"] or not partition["valid_final_step"]:
            raise ValueError(f"{name} has no scorable final-step targets")

    device_name = config.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    results = []
    for run_id in range(config.rounds):
        round_config = argparse.Namespace(**vars(config))
        round_config.seed = config.seed + run_id
        torch.manual_seed(round_config.seed)
        model = None
        if config.variant == "hmm_residual":
            from modules.HMMResidualForecast import HMMResidualForecast

            model = HMMResidualForecast(config.horizon, config.hidden_size, config.ablation).to(device)
        elif config.variant in TIME_FREQUENCY_VARIANTS:
            from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast

            # From scratch, reproduce the time-only baseline's initialization and dropout stream.
            fit_time = config.variant == "continuous_lasc" and not config.time_checkpoint
            model = AdaptiveTrafficForecast(config.horizon, config.hidden_size,
                                            "time" if fit_time else config.ablation,
                                            selective=config.variant == "selective_lasc",
                                            continuous=config.variant == "continuous_lasc" and not fit_time,
                                            gate_rule=config.gate_rule).to(device)
        elif config.variant != "persistence":
            model = ForecastModel(config.horizon, config.hidden_size, config.variant).to(device)

        result = run_once(
            round_config, spec, window, datamodule, summary, model,
            device, get_experiment_name(round_config),
        )
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))

    if len(results) == 1:
        return results[0]

    metrics = {}
    for key in ("mae", "rmse", "high_mae", "underestimate", "overestimate", "ap", "brier"):
        values = [result["metrics"][key] for result in results if result["metrics"][key] is not None]
        if values:
            metrics[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    print(json.dumps({"rounds": len(results), "metrics": metrics}, indent=2, allow_nan=False))
    return results


def run(config):
    if config.mode == "leadspec-paired":
        from exp.exp_leadspec_paired import run as run_paired
        return run_paired(config)
    if config.mode == "leadspec-temporal":
        from exp.exp_leadspec_temporal_queue import run as run_temporal
        return run_temporal(config)
    if config.mode == "leadspec-backbones":
        from exp.exp_leadspec_backbones import run as run_backbones
        return run_backbones(config)
    if config.mode == "leadspec-shared":
        if config.study_stage == "guard":
            from exp.exp_leadspec_guard import run as study_guard
            return study_guard(config)
        from exp.exp_leadspec_shared import run as study_shared
        return study_shared(config)
    if config.mode == "leadspec-response":
        from exp.exp_leadspec_response import run as study_response
        return study_response(config)
    if config.mode == ARC_MODE or config.variant == ARC_NAME:
        from exp.exp_leadspec_arc import run as run_arc
        return run_arc(config)
    if config.mode == "lead-study":
        from exp.exp_lead_distance import run as run_lead_study
        return run_lead_study(config)
    if config.mode == "weight-study":
        from exp.exp_lead_weight import run as run_weight_study
        return run_weight_study(config)
    if config.mode == "calibration-study":
        if config.study_stage == "schedule":
            from exp.exp_calibration_schedule import run as check_weights
            return check_weights(config.output_dir)
        if config.study_stage == "attribution":
            from exp.exp_calibration_attribution import run as check_averaging
            return check_averaging(config.output_dir)
        from exp.exp_calibration_study import run as run_calibration_study
        return run_calibration_study(config)
    if config.mode == "spectral-study":
        if config.study_stage == "diagnostics":
            from exp.exp_spectral_diagnostics import run as inspect_response
            return inspect_response(config.output_dir)
        if config.study_stage == "mechanism":
            from exp.exp_spectral_mechanism import run as check_response
            return check_response(config.output_dir)
        from exp.exp_spectral_study import run as run_spectral_study
        return run_spectral_study(config)
    if config.mode == "sasc" or config.variant == SASC:
        from exp.exp_sasc import run as run_sasc

        return run_sasc(config)
    if config.mode == "leadspec" or config.variant == LEADSPEC:
        from exp.exp_leadspec import run as run_leadspec

        return run_leadspec(config)
    if config.mode == "lasc-study":
        if config.study_stage.startswith("pgsc6-full"):
            from exp.exp_pgsc6_water import run
            return run(config.study_stage, config.study_shard)
        if config.study_stage in ("pgsc-compact", "pgsc-compact-fit", "pgsc-compact-test"):
            from exp.exp_pgsc_compact import run
            return run(config.study_stage, config.study_shard)
        if config.study_stage in ("pgsc-lite", "pgsc-lite-fit", "pgsc-lite-test"):
            from exp.exp_pgsc_lite import run
            return run(config.study_stage, config.study_shard)
        if config.study_stage in ("pgsc-main", "pgsc-main-roll", "pgsc-main-fit", "pgsc-main-test"):
            from exp.exp_pgsc_folds import run
            return run(config.study_stage, config.study_shard)
        from exp.exp_lasc_supplement import run_study
        return run_study(config)
    if config.mode == "compare":
        from exp.exp_metrics_level import compare_fixed_high

        if config.reference_predictions is None or config.predictions is None:
            raise SystemExit("--reference-predictions and --predictions are required for compare mode")
        with np.load(config.reference_predictions, allow_pickle=False) as ref:
            with np.load(config.predictions, allow_pickle=False) as candidate:
                rows = compare_fixed_high(ref, candidate)
        print(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False))
        return rows

    if config.mode == "evaluate":
        if config.predictions is None:
            raise SystemExit("--predictions is required for evaluate mode")
        with np.load(config.predictions, allow_pickle=False) as archive:
            predictions = dict(archive)
        rows = evaluate(predictions, alert_thresholds=predictions.pop("alert_thresholds", None))
        print(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False))
        return rows

    if config.time_checkpoint and config.variant not in CALIBRATED_VARIANTS:
        raise ValueError("A frozen time checkpoint requires a calibrated variant")
    if config.gate_rule != "dual" and config.variant != "selective_lasc":
        raise ValueError("--gate-rule is specific to the previous selective_lasc model")
    if config.variant in CALIBRATED_VARIANTS and (config.ablation != "none" or config.stride != 1
                                                 or config.threshold_mode != "fixed"):
        raise ValueError("LASC uses contiguous single-flow forecasts with fixed threshold mode")
    if config.variant in TIME_FREQUENCY_VARIANTS:
        if config.history < 2:
            raise ValueError("Time-frequency models need at least two history samples")
        if config.ablation not in ("none", *V4_ABLATIONS):
            raise ValueError("Select a V4 ablation for adaptive_v4")
        if config.data_path is None and config.target_cols is None:
            config.target_cols = V4_TARGET_COLS.get(config.dataset)
    elif config.ablation in V4_ABLATIONS:
        raise ValueError(f"--ablation {config.ablation} requires --variant adaptive_v4")
    spec = dataset_spec(config)
    window = WindowConfig(
        history=config.history,
        horizon=config.horizon,
        stride=config.stride,
        train_fraction=config.train_fraction,
        val_fraction=config.val_fraction,
        quantile=config.quantile,
        target_cols=config.target_cols,
        threshold_mode=config.threshold_mode,
        rolling_steps=config.rolling_steps,
        rolling_min_coverage=config.rolling_min_coverage,
        rolling_carry_steps=config.rolling_carry_steps,
    )
    series = load_series(spec)
    if config.variant == "hmm_residual":
        datamodule = build_datasets(
            series, window, hmm_iterations=config.hmm_iterations, ewma_alpha=config.ewma_alpha,
        )
    elif config.variant in TIME_FREQUENCY_VARIANTS:
        datamodule = build_datasets(series, window, mean_scale=True)
        if config.variant in CALIBRATED_VARIANTS and len(datamodule.columns) != 1:
            raise ValueError("Choose one OD column with --target-cols for LASC")
        if config.variant in CALIBRATED_VARIANTS and datamodule.segment_count != 1:
            raise ValueError("LASC requires a regular series. Keep missing rows with their masks.")
    else:
        datamodule = build_datasets(series, window)
    summary = audit_summary(series, datamodule)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if config.mode == "train":
        return run_experiments(config, spec, window, datamodule, summary)
    return summary


def _target_columns(value):
    try:
        return tuple(int(column.strip()) for column in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use comma-separated, zero-based column indices") from error


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="LeadSpec and multi-variable level forecasting",
        epilog="New LeadSpec: --mode leadspec-arc --study-stage full. Legacy LeadSpec: --mode train --variant LeadSpec --dataset abilene --horizon 5 --seed 2026. "
               "Paper grid: --mode leadspec --study-stage full. Read-only replay: --mode leadspec --study-stage archive.",
    )
    parser.add_argument("--task", choices=("dual-branch",), help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("audit", "train", "evaluate", "compare", "leadspec", ARC_MODE, "leadspec-response", "leadspec-shared", "leadspec-backbones", "leadspec-temporal", "leadspec-paired", "sasc", "lasc-study", "spectral-study", "calibration-study", "weight-study", "lead-study"), default="audit")
    parser.add_argument("--pair-model", choices=("NLinear", "iTransformer", "HMformer", "PMDformer"),
                        help="Complete missing LeadSpec calibration fits for this frozen backbone")
    parser.add_argument("--workers", type=int, default=1, help="Independent CPU workers in leadspec-backbones mode")
    parser.add_argument("--temporal-model", choices=("HMformer", "PMDformer", "NLinear"),
                        help="Resume just this model in the existing full temporal experiment")
    parser.add_argument("--sasc-beta", type=float, default=SASC_DEFAULTS.beta, help="Stability strength for --variant SASC")
    parser.add_argument("--sasc-c", type=float, default=SASC_DEFAULTS.c, help="Response scale for --variant SASC")
    parser.add_argument("--study-stage", default="plan",
                        help="LeadSpec stages: " + ", ".join(LEADSPEC_STAGES) +
                             ". Shared study mode also accepts leadspec-full, datp-main, pgsc-main, "
                             "pgsc-lite, pgsc-compact and pgsc6-full. Spectral-study: plan, full, verify, report, mechanism, diagnostics. "
                             "Calibration-study: plan, full, verify, report, attribution, schedule. "
                             "Weight-study: plan, full, verify, report. "
                             "Lead-study: plan, train, full, measure, verify, report. "
                             "LeadSpec-backbones: prepare, plan, smoke, full (default), verify, report.")
    parser.add_argument("--study-shard", default="0/1", help="Zero-based worker number/count for study training")
    parser.add_argument("--dataset", choices=tuple(DATASET_FILES), default="abilene")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--target-cols", type=_target_columns,
                        help="Zero-based indices. Time-frequency models default to Abilene 12 or GEANT 1.")
    parser.add_argument("--csv-header", action="store_true")
    parser.add_argument("--mat-key", default="data")
    parser.add_argument("--time-axis", type=int, default=0)
    parser.add_argument("--zero-is-missing", action="store_true")
    parser.add_argument("--timestamps-path", type=Path)
    parser.add_argument("--observation-mask-path", type=Path)
    parser.add_argument("--sampling-minutes", type=float)
    parser.add_argument("--unit")
    parser.add_argument("--history", type=int, default=36)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--threshold-mode", choices=("fixed", "rolling"), default="fixed")
    parser.add_argument("--rolling-steps", type=int, default=144, help="Trailing window in data steps")
    parser.add_argument("--rolling-min-coverage", type=float, default=0.8)
    parser.add_argument("--rolling-carry-steps", type=int, default=24)
    parser.add_argument("--variant", default="dual_full_attention",
                        help="LeadSpec uses the frozen TQD and lead-time-aware spectral calibration. "
                             "The previous continuous_lasc variant is also available.")
    parser.add_argument("--time-checkpoint", type=Path,
                        help="Reuse a time-only best.pt as the frozen backbone for LASC")
    parser.add_argument("--gate-rule", choices=("dual", "gain", "aligned"), default="dual",
                        help="Selective LASC: 8 states (aligned), 16 states (gain) or dual comparator (dual).")
    parser.add_argument("--hmm-iterations", type=int, default=30)
    parser.add_argument("--ewma-alpha", type=float, default=0.2)
    parser.add_argument("--flow-loss", choices=("huber", "mse"), default="huber",
                        help="Regression loss for hmm_residual only. adaptive_v4 uses masked L1.")
    parser.add_argument("--ablation", choices=("none", "no_residual", "no_bias", "no_soft", *V4_ABLATIONS),
                        default="none", help="Model-specific ablation for hmm_residual or adaptive_v4")
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--progress", choices=("auto", "on", "off"), default="auto",
        help="Show training progress bars in interactive terminals, always, or never",
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rounds", type=int, default=1, help="Independent runs using consecutive seeds")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "dual_branch")
    parser.add_argument("--predictions", type=Path, help="Saved predictions for evaluation or comparison")
    parser.add_argument("--reference-predictions", type=Path, help="Fixed-threshold predictions for comparison")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    supplied = {token.split("=", 1)[0] for token in argv if token.startswith("--")}
    try:
        if args.pair_model and args.mode != "leadspec-paired":
            raise ValueError("--pair-model requires --mode leadspec-paired")
        if args.mode == "leadspec-paired":
            allowed = {"--mode", "--study-stage", "--pair-model", "--device", "--study-shard"}
            if supplied - allowed:
                raise ValueError("Fixed paired protocol. Unsupported options: " + str(sorted(supplied - allowed)))
            if "--study-stage" not in supplied:
                args.study_stage = "full"
            if args.study_stage not in ("plan", "full", "report", "verify"):
                raise ValueError("Use plan, full, report or verify")
            if args.study_stage != "full" and (args.pair_model or "--study-shard" in supplied):
                raise ValueError("Use the full stage to select a worker")
            return args
        if args.temporal_model and args.mode != "leadspec-temporal":
            raise ValueError("--temporal-model requires --mode leadspec-temporal")
        if args.mode == "leadspec-temporal":
            allowed = {"--mode", "--study-stage", "--output-dir", "--device", "--temporal-model"}
            if supplied - allowed:
                raise ValueError("Fixed temporal protocol. Unsupported options: " + str(sorted(supplied - allowed)))
            if "--study-stage" not in supplied:
                args.study_stage = "full"
            if args.study_stage not in ("plan", "smoke", "full", "verify", "report"):
                raise ValueError("Use plan, smoke, full, verify or report")
            if args.temporal_model and args.study_stage != "full":
                raise ValueError("--temporal-model requires the full study stage")
            if "--output-dir" not in supplied:
                args.output_dir = PROJECT_ROOT / "results" / "leadspec_temporal"
            # Select CUDA when available for the isolated transformer workers.
            if args.device == "auto" and args.temporal_model not in ("HMformer", "PMDformer"):
                args.device = "cpu"
            return args
        if args.mode == "leadspec-backbones":
            from configs.LeadSpecBackbonesConfig import OUTPUT
            allowed = {"--mode", "--study-stage", "--study-shard", "--output-dir", "--device", "--workers"}
            if supplied - allowed:
                raise ValueError("Fixed backbone protocol. Unsupported options: " + str(sorted(supplied - allowed)))
            if "--study-stage" not in supplied:
                args.study_stage = "full"
            if args.study_stage not in ("prepare", "plan", "smoke", "full", "verify", "report"):
                raise ValueError("Use prepare, plan, smoke, full, verify or report")
            if "--output-dir" not in supplied:
                args.output_dir = OUTPUT
            if args.workers < 1:
                raise ValueError("--workers must be positive")
            return args
        if "--workers" in supplied:
            raise ValueError("--workers requires --mode leadspec-backbones")
        del args.workers
        if args.mode in ("leadspec-response", "leadspec-shared"):
            if supplied - {"--mode", "--study-stage", "--output-dir"}:
                raise ValueError(args.mode + " accepts --mode, --study-stage and --output-dir only")
            stages = ["plan", "validate", "lock", "full", "verify"]
            if args.mode == "leadspec-shared":
                stages.append("guard")
            if args.study_stage not in stages:
                raise ValueError("Choose one of " + ", ".join(stages))
            if "--output-dir" not in supplied:
                args.output_dir = PROJECT_ROOT / "results" / args.mode.replace("-", "_")
            return args
        if args.mode == ARC_MODE or args.variant.lower() in ARC_NAMES:
            return normalize_arc(args, supplied)
        if args.mode == "lead-study":
            if supplied - {"--mode", "--study-stage", "--output-dir"}:
                raise ValueError("lead-study accepts --mode, --study-stage and --output-dir only")
            if args.study_stage not in ("plan","train","full","measure","verify","report"):
                raise ValueError("Unknown lead study stage")
            if "--output-dir" not in supplied:
                args.output_dir = PROJECT_ROOT / "results" / "leadspec_lead_study"
            return args
        if args.mode == "weight-study":
            if supplied - {"--mode", "--study-stage", "--output-dir"}:
                raise ValueError("weight-study only accepts --mode, --study-stage and --output-dir")
            if args.study_stage not in ("plan", "full", "verify", "report"):
                raise ValueError("Weight study stages: plan, full, verify, report")
            if "--output-dir" not in supplied:
                args.output_dir = PROJECT_ROOT / "results" / "leadspec_weight_study"
            return args
        if args.mode == "calibration-study":
            if supplied - {"--mode", "--study-stage", "--output-dir"}:
                raise ValueError("calibration-study uses a fixed grid. Only --study-stage and --output-dir are supported.")
            if args.study_stage not in ("plan", "full", "verify", "report", "attribution", "schedule"):
                raise ValueError("Calibration study stages: plan, full, verify, report, attribution, schedule")
            if "--output-dir" not in supplied:
                args.output_dir = PROJECT_ROOT / "results" / "calibration_study"
            return args
        if args.mode == "spectral-study":
            if supplied - {"--mode", "--study-stage", "--output-dir"}:
                raise ValueError("spectral-study uses a fixed grid. Only --study-stage and --output-dir are supported.")
            if args.study_stage not in ("plan", "full", "verify", "report", "mechanism", "diagnostics"):
                raise ValueError("Spectral study stages: plan, full, verify, report, mechanism, diagnostics")
            if "--output-dir" not in supplied:
                args.output_dir = PROJECT_ROOT / "results" / "spectral_study"
            return args
        if args.mode == "sasc" or args.variant.lower() == "sasc":
            return normalize_sasc(args, supplied)
        if supplied & {"--sasc-c", "--sasc-beta"}:
            raise ValueError("--sasc-c and --sasc-beta require SASC")
        return normalize_args(args, supplied)
    except ValueError as error:
        parser.error(str(error))


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if _paper_request(args):
        from exp.leadspec_paper.cli import main as paper_main
        return paper_main(args)
    return run(_parse_args(args))


if __name__ == "__main__":
    main()
