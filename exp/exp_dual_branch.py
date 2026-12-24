"""Training, validation and result export for dual-branch forecasts."""

import csv
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from uuid import uuid4

import numpy as np

from configs.DualBranchConfig import CALIBRATED_VARIANTS, TIME_FREQUENCY_VARIANTS


def audit_summary(series, splits):
    partition_summary = {}
    for name, windows in splits.windows.items():
        final_step = windows.origins + windows.horizon
        values = windows.values[final_step]
        threshold, threshold_status = windows.thresholds_at(windows.origins)
        valid = (
            windows.observed[final_step] & splits.statistics.available & (threshold_status > 0)
        )
        partition = {
            "bounds": splits.bounds[name],
            "windows": len(windows),
            "valid_final_step": int(valid.sum()),
            "high_final_step": int((valid & (threshold > 0) & (values > threshold)).sum()),
        }
        if windows.rolling_thresholds is not None:
            partition.update(
                dropped_threshold_origins=windows.dropped_threshold_origins,
                fresh_thresholds=int(np.count_nonzero(threshold_status == 1)),
                carried_thresholds=int(np.count_nonzero(threshold_status == 2)),
                unavailable_thresholds=int(np.count_nonzero(threshold_status == 0)),
            )
        partition_summary[name] = partition
    summary = {
        "dataset": series.dataset_id,
        "raw_shape": series.values.shape,
        "selected_variables": len(splits.columns),
        "usable_training_variables": int(splits.statistics.available.sum()),
        "observed_entries": int(series.observed.sum()),
        "zero_observations": int((series.observed & (series.values == 0)).sum()),
        "has_timestamps": series.timestamps is not None,
        "sampling_minutes": series.sampling_minutes,
        "unit": series.unit,
        "segments": splits.segment_count,
        "partitions": partition_summary,
    }
    state = splits.windows["train"].state
    if state is not None:
        summary["state_features"] = {
            "layout": ["log_flow", "observed", "gamma", "residual", "delta_log_flow"],
            "fitted_columns": int(state.parameters["active"].sum()),
            "train_rows": len(state.transitions),
            "reference_only": "fixed training quantile",
        }
    return summary


def _write_metrics(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _origin_data(windows, origins):
    stats = windows.statistics
    targets = origins[:, None] + np.arange(1, windows.horizon + 1)
    threshold, threshold_status = windows.thresholds_at(origins)
    return {
        "origin_idx": origins,
        "truth": windows.values[targets],
        "valid": windows.observed[targets] & stats.available & (threshold_status[:, None, :] > 0),
        "threshold": threshold,
        "threshold_status": threshold_status,
        "fixed_threshold": stats.threshold,
        "scale": stats.scale,
        "origin_value": windows.values[origins],
        "origin_observed": windows.observed[origins],
    }


def _batch_inputs(batch, device):
    return batch["x"].to(device), batch["threshold"].to(device)


def _predict(model, loader, windows, device, *, point_only=False):
    import torch

    collected = {}
    if model is not None:
        model.eval()
    stats = windows.statistics
    origins = []
    with torch.inference_mode():
        for batch in loader:
            batch_origins = batch["origin_idx"].numpy()
            origins.append(batch_origins)
            if model is None:
                current = batch["x"][:, -1, :, 0].numpy()
                output = {"prediction": np.broadcast_to(
                    current[:, None, :], (len(current), windows.horizon, current.shape[1])
                )}
            elif windows.state is not None:
                raw = model(batch["x"].to(device))
                output = {"prediction": raw["prediction"].cpu().numpy()}
                if not point_only:
                    for key in ("state_probability", "enter_probability", "stay_probability",
                                "first_entry", "no_entry"):
                        output[key] = raw[key].cpu().numpy()
                    output["origin_gamma"] = batch["x"][:, -1, :, 2].numpy()
                    output["regular_mean"] = raw["mu_regular"].cpu().numpy() * stats.scale
                    output["high_mean"] = raw["mu_high"].cpu().numpy() * stats.scale
            else:
                x, threshold = _batch_inputs(batch, device)
                raw = model(x, threshold)
                output = {"prediction": raw["prediction"].cpu().numpy()}
                if "spectral_weight" in raw and not point_only:
                    for key in ("baseline", "correction", "point_adjustment", "aligned_adjustment"):
                        output[key] = raw[key].cpu().numpy() * stats.scale
                    output["spectral_weight"] = raw["spectral_weight"].cpu().numpy()
                if "gate" in raw and not point_only:
                    for key in ("baseline", "correction", "proposed", "flat"):
                        output[key] = raw[key].cpu().numpy() * stats.scale
                    for key in ("gate", "time_gate", "state"):
                        output[key] = raw[key].cpu().numpy()
                if "tau" in raw and not point_only:
                    for key in ("baseline", "correction"):
                        output[key] = raw[key].cpu().numpy() * stats.scale
                    for key in ("tau", "effective_samples"):
                        output[key] = raw[key].cpu().numpy()
                if "event_logits" in raw:
                    output["probability"] = raw["event_logits"].sigmoid().cpu().numpy()
                if "mu_regular" in raw:
                    output["regular_mean"] = raw["mu_regular"].cpu().numpy() * stats.scale
                    origin_threshold, _ = windows.thresholds_at(batch_origins)
                    output["high_mean"] = (
                        raw["excess"].cpu().numpy() * stats.scale + origin_threshold[:, None, :]
                    )
            output["prediction"] = output["prediction"] * stats.scale
            for key, array in output.items():
                collected.setdefault(key, []).append(array)
    result = _origin_data(windows, np.concatenate(origins))
    result.update({key: np.concatenate(arrays, axis=0) for key, arrays in collected.items()})
    return result


def _fit(model, loaders, splits, args, device, output_dir):
    import torch
    from tqdm import tqdm

    from modules.DualBranchForecast import forecast_loss

    use_state = splits.windows["train"].state is not None
    if use_state:
        from modules.HMMResidualForecast import state_loss
    optimizer_cls = torch.optim.AdamW if use_state else torch.optim.Adam
    use_v4 = args.variant in TIME_FREQUENCY_VARIANTS
    optimizer_kwargs = {"weight_decay": 1e-4} if use_v4 else {}
    optimizer = optimizer_cls(model.parameters(), lr=args.lr, **optimizer_kwargs)
    if use_v4:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=8, threshold=1e-3,
        )
    best_mae = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history = []
    checkpoint = output_dir / "best.pt"
    train_loader = loaders["train"]
    progress_mode = getattr(args, "progress", "auto")
    disable_progress = {"auto": None, "on": False, "off": True}[progress_mode]
    for epoch in range(1, args.epochs + 1):
        model.train()
        with tqdm(
            total=len(train_loader),
            desc=f"Epoch {epoch}/{args.epochs}",
            unit="batch",
            dynamic_ncols=True,
            disable=disable_progress,
        ) as progress:
            for batch in train_loader:
                if not batch["valid"].any():
                    progress.update()
                    continue
                target = batch["y"].to(device)
                valid = batch["valid"].to(device)
                optimizer.zero_grad(set_to_none=True)
                if use_state:
                    loss = state_loss(
                        model(batch["x"].to(device)), target, valid, batch["gamma"].to(device),
                        batch["pairs"].to(device), args.flow_loss, soft=args.ablation != "no_soft",
                    )
                else:
                    x, threshold = _batch_inputs(batch, device)
                    output = model(x, threshold)
                    if use_v4:
                        loss = torch.nn.functional.l1_loss(output["prediction"][valid], target[valid])
                    else:
                        loss = forecast_loss(output, target, batch["event"].to(device), valid, threshold)
                if not torch.isfinite(loss):
                    raise FloatingPointError("training loss is non-finite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                progress.update()

            progress.set_postfix_str("validating")
            val = _predict(model, loaders["val"], splits.windows["val"], device, point_only=True)
            valid = val["valid"][:, -1]
            if not valid.any():
                raise ValueError("validation has no scored targets at the last forecast step")
            errors = val["prediction"][:, -1][valid] - val["truth"][:, -1][valid]
            if not np.isfinite(errors).all():
                raise FloatingPointError("validation contains non-finite predictions")
            mae = float(np.abs(errors).mean())
            if use_v4:
                scheduler.step(mae)
            history.append({"epoch": epoch, "validation_final_step_mae": mae})
            if mae < best_mae:
                best_mae = mae
                best_epoch = epoch
                stale_epochs = 0
                torch.save(model.state_dict(), checkpoint)
            else:
                stale_epochs += 1

            early_stop = stale_epochs >= args.patience
            status = " | early stop" if early_stop else ""
            progress.set_postfix_str(f"val_mae={mae:.6g}, best_epoch={best_epoch}{status}")
            if progress.disable:
                print(
                    f"Epoch {epoch} validation MAE (step {args.horizon}) {mae:.6g} | "
                    f"best epoch {best_epoch}{status}",
                    flush=True,
                )
        if early_stop:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    _write_metrics(output_dir / "validation.csv", history)
    return best_epoch


def run_once(args, spec, window, splits, summary, model, device, experiment_name):
    import torch
    from torch.utils.data import DataLoader

    from exp.exp_metrics_level import evaluate, select_alert_thresholds

    loaders = {
        name: DataLoader(
            windows, batch_size=args.batch_size, shuffle=(name == "train"),
            generator=torch.Generator().manual_seed(args.seed),
        )
        for name, windows in splits.windows.items()
    }
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{experiment_name}-{uuid4().hex[:8]}"
    output_dir = args.output_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    config = {
        "source": asdict(spec),
        "window": asdict(window),
        "run": vars(args),
        "device": str(device),
        "file_sha256": _file_hash(spec.path),
        "audit": summary,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    np.savez_compressed(
        output_dir / "training_statistics.npz",
        **vars(splits.statistics), columns=splits.columns, variable_ids=splits.variable_ids,
    )
    state = splits.windows["train"].state
    if state is not None:
        np.savez_compressed(output_dir / "hmm.npz", **state.parameters)
    best_epoch = None
    if args.variant in CALIBRATED_VARIANTS and args.time_checkpoint:
        from exp.exp_selective_lasc import load_time

        best_epoch = load_time(model, args.time_checkpoint, args, splits)
    elif model is not None:
        best_epoch = _fit(model, loaders, splits, args, device, output_dir)
    if args.variant == "continuous_lasc":
        from exp.exp_continuous_lasc import fit_continuous

        if not args.time_checkpoint:
            from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast

            backbone = model.temporal
            model = AdaptiveTrafficForecast(args.horizon, args.hidden_size, continuous=True).to(device)
            model.temporal = backbone
        fit_continuous(model, splits, device, output_dir)
    elif args.variant == "selective_lasc":
        from exp.exp_selective_lasc import fit_selective

        fit_selective(model, splits, device, output_dir)

    validation = _predict(model, loaders["val"], splits.windows["val"], device)
    test = _predict(model, loaders["test"], splits.windows["test"], device)
    if state is not None:
        from exp.hmm_alerts import calibrate_alerts

        calibration, alert = calibrate_alerts(validation, test)
        np.savez_compressed(output_dir / "calibration.npz", **calibration)
    else:
        alert = select_alert_thresholds(validation) if "probability" in validation else None
    rows = evaluate(test, alert_thresholds=alert)
    _write_metrics(output_dir / "metrics.csv", rows)
    if window.threshold_mode == "fixed":
        from exp.hmm_alerts import window_metrics

        _write_metrics(output_dir / "early_warning.csv", window_metrics(validation, test))
    if alert is not None:
        test["alert_thresholds"] = alert
    np.savez_compressed(
        output_dir / "predictions.npz", **test,
        dataset_id=spec.dataset_id, variant=args.variant, seed=args.seed,
        columns=splits.columns, variable_ids=splits.variable_ids,
    )
    return {"directory": str(output_dir.resolve()), "best_epoch": best_epoch, "metrics": rows[-1]}
