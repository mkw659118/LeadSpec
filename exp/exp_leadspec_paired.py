"""Complete the LeadSpec pairs without ever calling the full test-split trainer."""
from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg, LeadSpecTemporalConfig as temporal
from exp import exp_leadspec_backbone_data as ds
from exp import exp_leadspec_backbone_train as train
from exp import exp_leadspec_temporal as study
from exp.exp_leadspec_backbones import split_shard, device_name


OUTPUT = cfg.ROOT / "results" / "leadspec_paired" / "full"
EXTRA = ("NLinear", "iTransformer", "HMformer", "PMDformer")
MODELS = ("DLinear", "PatchTST", *EXTRA, "TQD")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def source(name):
    return (temporal.OUTPUT if name in temporal.MODELS else cfg.OUTPUT) / "full"


def protocol():
    key, record, _ = study.plan(False)
    references = {"leadspec_backbones": record["reference"], "leadspec_temporal": key}
    for name, expected in references.items():
        info = read(cfg.ROOT / "results" / name / "full" / "protocol.json")
        if info["signature"] != expected or info["protocol"]["smoke"]:
            raise ValueError("Incompatible original experiment: " + name)
    spec = dict(reference=references, models=list(MODELS), folds=[list(pair) for pair in cfg.FOLDS],
                fit="three forward training folds, mean four coefficients",
                test=list(cfg.SPLITS[1:]), replay=record["replay"], metrics=record["metrics"],
                code=hashlib.sha256(Path(__file__).read_text(encoding="utf-8-sig").encode()).hexdigest())
    return dict(protocol=spec, signature=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest())


def partitions(name):
    return [(name, d, h, s) for h in cfg.HORIZONS for d in cfg.DATASETS for s in cfg.SEEDS]


def fit_oof(job, dest, device, key):
    name, network, h, _ = job
    if name not in EXTRA:
        raise ValueError("Existing calibrated jobs are read-only")
    forecasts = {}
    with study.temporal_factory() if name in temporal.MODELS else nullcontext():
        for start, end in cfg.FOLDS:
            if not 0 < start - cfg.VALID_LENGTH < start < end <= cfg.SPLITS[0]:
                raise ValueError("Calibration must finish before outer validation")
            forecasts["oof_%d" % start] = train.get_split(
                job, dest, start - cfg.VALID_LENGTH, start, end, device, False, key)
    return ds.calibration(network, h, forecasts)


def finish(job, device, spec):
    name, network, h, seed = job
    if name not in EXTRA:
        raise ValueError("Do not replace existing results")
    original = source(name)
    src = train.folder(original, job)
    dest = train.folder(OUTPUT, job)
    key = spec["signature"]
    ref = spec["protocol"]["reference"][original.parent.name]
    if not (src / "complete.json").exists():
        return "waiting"
    base = train.check_job(original, job, ref)
    fingerprint = ds.digest(src / "complete.json")
    if (dest / "complete.json").exists():
        row = read(dest / "complete.json")
        if (row["source"] != fingerprint or row["signature"] != key or row["job"] != list(job)
                or row["aligned"] != ds.digest(dest / "aligned.npz")):
            raise ValueError("Invalid cached pair: " + str(dest))
        return "reused"
    # No outer truth, validation forecasts or test predictions enter the fit.
    folds = fit_oof(job, dest, device, key)
    coef = folds.mean(axis=0)
    if folds.shape != (len(cfg.FOLDS), 4) or not np.isfinite(folds).all():
        raise ValueError("Invalid LeadSpec weights")
    with np.load(src / "windows.npz", allow_pickle=False) as z:
        raw = z["base"]
        corrected = ds.apply_readout(network, h, raw, coef)
        _, _, _, truth, valid = ds.test_grid(network, h)
        np.testing.assert_array_equal(truth, z["truth"])
    metrics, times, y, cal = ds.score(truth, corrected, valid)
    raw_metrics, raw_times, raw_y, pred = ds.score(truth, raw, valid)
    np.testing.assert_array_equal(times, raw_times)
    np.testing.assert_array_equal(raw_y, y)
    np.testing.assert_array_equal(times, np.arange(cfg.SPLITS[2] - cfg.SPLITS[1]))
    with np.load(src / "aligned.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["truth"], y)
        np.testing.assert_array_equal(z["target"], times + cfg.SPLITS[1])
        np.testing.assert_array_equal(z["base"], pred)
    for k in cfg.METRICS:
        np.testing.assert_allclose(base["metrics"]["base"][k], raw_metrics[k], rtol=1e-10, atol=1e-12)
    train.save_arrays(dest / "aligned.npz", target=times + cfg.SPLITS[1], truth=y, base=pred,
                      calibrated=cal, coef=coef, fold_coef=folds)
    train.write_json(dest / "complete.json", dict(
        job=list(job), signature=key, source=fingerprint, source_signature=ref,
        metrics=dict(base=raw_metrics, calibrated=metrics), aligned=ds.digest(dest / "aligned.npz"),
        fold_meta=[ds.digest(dest / ("split_%d" % cut) / "meta.json") for cut, _ in cfg.FOLDS]))
    return "paired"


def run(args):
    torch.set_num_threads(1)
    spec = protocol()
    if args.study_stage == "plan":
        print(json.dumps(spec, indent=2))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "protocol.lock"), timeout=90):
        path = OUTPUT / "protocol.json"
        if not path.exists():
            train.write_json(path, spec)
        elif read(path) != spec:
            raise ValueError("Different pairing protocol")
    if args.study_stage in ("report", "verify"):
        from exp.exp_leadspec_paired_report import report
        return report(OUTPUT, spec, verify=args.study_stage == "verify")
    i, count = split_shard(args.study_shard)
    if count > len(cfg.SEEDS):
        raise ValueError("Shard by seed with no empty workers")
    for model in ([args.pair_model] if args.pair_model else EXTRA):
        device = device_name(args.device)
        jobs = [j for j in partitions(model) if j[3] in cfg.SEEDS[i::count]]
        tag = f"{model}_{i}_{count}"
        status = OUTPUT / (tag + ".json")
        done = pending = 0
        def update(stage, job=None, **kw):
            train.write_json(status, dict(stage=stage, current=job, pid=os.getpid(),
                             time=datetime.now().isoformat(timespec="seconds"), device=device,
                             completed=done, waiting=pending, total=len(jobs), **kw))
        with FileLock(str(OUTPUT / (tag + ".lock")), timeout=0):
            job = None
            try:
                for job in jobs:
                    update("running", job)
                    label = "_".join(map(str, job))
                    with FileLock(str(OUTPUT / (label + ".lock")), timeout=600):
                        result = finish(job, device, spec)
                    done += result != "waiting"
                    pending += result == "waiting"
                    print(f"[{done}/{len(jobs)}]", *job, result, flush=True)
                update("waiting" if pending else "complete")
            except BaseException as exc:
                update("interrupted", job, error=repr(exc))
                raise
    if not args.pair_model and count == 1:
        from exp.exp_leadspec_paired_report import report
        report(OUTPUT, spec)
