"""LeadSpec network experiments using the original, frozen TQD checkpoints."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from configs.LeadSpecConfig import (DEFAULTS, NAME as LABEL, PROJECT_ROOT as ROOT,
                                    RESPONSE_GRID, RIDGE_GRID, SEEDS, TASKS)
from exp import exp_datp_main as backbone
from exp import exp_pgsc6_eval as prior
from exp import exp_pgsc6_variants as six
from exp.exp_datp_main_report import KEYS
from exp.exp_pgsc_folds import FOLDS, block, load_fold
from exp.exp_pgsc_main import rows as read, sign
from layers.LeadSpec import LeadSpecCalibration
from modules.LeadSpec import LeadSpec

BASE = ("TQD", six.LABEL, LABEL)
COLS = {"no_inverse": [0, 1], "fixed_no_inverse": [0, 1], "no_level": [1, 3], "no_anchor": [0, 2]}
CONTROL = (LABEL, "fixed_band", *COLS, "last_only", "time_mean")
SWEEP = (*RESPONSE_GRID, *RIDGE_GRID, "last1", "last2")
NAMES = CONTROL + SWEEP
CONDITIONS = ("clean", "block")
JOBS = len(TASKS) * len(SEEDS)


def code(ds, h, seed):
    return f"{ds}_H{h}_seed{seed}"


def write_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def fingerprint():
    files = (Path(__file__).resolve(), ROOT / "configs/LeadSpecConfig.py", ROOT / "modules/LeadSpec.py",
             ROOT / "layers/LeadSpec.py", ROOT / "layers/TemporalQueryDecoder.py",
             ROOT / "exp/exp_pgsc_folds.py", ROOT / "exp/exp_pgsc6_eval.py",
             ROOT / "exp/exp_pgsc6_variants.py", prior.OUT / "verification.json")
    return {str(f.relative_to(ROOT)): sign(f) for f in files}


def verify_reference():
    """Check the already scored six-coefficient controls before reusing their windows."""
    check = json.loads((prior.OUT / "verification.json").read_text(encoding="utf8"))
    if check["status"] != "pass" or check["scored_jobs"] != len(prior.TASKS) * len(SEEDS):
        raise ValueError("Missing verified comparison results")
    for base, field in ((ROOT, "scripts"), (prior.OUT, "outputs")):
        for name, digest in check[field].items():
            if sign(base / name) != digest:
                raise ValueError("Changed reference file: " + name)
    return {(r["dataset"], int(r["horizon"]), int(r["seed"])): r["sha256"]
            for r in read(prior.OUT / "checks.csv")}


def get_block(ds, h, k, seeds=SEEDS):
    """Read either one forward fold or the test interval. Never update a TQD checkpoint."""
    data = backbone.dataset(ds, h)
    if k < DEFAULTS.folds:
        cut, end = FOLDS[k]
        saved = [load_fold((ds, h, seed), cut) for seed in seeds]
        scale = saved[0]["scale"]
        state = "state"
    else:
        cut, end, scale = 2400, 3000, data.factor
        saved = [backbone.load((ds, h, seed)) for seed in seeds]
        state = "tqd"
    x, seen, y, mask = block(data, cut, end, scale)
    if x.shape[1] != DEFAULTS.history or len(x) != end - cut - h + 1:
        raise ValueError("Unexpected TQD input window grid")
    nets = []
    for ck in saved:
        net = backbone.newnet("TQD").eval().requires_grad_(False)
        net.load_state_dict(ck[state])
        nets.append(net)
    return x, seen, y, mask, torch.arange(cut, cut + len(x)), nets, scale, saved


def candidates(x, q, model, sweep=True):
    # Keep the two residuals identical for the moving-average control.
    widths = (4 * q).long().clamp(1, x.shape[1])
    sums = x.double().log1p().flip(1).cumsum(1)
    data = {LABEL: model.smooth(x, q), "fixed_band": model.smooth(x, q, fixed=True),
            "time_mean": (sums[:, widths - 1] / widths).expm1().clamp_min(0.)}
    if sweep:
        for key, c in RESPONSE_GRID.items():
            data[key] = LeadSpecCalibration(x.shape[1], c).smooth(x, q)
    return data


def designs(x, seen, base, q, cache):
    out = {}
    for name, slow in cache.items():
        u = LeadSpecCalibration.features(x, seen, base, slow)
        out[name] = torch.cat((u, u / q[:, None]), 2).numpy()
    if set(out) == {LABEL}:
        return out
    for name, columns in COLS.items():
        key = "fixed_band" if name == "fixed_no_inverse" else LABEL
        out[name] = out[key][:, :, columns]
    u = out[LABEL]
    out["last_only"] = u[:, :, [0, 2]] + u[:, :, [1, 3]]
    return out


def estimate(z, y, base, mask):
    fitted = {}
    for key, features in z.items():
        sweep = key == LABEL and len(z) > 1
        penalties = (DEFAULTS.ridge, *RIDGE_GRID.values()) if sweep else (DEFAULTS.ridge,)
        vals = six.fit_readouts(features, y, base.numpy(), mask, True, penalties)
        fitted[key] = vals[0]
        if sweep:
            fitted.update(zip(RIDGE_GRID, vals[1:]))
    return fitted


def combine(folds):
    if len(folds) != DEFAULTS.folds:
        raise ValueError("Expected three forward training folds")
    weights = {k: np.mean([row[k] for row in folds], axis=0) for k in folds[0]}
    if set(weights) == {LABEL}:
        return weights
    for m in (1, 2):
        weights[f"last{m}"] = np.mean([row[LABEL] for row in folds[-m:]], axis=0)
    if set(weights) != set(NAMES):
        raise ValueError("Incomplete calibration controls")
    return weights


@torch.no_grad()
def fit_task(ds, h, seeds=SEEDS, *, controls=True):
    q = torch.arange(1, h + 1).float()
    by_seed = {seed: [] for seed in seeds}
    fold_info = []
    layer = LeadSpecCalibration()
    for k in range(DEFAULTS.folds):
        x, s, y, mask, idx, nets, factor, saved = get_block(ds, h, k, seeds)
        if int(idx[-1]) + h > 2100:
            raise ValueError("Inner training fold overlaps held-out data")
        cache = candidates(x, q, layer) if controls else {LABEL: layer.smooth(x, q)}
        fold_info.append(dict(begin=int(idx[0]), end_exclusive=int(idx[-1]) + h, windows=len(x), factor=factor))
        for seed, net, ck in zip(seeds, nets, saved):
            b = net(x, s, q)[0].double()
            torch.testing.assert_close(b, ck["pred"].double(), rtol=0., atol=0.)
            by_seed[seed].append(estimate(designs(x, s, b, q, cache), y, b, mask))
    jobs = {}
    for seed, folds in by_seed.items():
        weights = combine(folds)
        jobs[code(ds, h, seed)] = dict(
            folds=fold_info, estimates=[{k: b.tolist() for k, b in row.items()} for row in folds],
            weights={key: w.tolist() for key, w in weights.items()})
    return jobs


def fit(out):
    meta = dict(version=1, model=LABEL, sources=fingerprint(), default=vars(DEFAULTS),
                variants=NAMES, coef_order=["a1", "a2", "b1", "b2"], jobs={})
    for ds, h in TASKS:
        meta["jobs"].update(fit_task(ds, h))
        print("fit", LABEL, ds, h, len(SEEDS), "seeds", flush=True)
    if len(meta["jobs"]) != JOBS:
        raise ValueError("Incomplete fit")
    write_json(out / "fit.json", meta)


def load_fit(out):
    cfg = json.loads((out / "fit.json").read_text(encoding="utf8"))
    if cfg.get("model") != LABEL or cfg["sources"] != fingerprint():
        raise ValueError("LeadSpec source or recipe changed. Fit again in a new directory.")
    return cfg


def predict(x, s, base, q, live, coefs, cache, clean):
    z = designs(x, s, base, q, cache)
    pred = {k: np.maximum(0., base.numpy() + z.get(k, z[LABEL]) @ np.asarray(coefs[k]))
            for k in (NAMES if clean else CONTROL)}
    np.testing.assert_allclose(pred[LABEL], live.numpy(), rtol=1.e-10, atol=1.e-11)
    pred[LABEL] = live.numpy()
    return pred


@torch.no_grad()
def test(out, checks):
    cfg = load_fit(out)
    folder = out / "windows"
    folder.mkdir(exist_ok=True, parents=True)
    scores, direct, leads, manifest = [], [], [], []
    for ds, h in TASKS:
        x, s, y, mask, idx, nets, scale, _ = get_block(ds, h, DEFAULTS.folds)
        if not mask.all():
            raise ValueError("Incomplete test targets")
        q = torch.arange(1, h + 1).float()
        clean_cache = candidates(x, q, LeadSpecCalibration())
        truth = (y * scale).astype("f")
        for seed, net in zip(SEEDS, nets):
            tag = dict(dataset=ds, horizon=h, seed=seed)
            name = code(ds, h, seed)
            coefs = cfg["jobs"][name]["weights"]
            model = LeadSpec(tqd=net).set_coefficients(coefs[LABEL]).eval()
            src = prior.paths(ds, h) / f"seed{seed}.npz"
            reference = checks[ds, h, seed]
            if sign(src) != reference:
                raise ValueError("Reference predictions changed: " + name)
            keep = {"truth": truth, "indices": idx.numpy()}
            with np.load(src, allow_pickle=False) as ar:
                np.testing.assert_array_equal(ar["truth"], truth)
                np.testing.assert_array_equal(ar["indices"], idx.numpy())
                for condition in CONDITIONS:
                    clean = condition == "clean"
                    prefix = "" if clean else "block_"
                    xx, ss = (x, s) if clean else six.missing(x, s, idx, "block", seed)
                    live, b = model(xx, ss, q, return_base=True)
                    np.testing.assert_array_equal(ar[prefix + "TQD"], (b.numpy() * scale).astype("f"))
                    cache = clean_cache if clean else candidates(xx, q, model.calibration, False)
                    variants = predict(xx, ss, b, q, live, coefs, cache, clean)
                    keys = ("TQD", six.LABEL, "no_phase", "no_energy") + (SWEEP if clean else ())
                    data = {(k if k in BASE else "6_" + k): ar[prefix + k] for k in keys}
                    data.update({k: (p * scale).astype("f") for k, p in variants.items()})
                    for k, pred in data.items():
                        if not np.isfinite(pred).all() or pred.min() < 0:
                            raise ValueError("Invalid output " + name + " " + k)
                        if not k.startswith("6_"):
                            keep[prefix + k] = pred
                        scores.append(dict(**tag, condition=condition, variant=k, windows=len(y),
                                           targets=600, **prior.vals(prior.score(ds, truth, pred))))
                        if clean and k in BASE:
                            direct.append(dict(**tag, variant=k, **prior.vals(prior.metrics(truth, pred))))
                            for i in range(h):
                                metrics = prior.metrics(truth[:, i], pred[:, i])
                                leads.append(dict(**tag, variant=k, lead=i + 1, **prior.vals(metrics)))
            dest = folder / (name + ".npz")
            np.savez_compressed(dest, **keep)
            manifest.append(dict(**tag, file=dest.name, sha256=sign(dest), pgsc6_sha256=reference))
        print("test", LABEL, ds, h, len(SEEDS), "seeds", flush=True)
    files = {}
    for stem, rows in (("per_seed", scores), ("direct", direct), ("lead", leads), ("manifest", manifest)):
        path = out / (stem + ".csv")
        prior.save(path, rows)
        files[path.name] = sign(path)
    write_json(out / "evaluation.json", dict(model=LABEL, fit=sign(out / "fit.json"), files=files))


@torch.no_grad()
def train(config):
    """Fit only the requested model(s) and save a complete, directly loadable state."""
    ds, h = config.dataset, config.horizon
    seeds = tuple(range(config.seed, config.seed + config.rounds))
    out = config.output_dir
    for seed in seeds:
        dest = out / code(ds, h, seed)
        if dest.exists():
            raise FileExistsError(f"{dest} already exists. Select a new --output-dir.")
    jobs = fit_task(ds, h, seeds, controls=False)
    x, s, y, mask, idx, nets, scale, _ = get_block(ds, h, DEFAULTS.folds, seeds)
    if not mask.all():
        raise ValueError("Incomplete test targets")
    q = torch.arange(1, h + 1).float()
    truth = (y * scale).astype("f")
    results = []
    for seed, net in zip(seeds, nets):
        name = code(ds, h, seed)
        job = jobs[name]
        model = LeadSpec(tqd=net).set_coefficients(job["weights"][LABEL]).eval()
        live, baseline = model(x, s, q, return_base=True)
        pred = (live.numpy() * scale).astype("f")
        dest = out / name
        dest.mkdir(parents=True)
        state = dict(model=LABEL, state_dict=model.state_dict(), config=vars(DEFAULTS),
                     scale=float(scale), dataset=ds, horizon=h, seed=seed)
        torch.save(state, dest / "best.pt")
        np.savez_compressed(dest / "predictions.npz", truth=truth, indices=idx.numpy(),
                            TQD=(baseline.numpy() * scale).astype("f"), **{LABEL: pred})
        result = dict(model=LABEL, dataset=ds, horizon=h, seed=seed, output=str(dest),
                      metrics=prior.vals(prior.score(ds, truth, pred)))
        write_json(dest / "metrics.json", result)
        write_json(dest / "fit.json", dict(model=LABEL, sources=fingerprint(), default=vars(DEFAULTS), **job))
        print(json.dumps(result, indent=2))
        results.append(result)
    return results[0] if len(results) == 1 else results


def run(config):
    stage = config.study_stage if config.mode == "leadspec" else config.mode
    out = config.output_dir
    if stage in ("audit", "plan"):
        tasks = TASKS if stage == "plan" else ((config.dataset, config.horizon),)
        seeds = SEEDS if stage == "plan" else tuple(range(config.seed, config.seed + config.rounds))
        info = dict(model=LABEL, tasks=tasks, seeds=seeds, settings=vars(DEFAULTS),
                    jobs=len(tasks) * len(seeds), output=str(out), backbone="frozen TQD")
        print(json.dumps(info, indent=2))
        return info

    torch.set_num_threads(1)
    if stage == "archive":
        from exp.exp_leadspec_archive import replay
        return replay()
    # Reserve all historical sources, including user-supplied output paths inside them.
    from exp.exp_leadspec_archive import ARCHIVE
    from exp.exp_pgsc_folds import OUT as fold_dir
    for protected in (ARCHIVE, prior.OUT, backbone.OUT, fold_dir):
        if protected.resolve() in (out, *out.parents):
            raise ValueError(f"Read-only experiment archive: {protected}")
    # Only create or update a LeadSpec run. Never mix new files into an old study.
    if out.exists() and any(out.iterdir()):
        if stage in ("full", "fit"):
            raise FileExistsError(f"{out} already contains results. Select another --output-dir.")
        if stage != "train":
            load_fit(out)
    if stage == "train":
        return train(config)
    if stage in ("full", "fit", "test", "collect", "validation"):
        checks = verify_reference()
    if stage in ("full", "fit"):
        out.mkdir(parents=True, exist_ok=True)
        fit(out)
    if stage in ("full", "test"):
        test(out, checks)
    if stage in ("full", "collect"):
        from exp.exp_leadspec_collect import collect
        collect(out)
    if stage in ("full", "validation"):
        from exp.exp_leadspec_validation import validate
        validate(out)
    if stage in ("full", "verify"):
        # The independent scorer imports a different project's exp package.
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / "script/verify_leadspec.py"),
                        str(out)], check=True)
    if stage in ("full", "report"):
        from script.report_leadspec import report
        report(out)
    return out
