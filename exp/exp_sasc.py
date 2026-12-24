"""Paired SASC calibration study. No fitting or updating TQD or historical controls."""
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from configs.SASCConfig import ARCHIVE, BETA_GRID, C_GRID, DEFAULTS, NAME, SEEDS, TASKS
from exp import exp_leadspec as ref
from exp.exp_pgsc_folds import OUT as FOLD_DIR
from layers.SASC import SASCCalibration
from modules.SASC import SASC

# Axis sweeps are one-factor changes, never a search over the test table.
C_NAMES = {c: NAME if c == DEFAULTS.c else f"c{c:g}" for c in C_GRID}
BETA_NAMES = {b: NAME if b == DEFAULTS.beta else f"beta{b:g}" for b in BETA_GRID}
COLUMNS = {k: ref.COLS[k] for k in ("no_level", "no_anchor", "no_inverse")}
CONTROLS = ("fixed_sasc", *COLUMNS)
VARIANTS = (NAME, *CONTROLS, *ref.RESPONSE_GRID, *(v for v in BETA_NAMES.values() if v != NAME),
            *ref.RIDGE_GRID, "last1", "last2")


def reference_index():
    """Only accept the original experiment and its signed window files."""
    evidence = json.loads((ARCHIVE / "evaluation.json").read_text(encoding="utf8"))
    checks = json.loads((ARCHIVE / "verified.json").read_text(encoding="utf8"))
    if checks["status"] != "pass" or checks["fit"] != evidence["fit"] or (
            checks["scores"] != evidence["files"]["per_seed.csv"]):
        raise ValueError("Unverified reference results")
    for name, digest in {**evidence["files"], "fit.json": checks["fit"]}.items():
        if ref.sign(ARCHIVE / name) != digest:
            raise ValueError("Changed reference: " + name)
    ref.load_fit(ARCHIVE)
    result = {}
    for row in ref.read(ARCHIVE / "manifest.csv"):
        tag = ref.code(row["dataset"], int(row["horizon"]), int(row["seed"]))
        path = ARCHIVE / "windows" / (tag + ".npz")
        if path.name != row["file"] or ref.sign(path) != row["sha256"] or tag in result:
            raise ValueError("Duplicate or inconsistent archived windows: " + tag)
        result[tag] = path
    if len(result) != len(TASKS) * len(SEEDS):
        raise ValueError("Incomplete reference archive")
    return result


def filters(x, q, params, full):
    layer = SASCCalibration(params.history, params.c, params.beta)
    cache = {NAME: layer.smooth(x, q)}
    if full:
        cache["fixed_sasc"] = layer.smooth(x, q, fixed=True)
        for k, c in ref.RESPONSE_GRID.items():
            cache[k] = SASCCalibration(params.history, c, params.beta).smooth(x, q)
        for beta, k in BETA_NAMES.items():
            if k != NAME:
                cache[k] = SASCCalibration(params.history, params.c, beta).smooth(x, q)
    return cache


def features(x, seen, base, q, cache):
    # Same [u1,u2,u1/h,u2/h] design and missing-observation fallback as LeadSpec.
    z = {}
    for key, end in cache.items():
        pair = SASCCalibration.features(x, seen, base, end)
        z[key] = torch.cat((pair, pair / q[:, None]), dim=2).numpy()
    if len(cache) > 1:
        for key, columns in COLUMNS.items():
            z[key] = z[NAME][:, :, columns]
    return z


def fit_task(ds, h, seeds, params, full):
    """The saved prefix forecasts are the only base forecasts needed for fitting."""
    folds = {seed: [] for seed in seeds}
    q = torch.arange(1, h+1).float()
    for i, (start, end) in enumerate(ref.FOLDS):
        x, seen, y, mask, idx, _, scale, saved = ref.get_block(ds, h, i, seeds)
        if int(idx[0]) != start or int(idx[-1]) + h != end or end > 2100:
            raise ValueError("Invalid calibration interval")
        cache = filters(x, q, params, full)
        for seed, ck in zip(seeds, saved):
            if ck["scale"] != scale:
                raise ValueError("Mismatched normalization")
            base = ck["pred"].double()
            estimates = {}
            for key, design in features(x, seen, base, q, cache).items():
                sweep = full and key == NAME
                penalties = (params.ridge, *ref.RIDGE_GRID.values()) if sweep else (params.ridge,)
                fits = ref.six.fit_readouts(design, y, base.numpy(), mask, True, penalties)
                estimates[key] = fits[0]
                if sweep:
                    estimates.update(zip(ref.RIDGE_GRID, fits[1:]))
            folds[seed].append(estimates)
    jobs = {}
    for seed, stages in folds.items():
        combined = {k: np.mean([r[k] for r in stages], axis=0) for k in stages[0]}
        if full:
            for m in (1, 2):
                combined[f"last{m}"] = np.mean([f[NAME] for f in stages[-m:]], axis=0)
            if set(combined) != set(VARIANTS):
                raise ValueError("Missing SASC variants")
        jobs[ref.code(ds, h, seed)] = {
            "estimates": [{k: v.tolist() for k, v in f.items()} for f in stages],
            "weights": {k: v.tolist() for k, v in combined.items()}}
    return jobs


def predictions(x, seen, q, cache, model, weights, scale):
    live, base = model(x, seen, q, return_base=True)
    z = features(x, seen, base, q, cache)
    result = {}
    for key, w in weights.items():
        pred = np.maximum(0., base.numpy() + z.get(key, z[NAME]) @ np.asarray(w))
        if key == NAME:
            np.testing.assert_allclose(pred, live.numpy(), atol=1e-11, rtol=1e-10)
            pred = live.numpy()
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite " + key)
        result[key] = (pred * scale).astype("f")
    return result, (base.numpy() * scale).astype("f")


def validate_task(ds, h, seeds, jobs, params):
    data = ref.backbone.dataset(ds, h)
    x, seen, y, mask = ref.block(data, 2100, 2400, data.factor)
    *_, avg = ref.six.alignment(mask, h, h)
    truth = avg((y * data.factor).astype("f")).astype("f")
    q = torch.arange(1, h+1).float()
    cache = filters(x, q, params, True)
    for seed in seeds:
        saved = ref.backbone.load((ds, h, seed))
        weights = jobs[ref.code(ds, h, seed)]["weights"]
        model = SASC(params).eval()
        model.tqd.load_state_dict(saved["tqd"])
        model.set_coefficients(weights[NAME])
        preds, _ = predictions(x, seen, q, cache, model, weights, data.factor)
        for label, arr in preds.items():
            yield dict(dataset=ds, horizon=h, seed=seed, variant=label, targets=len(truth),
                       **ref.prior.vals(ref.prior.metrics(truth, avg(arr).astype("f"))))


def select_c(validation):
    """Match the previous equal-budget c sweep, separately per H, beta held at one."""
    choices = {}
    for h in sorted({r["horizon"] for r in validation}):
        means = {}
        for c, tag in C_NAMES.items():
            scores = [r["NRMSE"] for r in validation if r["variant"] == tag and r["horizon"] == h]
            if len(scores) != 2*len(SEEDS) or not np.isfinite(scores).all():
                raise ValueError("Incomplete validation grid")
            means[c] = float(np.mean(scores))
        choices[str(h)] = dict(c=min(means, key=means.get), val_NRMSE=means)
    return choices


def test_task(ds, h, seeds, jobs, params, full, index, out):
    x, seen, y, mask, origins, nets, scale, _ = ref.get_block(ds, h, params.folds, seeds)
    if not mask.all() or len(y) != 601-h:
        raise ValueError("Incomplete test data")
    truth = (y * scale).astype("f")
    q = torch.arange(1, h+1).float()
    cache = filters(x, q, params, full)
    for seed, net in zip(seeds, nets):
        tag = ref.code(ds, h, seed)
        weights = jobs[tag]["weights"]
        model = SASC(params, tqd=net).set_coefficients(weights[NAME]).eval()
        checkpoint = dict(model=NAME, config=asdict(params), state_dict=model.state_dict(),
                          dataset=ds, horizon=h, seed=seed, scale=float(scale))
        torch.save(checkpoint, out / "checkpoints" / (tag + ".pt"))
        keep = {"truth": truth, "indices": origins.numpy()}
        with np.load(index[tag], allow_pickle=False) as old:
            np.testing.assert_array_equal(keep["indices"], old["indices"])
            np.testing.assert_array_equal(truth, old["truth"])
            for cond in (("clean", "block") if full else ("clean",)):
                prefix = "" if cond == "clean" else "block_"
                if prefix:
                    xx, ss = ref.six.missing(x, seen, origins, "block", seed)
                    live, b = model(xx, ss, q, return_base=True)
                    arrs = {NAME: (live.numpy()*scale).astype("f")}
                    base = (b.numpy()*scale).astype("f")
                else:
                    arrs, base = predictions(x, seen, q, cache, model, weights, scale)
                np.testing.assert_array_equal(base, old[prefix + "TQD"])
                for key, arr in arrs.items():
                    keep[prefix + key] = arr
                    yield dict(dataset=ds, horizon=h, seed=seed, variant=key, condition=cond,
                               windows=len(y), targets=600, **ref.prior.vals(ref.prior.score(ds, truth, arr)))
        np.savez_compressed(out / "windows" / (tag + ".npz"), **keep)


@torch.no_grad()
def run(args):
    from exp.exp_sasc_report import report, verify
    stage = args.study_stage if args.mode == "sasc" else args.mode
    full = args.mode == "sasc"
    tasks = TASKS if full else ((args.dataset, args.horizon),)
    seeds = SEEDS if full else tuple(range(args.seed, args.seed + args.rounds))
    params = replace(DEFAULTS, c=args.sasc_c, beta=args.sasc_beta)
    out = Path(args.output_dir).resolve()
    plan = dict(model=NAME, tasks=tasks, seeds=seeds, config=asdict(params),
                jobs=len(tasks)*len(seeds), variants=VARIANTS if full else (NAME,),
                calibration_intervals=ref.FOLDS, archive=str(ARCHIVE), output=str(out))
    if stage in ("plan", "audit"):
        print(json.dumps(plan, indent=2))
        return plan
    for path in (ARCHIVE, ref.prior.OUT, ref.backbone.OUT, FOLD_DIR, ref.ROOT / "results/pgsc4_full"):
        if path.resolve() in (out, *out.parents):
            raise ValueError("Read-only reference archive: " + str(path))
    torch.set_num_threads(1)
    if stage in ("verify", "report"):
        status = verify(out)
        if stage == "report":
            report(out)
        return status
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Existing results protected. Use --study-stage report or a fresh output directory.")
    index = reference_index()
    for subdir in ("windows", "checkpoints"):
        (out / subdir).mkdir(parents=True)
    jobs, validation, results = {}, [], []
    ref.write_json(out / "plan.json", plan)
    for ds, h in tasks:
        jobs.update(fit_task(ds, h, seeds, params, full))
        if full:
            validation.extend(validate_task(ds, h, seeds, jobs, params))
        print("SASC calibration", ds, h, len(seeds), flush=True)
    ref.write_json(out / "fit.json", dict(config=asdict(params), jobs=jobs, reference=ref.fingerprint(),
                   sources={f: ref.sign(ref.ROOT / f) for f in
                            ("layers/SASC.py", "modules/SASC.py", "configs/SASCConfig.py", "exp/exp_sasc.py")}))
    if full:
        ref.prior.save(out / "validation_per_seed.csv", validation)
        ref.write_json(out / "selection.json", select_c(validation))
    for ds, h in tasks:
        results.extend(test_task(ds, h, seeds, jobs, params, full, index, out))
        print("SASC evaluation", ds, h, len(seeds), flush=True)
    ref.prior.save(out / "per_seed.csv", results)
    status = verify(out)
    report(out)
    return status
