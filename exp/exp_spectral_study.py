"""Paired comparison of endpoint filters. Reuses frozen forecasts and all old controls."""
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from configs.LeadSpecConfig import DEFAULTS, SEEDS, TASKS, HORIZONS
from configs.SASCConfig import ARCHIVE, STUDY_DIR as SASC_DIR, C_GRID
from exp import exp_leadspec as ref
from exp.exp_sasc import reference_index, FOLD_DIR
from layers.SpectralAlternatives import KINDS, SpectralFilter
from modules.SpectralAlternatives import SpectralAlternative


def key(kind, c):
    return f"{kind}_c{c:g}"


GRID = {key(k, c): (k, c) for k, c in product(KINDS, C_GRID)}
SOURCES = ("layers/SpectralAlternatives.py", "modules/SpectralAlternatives.py",
           "exp/exp_spectral_study.py", "layers/SASC.py", "configs/SASCConfig.py")


def load(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))


def source_hashes():
    return {**ref.fingerprint(), **{f: ref.sign(ref.ROOT/f) for f in SOURCES}}


def checked_archive():
    index = reference_index()
    info = load(SASC_DIR, "verified")
    if (info["status"] != "pass" or info["new_scores"] != ref.sign(SASC_DIR/"per_seed.csv")
            or info["archived_scores"] != ref.sign(ARCHIVE/"per_seed.csv")
            or info["fit"] != ref.sign(SASC_DIR/"fit.json")):
        raise ValueError("SASC archive does not match its verification record")
    return index


def fit_task(ds, h):
    """Fit only the same four readout coefficients, using three forward folds."""
    records = {s: [] for s in SEEDS}
    q = torch.arange(1, h + 1).float()
    for i, (start, stop) in enumerate(ref.FOLDS):
        x, seen, y, mask, idx, _, scale, saved = ref.get_block(ds, h, i)
        if int(idx[0]) != start or int(idx[-1]) + h != stop or stop > 2100:
            raise ValueError("Calibration time range mismatch")
        ends = {k: SpectralFilter(kind, c=c).smooth(x, q) for k, (kind, c) in GRID.items()}
        for seed, ck in zip(SEEDS, saved):
            if ck["scale"] != scale:
                raise ValueError("Invalid prefix normalization")
            base = ck["pred"].double()
            fold = {}
            for k, value in ends.items():
                z = SpectralFilter.features(x, seen, base, value)
                design = torch.cat((z, z / q[:, None]), -1).numpy()
                w, = ref.six.fit_readouts(design, y, base.numpy(), mask, True, (DEFAULTS.ridge,))
                fold[k] = w.tolist()
            records[seed].append(fold)
    return {ref.code(ds, h, seed): dict(
                folds=folds, weights={k: np.mean([f[k] for f in folds], axis=0).tolist() for k in GRID})
            for seed, folds in records.items()}


def predict(x, seen, q, base, weights, scale, labels):
    """Call the actual inherited calibration forward with one common frozen TQD output."""
    for k in labels:
        kind, c = GRID[k]
        layer = SpectralFilter(kind, c=c)
        layer.coef.copy_(torch.tensor(weights[k], dtype=torch.float64).view(2, 2))
        pred = layer(x, seen, base, q)
        yield k, (pred.numpy() * scale).astype("f")


def validate_task(ds, h, jobs):
    data = ref.backbone.dataset(ds, h)
    x, seen, y, mask = ref.block(data, 2100, 2400, data.factor)
    *_, avg = ref.six.alignment(mask, h, h)
    truth = avg((y * data.factor).astype("f")).astype("f")
    q = torch.arange(1, h + 1).float()
    for seed in SEEDS:
        model = ref.backbone.newnet("TQD").eval().requires_grad_(False)
        model.load_state_dict(ref.backbone.load((ds, h, seed))["tqd"])
        base = model(x, seen, q)[0].double()
        w = jobs[ref.code(ds, h, seed)]["weights"]
        for k, p in predict(x, seen, q, base, w, data.factor, GRID):
            yield dict(dataset=ds, horizon=h, seed=seed, variant=k, targets=len(truth),
                       **ref.prior.vals(ref.prior.metrics(truth, avg(p).astype("f"))))


def select(validation):
    """No test input. Rank by mean validation NRMSE, with NMAE as tie breaker."""
    rows = {(r["dataset"], r["horizon"], r["seed"], r["variant"]):
            (r["NRMSE"], r["NMAE"]) for r in validation}
    expected = {(ds, h, s, k) for (ds, h), s, k in product(TASKS, SEEDS, GRID)}
    if set(rows) != expected or len(rows) != len(validation) or not np.isfinite(list(rows.values())).all():
        raise ValueError("Invalid validation grid")
    means = {str(h): {k: np.mean([v for (_, hh, _, name), v in rows.items()
                                  if hh == h and k == name], axis=0).tolist() for k in GRID}
             for h in HORIZONS}
    choices = {h: {kind: min(C_GRID, key=lambda c: scores[key(kind, c)]) for kind in KINDS}
               for h, scores in means.items()}
    ranks = {}
    for strategy in ("default", "selected"):
        values = {h: {kind: scores[key(kind, DEFAULTS.c if strategy == "default" else choices[h][kind])]
                      for kind in KINDS} for h, scores in means.items()}
        pooled = {kind: np.mean([v[kind] for v in values.values()], axis=0).tolist() for kind in KINDS}
        ranks[strategy] = dict(per_h={h: min(v, key=v.get) for h, v in values.items()},
                               pooled=min(pooled, key=pooled.get), means=pooled)
    return dict(c=choices, winners=ranks, metrics=["NRMSE", "NMAE"], validation=means)


def test_labels(selection, h):
    return [k for k, (kind, c) in GRID.items() if c in (DEFAULTS.c, selection["c"][str(h)][kind])]


def evaluate_task(ds, h, jobs, selection, index, out):
    x, seen, y, mask, idx, nets, scale, _ = ref.get_block(ds, h, DEFAULTS.folds)
    if not mask.all() or len(y) != 601-h:
        raise ValueError("Unexpected evaluation windows")
    truth = (y * scale).astype("f")
    q = torch.arange(1, h+1).float()
    labels = test_labels(selection, h)
    for seed, net in zip(SEEDS, nets):
        tag = ref.code(ds, h, seed)
        w = {k: jobs[tag]["weights"][k] for k in labels}
        checkpoint = dict(tqd=net.state_dict(), weights=w, scale=float(scale),
                          dataset=ds, horizon=h, seed=seed)
        torch.save(checkpoint, out/"checkpoints"/(tag+".pt"))
        keep = dict(truth=truth, indices=idx.numpy())
        with np.load(index[tag], allow_pickle=False) as old:
            for name in keep:
                np.testing.assert_array_equal(keep[name], old[name])
            for condition, prefix in (("clean", ""), ("block", "block_")):
                xx, ss = (x, seen) if not prefix else ref.six.missing(x, seen, idx, "block", seed)
                base = net(xx, ss, q)[0].double()
                np.testing.assert_array_equal((base.numpy()*scale).astype("f"), old[prefix+"TQD"])
                for k, p in predict(xx, ss, q, base, w, scale, labels):
                    if not prefix and seed == SEEDS[0]:
                        model = SpectralAlternative.from_checkpoint(checkpoint, *GRID[k])
                        np.testing.assert_array_equal(p, (model(xx, ss, q).numpy()*scale).astype("f"))
                    keep[prefix+k] = p
                    yield dict(dataset=ds, horizon=h, seed=seed, variant=k, condition=condition,
                               windows=len(y), targets=600, **ref.prior.vals(ref.prior.score(ds, truth, p)))
        np.savez_compressed(out/"windows"/(tag+".npz"), **keep)


@torch.no_grad()
def run(args):
    out = Path(args.output_dir).resolve()
    stage = args.study_stage
    plan = dict(model="spectral-study", config=asdict(DEFAULTS), tasks=TASKS, seeds=SEEDS,
                filters=KINDS, c_grid=C_GRID, calibration=ref.FOLDS, validation=[2100, 2400],
                test=[2400, 3000], conditions=["clean", "block"], output=str(out),
                selection="Minimize validation mean NRMSE per H, tie break by NMAE. "
                          "Report both c=4 and chosen c. Pool H equally for a single filter.")
    if stage == "plan":
        print(json.dumps(plan, indent=2))
        return plan
    for folder in (ARCHIVE, SASC_DIR, ref.prior.OUT, ref.backbone.OUT, FOLD_DIR,
                   ref.ROOT/"results/pgsc4_full"):
        if folder.resolve() in (out, *out.parents):
            raise ValueError("Read-only historical results: " + str(folder))
    torch.set_num_threads(1)
    if stage == "full":
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Use a fresh output directory or --study-stage verify")
        index = checked_archive()
        for name in ("windows", "checkpoints"):
            (out/name).mkdir(parents=True)
        ref.write_json(out/"plan.json", plan)
        jobs, validation, results = {}, [], []
        for ds, h in TASKS:
            jobs.update(fit_task(ds, h))
            validation.extend(validate_task(ds, h, jobs))
            print("Validated", ds, h, len(SEEDS), "seeds", flush=True)
        ref.write_json(out/"fit.json", dict(jobs=jobs, sources=source_hashes()))
        ref.prior.save(out/"validation_per_seed.csv", validation)
        selection = select(validation)
        ref.write_json(out/"selection.json", selection)
        print("Locked on validation", selection["c"], selection["winners"], flush=True)
        for ds, h in TASKS:
            results.extend(evaluate_task(ds, h, jobs, selection, index, out))
            print("Evaluated", ds, h, len(SEEDS), "seeds", flush=True)
        ref.prior.save(out/"per_seed.csv", results)
    from exp.exp_spectral_report import verify, report
    status = verify(out)
    if stage in ("report", "full"):
        report(out)
    return status
