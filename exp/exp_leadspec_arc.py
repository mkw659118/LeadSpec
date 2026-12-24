"""LeadSpec-ARC. Reuse the paper's frozen temporal outputs and forward-fold fits."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from configs.LeadSpecARCConfig import (
    DEFAULTS, NAME, MODE, OLD, PROJECT_ROOT as ROOT, REFERENCE, SEEDS,
    RESPONSE_GRID, RIDGE_GRID, TASKS,
)
from exp import exp_leadspec as old
from exp.exp_pgsc_folds import cache as fold_path
from exp.exp_selective_lasc import alignment
from modules.LeadSpecARC import LeadSpecARC, assemble, estimate_fold

JOINT = "LeadSpec"
KEYS = ("NMAE", "NRMSE", "COS")
REUSE = ("TQD", JOINT, "no_level", "no_anchor", "last_only")
OTHER = ("fixed_band", "no_inverse", "fixed_no_inverse", "time_mean")
ASSIGN = ("separate", "reverse", "frozen_local")
ABLATIONS = REUSE + OTHER + ASSIGN + (NAME,)
SWEEP = (*RESPONSE_GRID, *RIDGE_GRID, "last1", "last2")
SELECTION = {"response_c": [("c1", 1), ("c2", 2), (NAME, 4), ("c8", 8), ("c16", 16)],
             "ridge": [("r003", .003), ("r01", .01), (NAME, .03), ("r10", .1), ("r30", .3)],
             "blocks": [("last1", 1), ("last2", 2), (NAME, 3)]}
ALIAS = {NAME: "plus_local", "separate": "separate", "reverse": "plus_level",
         "frozen_local": "drop_level"}
HASH = "0789a29d6763130ffb0ff1cd4b6e0016ef7128c1a53d4acbf3851e4e3df5f1c4"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def table(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def context():
    verified, evaluation = read(OLD / "verified.json"), read(OLD / "evaluation.json")
    if verified["status"] != "pass" or verified["fit"] != HASH or digest(OLD / "fit.json") != HASH:
        raise ValueError("Original fit is not the verified LeadSpec paper fit")
    for k in ("manifest.csv", "per_seed.csv"):
        if digest(OLD / k) != evaluation["files"][k]:
            raise ValueError("Invalid verified input: " + k)
    c = {"jobs": old.load_fit(OLD)["jobs"],
         "windows": {r["file"]: r["sha256"] for r in table(OLD / "manifest.csv")},
         "scores": {}, "prior": {}, "reference": {}}
    for name in ("fold_inputs", "valid_backbones"):
        c[name] = {r["checkpoint"]: r["sha256"] for r in table(REFERENCE / (name + ".csv"))}
    for r in table(OLD / "per_seed.csv"):
        c["scores"][r["dataset"], int(r["horizon"]), int(r["seed"]), r["condition"], r["variant"]] = [float(r[k]) for k in KEYS]
    for split, src in (("clean", "weight_per_seed"), ("validation", "valid_per_seed")):
        for r in table(REFERENCE / (src + ".csv")):
            if r.get("group", "all") == "all":
                c["prior"][r["dataset"], int(r["H"]), int(r["seed"]), split, r["model"]] = [
                    float(r[k]) for k in KEYS[:2]]
    for r in table(REFERENCE / "exploratory_coefficients.csv"):
        c["reference"][r["dataset"], int(r["H"]), int(r["seed"])] = [
            float(r[k]) for k in ("level_a", "local_a", "level_b", "local_b")]
    return c


def standard(job):
    w = job["weights"]
    lev, joint = w["no_anchor"], w[JOINT]
    a, b, u, v = joint
    return {NAME: assemble(lev, joint), "separate": assemble(lev, [0, w["no_level"][0], 0, w["no_level"][1]]),
            "reverse": assemble([a, u], [0, w["no_level"][0], 0, w["no_level"][1]]),
            "frozen_local": np.array([0., b, 0., v])}


def assert_hash(src, hashes):
    if digest(src) != hashes[src.name]:
        raise ValueError(f"Changed archived input: {src}")


def fit_extra(ds, h, data, ctx):
    """Reuse ALL joint fits. Only the missing companion level regressions run."""
    jobs = {s: ctx["jobs"][old.code(ds, h, s)] for s in SEEDS}
    q = torch.arange(1, h+1).float()
    estimates = {s: [] for s in SEEDS}
    for i, (cut, end) in enumerate(old.FOLDS):
        factor = jobs[SEEDS[0]]["folds"][i]["factor"]
        x, seen, y, mask = old.block(data, cut, end, factor)
        bands = old.candidates(x, q, old.LeadSpecCalibration())
        for s in SEEDS:
            fp = fold_path((ds, h, s), cut)
            assert_hash(fp, ctx["fold_inputs"])
            saved = torch.load(fp, map_location="cpu", weights_only=True)
            if saved["key"][:2] != ((ds, h, s), cut) or saved["scale"] != factor:
                raise ValueError("Incorrect forward fold")
            t = saved["pred"].double()
            z = old.designs(x, seen, t, q, bands)
            a = jobs[s]["estimates"][i]
            part = {NAME: assemble(a["no_anchor"], a[JOINT])}
            for k in (*OTHER, *RESPONSE_GRID):
                part[k] = estimate_fold(z[k], y, t.numpy(), mask, joint=[a[k]])[0]
            ridge = estimate_fold(z[JOINT], y, t.numpy(), mask, tuple(RIDGE_GRID.values()),
                                  joint=[a[k] for k in RIDGE_GRID])
            part.update(zip(RIDGE_GRID, ridge))
            estimates[s].append(part)
    fit = {}
    for s, rows in estimates.items():
        w = {k: np.mean([e[k] for e in rows], 0) for k in rows[0]}
        np.testing.assert_allclose(w[NAME], ctx["reference"][ds, h, s], rtol=0., atol=1e-14)
        w.update(standard(jobs[s]))
        for m in (1, 2):
            w[f"last{m}"] = np.mean([e[NAME] for e in rows[-m:]], 0)
        fit[old.code(ds, h, s)] = dict(
            weights={k: a.tolist() for k, a in w.items()},
            estimates=[{k: a.tolist() for k, a in r.items()} for r in rows])
    return fit


def load_grid(ds, h, s, ctx):
    fp = OLD / "windows" / (old.code(ds, h, s) + ".npz")
    assert_hash(fp, ctx["windows"])
    return np.load(fp, allow_pickle=False)


def infer(z, weights, t, selected):
    result = {}
    for k in selected:
        feature = k if k in OTHER or k in RESPONSE_GRID else JOINT
        result[k] = np.maximum(0., t + z[feature] @ np.asarray(weights[k]))
    return result


def head(ds, h, s, ctx):
    p = old.backbone.path_for((ds, h, s))
    assert_hash(p, ctx["valid_backbones"])
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if ck["job"] != (ds, h, s):
        raise ValueError("TQD checkpoint mismatch")
    model = LeadSpecARC().eval()
    model.tqd.load_state_dict(ck["tqd"])
    return model.set_coefficients(ctx["reference"][ds, h, s])


def add_scores(buf, ctx, tag, split, predictions, truth, mask=None):
    def arr(x):
        if mask is None:
            return old.prior.aggregate(x)
        return avg(x).astype("f")
    if mask is not None:
        *_, avg = alignment(mask, mask.shape[1], mask.shape[1])
    y = arr(truth)
    ds, h, s = tag
    for k, pr in predictions.items():
        if not np.isfinite(pr).all() or pr.min() < 0 or pr.shape != truth.shape:
            raise ValueError(f"Bad prediction {tag}, {split}, {k}")
        score = list(old.prior.metrics(y, arr(pr)))
        previously = ctx["prior"].get((*tag, split, ALIAS.get(k, k)))
        origin, delta = "new", 0.
        if split != "validation" and k in REUSE:
            recorded = ctx["scores"][(*tag, split, k)]
            delta = max(abs(np.asarray(score) - recorded))
            np.testing.assert_allclose(score, recorded, rtol=0., atol=1e-6)
            score, origin = recorded, "verified_archive"
        elif previously is not None:
            delta = max(abs(np.asarray(score[:2]) - previously))
            np.testing.assert_allclose(score[:2], previously, rtol=0., atol=2e-6)
            score[:2], origin = previously, "prior_errors_new_COS"
        buf.append(dict(dataset=ds, horizon=h, seed=s, condition=split, variant=k,
                        windows=len(truth), targets=len(y), **dict(zip(KEYS, score)),
                        source=origin, replay_diff=delta))


def task(ds, h, data, jobs, ctx, folder, scores, direct, leads):
    q = torch.arange(1, h+1).float()
    x, obs, y, mask = old.block(data, 2400, 3000, data.factor)
    idx = torch.arange(2400, 3001-h)
    assert mask.all()
    clean = old.candidates(x, q, old.LeadSpecCalibration())
    xv, sv, yv, mv = old.block(data, 2100, 2400, data.factor)
    val = old.candidates(xv, q, old.LeadSpecCalibration())
    for s in SEEDS:
        tag = (ds, h, s)
        name = old.code(*tag)
        weights = jobs[name]["weights"]
        with load_grid(*tag, ctx) as ar:
            truth = ar["truth"]
            np.testing.assert_array_equal(truth, (y * data.factor).astype("f"))
            np.testing.assert_array_equal(ar["indices"], idx.numpy())
            save_grid = dict(truth=truth, indices=ar["indices"])
            for split, pre in (("clean", ""), ("block", "block_")):
                selected = list(OTHER) + list(ASSIGN) + [NAME]
                if split == "clean":
                    xx, ss, bands = x, obs, clean
                    selected.extend(SWEEP)
                else:
                    xx, ss = old.six.missing(x, obs, idx, "block", s)
                    bands = old.candidates(xx, q, old.LeadSpecCalibration(), False)
                pred = {k: ar[pre+k] for k in REUSE}
                t = pred["TQD"].astype("d") / data.factor
                z = old.designs(xx, ss, torch.from_numpy(t), q, bands)
                pred.update({k: (p*data.factor).astype("f") for k, p in infer(z, weights, t, selected).items()})
                add_scores(scores, ctx, tag, split, pred, truth)
                save_grid.update({pre+k: v for k, v in pred.items() if k not in REUSE})
                if split == "clean":
                    for k in ABLATIONS:
                        meta = dict(dataset=ds, horizon=h, seed=s, variant=k)
                        direct.append(dict(**meta, **old.prior.vals(old.prior.metrics(truth, pred[k]))))
                        for j in range(h):
                            pair = old.prior.metrics(truth[:, j], pred[k][:, j])
                            leads.append(dict(**meta, lead=j+1, **old.prior.vals(pair)))
            np.savez_compressed(folder / (name + ".npz"), **save_grid)
        # Only validation needs a shared forward pass. The legacy archive contains
        # aggregate validation scores but not the corresponding TQD window grid.
        net = head(ds, h, s, ctx)
        t = net.tqd(xv, sv, q)[0].double()
        z = old.designs(xv, sv, t, q, val)
        vv = infer(z, weights, t.numpy(), (NAME, *SWEEP))
        vp = {k: (p*data.factor).astype("f") for k, p in vv.items()}
        add_scores(scores, ctx, tag, "validation", vp, (yv*data.factor).astype("f"), mv)

def provenance():
    paths = [Path(__file__).resolve(), ROOT / "configs/LeadSpecARCConfig.py",
             ROOT / "modules/LeadSpecARC.py", OLD / "fit.json", OLD / "per_seed.csv",
             OLD / "manifest.csv", OLD / "main_tables.csv", *sorted(REFERENCE.glob("*.csv"))]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def check_files(out):
    manifest = read(out / "evaluation.json")
    if manifest["inputs"] != provenance():
        raise ValueError("ARC source or archive changed. Use a new output directory.")
    for key, expected in manifest["files"].items():
        if digest(out / key) != expected:
            raise ValueError("Changed results: " + key)


def full(out, ctx):
    if (out / "evaluation.json").exists():
        check_files(out)
        print("Using completed LeadSpec-ARC study, no fitting.")
        return
    out.mkdir(parents=True, exist_ok=True)
    inputs = provenance()
    stamp = out / "inputs.json"
    if stamp.exists():
        if read(stamp) != inputs:
            raise ValueError("Unfinished study has a different provenance. Use a new directory.")
    else:
        if any(p.name != "single" for p in out.iterdir()):
            raise FileExistsError("Select an empty output directory.")
        old.write_json(stamp, inputs)
    windows = out / "windows"
    windows.mkdir(exist_ok=True)
    jobs, scores, direct, leads = {}, [], [], []
    for ds, h in TASKS:
        label = f"{ds}_H{h}"
        path = out / ("calibration_" + label + ".json")
        data = old.backbone.dataset(ds, h)
        if not path.exists():
            old.write_json(path, fit_extra(ds, h, data, ctx))
        part = read(path)
        jobs.update(part)
        task(ds, h, data, part, ctx, windows, scores, direct, leads)
        print(label, "10 seeds, completed", flush=True)
    old.write_json(out / "fit.json", dict(model=NAME, default=vars(DEFAULTS), jobs=jobs))
    write(out / "per_seed.csv", scores)
    write(out / "direct.csv", direct)
    write(out / "lead.csv", leads)
    files = [out / f for f in ("fit.json", "per_seed.csv", "direct.csv", "lead.csv")]
    files.extend(sorted(windows.glob("*.npz")))
    old.write_json(out / "evaluation.json", dict(inputs=inputs,
                   files={str(p.relative_to(out)): digest(p) for p in files}))


def train_one(config, ctx):
    ds, h = config.dataset, config.horizon
    data = old.backbone.dataset(ds, h)
    for s in range(config.seed, config.seed+config.rounds):
        name = old.code(ds, h, s)
        dst = config.output_dir / name
        if dst.exists():
            raise FileExistsError("Select another output directory: " + str(dst))
        w = ctx["jobs"][name]["weights"]
        net = head(ds, h, s, ctx).set_estimates(w["no_anchor"], w[JOINT])
        x, obs, y, ok = old.block(data, 2400, 3000, data.factor)
        q = torch.arange(1, h+1).float()
        assert ok.all()
        pred, base = net(x, obs, q, return_base=True)
        truth, estimate = (y*data.factor).astype("f"), (pred.numpy()*data.factor).astype("f")
        stat = old.prior.vals(old.prior.score(ds, truth, estimate))
        np.testing.assert_allclose([stat[k] for k in KEYS[:2]], ctx["prior"][ds,h,s,"clean","plus_local"],
                                   atol=2e-6, rtol=0.)
        dst.mkdir(parents=True)
        torch.save(dict(model=NAME, state_dict=net.state_dict(), config=vars(DEFAULTS),
                        scale=data.factor, dataset=ds, horizon=h, seed=s), dst / "best.pt")
        np.savez_compressed(dst / "predictions.npz", truth=truth, prediction=estimate,
                            TQD=(base.numpy()*data.factor).astype("f"), indices=np.arange(2400,3001-h))
        old.write_json(dst / "metrics.json", stat)
        old.write_json(dst / "fit.json", dict(archive=HASH, level=w["no_anchor"],
                       joint=w[JOINT], weights=net.calibration.coef.flatten().tolist()))
        print(name, stat, dst)


@torch.no_grad()
def run(config):
    stage = config.study_stage if config.mode == MODE else config.mode
    torch.set_num_threads(1)
    out = config.output_dir
    if stage in ("plan", "audit"):
        print(json.dumps(dict(model=NAME, tasks=TASKS, seeds=SEEDS, config=vars(DEFAULTS),
                         output=str(out), controls=ABLATIONS, sensitivity=SELECTION,
                         train="reuse verified TQD and available joint/level fits"), indent=2))
        return
    ctx = context()
    if stage == "train":
        return train_one(config, ctx)
    if stage == "full":
        full(out, ctx)
    check_files(out)
    from exp.exp_leadspec_arc_report import collect, verify
    if stage in ("full", "report"):
        collect(out)
    verify(out, ctx)

