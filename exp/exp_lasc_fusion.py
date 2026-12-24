"""Run via run_train.py --mode lasc-study --study-stage lasc-fusion."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from exp.exp_lasc_supplement import ROOT, newnet, stream
from exp.exp_lead_paths import models, model_path
from exp.exp_lasc_leads import signature, eval_split, prefix, corrected
from exp.exp_lasc_simple import design, LENGTHS
from layers.LASCFusion import LASCFusion
from layers.TemporalQueryDecoder import TemporalQueryDecoder

OUT = ROOT / "results" / "lasc_fusion"
ARCHIVE = ROOT / "results" / "lasc_explore" / "verified"
PERIOD = {"abilene": 288, "geant": 96}
PRIMARY = "fusion"
GRID = tuple(i / 20 for i in range(21))
LOCK = OUT / "selection.json"


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source():
    names = [Path(__file__), ROOT / "layers" / "LASCFusion.py", ROOT / "layers" / "TemporalQueryDecoder.py"]
    return {p.name: signature(p) for p in names}


def fit_phase(w, ds, end):
    train = w.values[:end, 0] / w.statistics.scale[0]
    return LASCFusion(PERIOD[ds]).fit(train, w.observed[:end, 0]).eval()


def infer(layer, a, first, phase=True):
    return {k: value.numpy() for k, value in layer(
        torch.from_numpy(a["x"]), torch.from_numpy(a["s"]), torch.from_numpy(a["b"]),
        torch.arange(len(a["x"])) + first, torch.arange(1, a["b"].shape[1] + 1),
        use_phase=phase).items()}


def batches(data, part):
    assert (data["train_end"], data["val_end"], data["end"]) == (2100, 2400, 3000)
    first = data["train_end"] if part == "val" else data["val_end"]
    layers = {}
    for extra in ([False] if part == "val" else [False, True]):
        cohort = "extra" if extra else "original"
        for count, task in enumerate(models(data, extra), 1):
            ds, col, length, pct, name, seed = task
            assert (length, pct, name) == (96, 100, "TQD")
            path = model_path(task, extra)
            folder = "lead-confirm" if extra else "lead-dev"
            archived = json.loads((ARCHIVE / folder / (path.stem + ".json")).read_text(encoding="utf8"))
            ck = signature(path)
            assert archived["checkpoint"] == ck and tuple(archived["task"]) == task
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert tuple(saved["task"]) == task
            net = newnet(name).eval().requires_grad_(False)
            assert type(net) is TemporalQueryDecoder
            net.load_state_dict(saved["state"], strict=True)
            w = stream(ds, col, length, pct)
            if (ds, col) not in layers:
                layers[ds, col] = fit_phase(w, ds, data["train_end"])
            layer = layers[ds, col]
            a = eval_split(w, net, part)
            assert len(a["b"]) == (300 if part == "val" else 600)
            meta = dict(cohort=cohort, ds=ds, col=col, seed=seed)
            out = infer(layer, a, first)
            old = corrected(a, design(a["x"], a["b"]), np.asarray(archived["coef"]["lasc6"]))
            yield meta, a, out, old, layer, ck
            if count % 25 == 0:
                print(part, cohort, count, "frozen TQD checkpoints verified", flush=True)


def blend(out, weight):
    b, f = out["baseline"], out["spectral_prediction"]
    w = out["valid"] * weight
    return (1 - w) * b + w * f


def pick_fixed(values):
    """Select the constant control, not the primary, by the worse of the two error ratios."""
    scores = np.asarray(values)
    ratios = scores / scores[0]
    return int(np.argmin(ratios.max(1)))


def validate(data):
    values = {"base": [], "lasc6": [], PRIMARY: []}
    fixed = [[] for _ in GRID]
    for _, a, out, old, _, _ in batches(data, "val"):
        for name, pred in [("base", a["b"]), ("lasc6", old), (PRIMARY, out["prediction"])]:
            values[name].extend(prefix(a, pred, h) for h in LENGTHS)
        for i, v in enumerate(GRID):
            mixed = blend(out, v)
            fixed[i].extend(prefix(a, mixed, h) for h in LENGTHS)
    assert all(len(z) == 200 for z in fixed)
    means = np.mean(fixed, axis=1)
    best = pick_fixed(means)
    rows = [dict(model=k, weight="", NMAE=np.mean(z, 0)[0], NRMSE=np.mean(z, 0)[1])
            for k, z in values.items()]
    rows.extend(dict(model="fixed", weight=v, NMAE=m[0], NRMSE=m[1]) for v, m in zip(GRID, means))
    record = dict(primary=PRIMARY, period=PERIOD, harmonic_pairs=3, fixed_alpha=GRID[best],
                  criterion="minimax of validation macro NMAE and NRMSE ratios to TQD; fixed control only",
                  fixed_grid=GRID, selection="original cohort, validation [2100,2400)", source=source())
    content = json.dumps(record, indent=2)
    if LOCK.exists() and LOCK.read_text(encoding="utf8") != content:
        raise RuntimeError("Existing validation lock differs. Use a separate experiment directory.")
    write("validation", rows)
    if not LOCK.exists():
        LOCK.write_text(content, encoding="utf8")
    print("Validation:", rows[:3], rows[3 + best], flush=True)


def read_reference():
    with (ARCHIVE / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
        ref = {(r["cohort"], r["ds"], int(r["col"]), int(r["seed"]), int(r["h"]), r["model"]):
               np.array([float(r["NMAE"]), float(r["NRMSE"])])
               for r in csv.DictReader(f) if r["model"] in ("base", "lasc6")}
    assert len(ref) == 800
    return ref


def test(data):
    from exp.exp_lasc_fusion_report import report
    locked = json.loads(LOCK.read_text(encoding="utf8"))
    assert locked["source"] == source() and locked["primary"] == PRIMARY and locked["period"] == PERIOD
    ref = read_reference()
    rows, weights, checks, phases = [], [], [], {}
    max_diff = 0.
    for meta, a, out, old, layer, digest in batches(data, "test"):
        key = meta["ds"], meta["col"]
        phases[key] = dict(ds=key[0], col=key[1], period=PERIOD[key[0]], coef=json.dumps(layer.coef.tolist()))
        checks.append(dict(**meta, sha256=digest))
        no_phase = infer(layer, a, data["val_end"], phase=False)
        preds = dict(base=a["b"], lasc6=old, frequency=blend(out, 1.),
                     fixed=blend(out, locked["fixed_alpha"]),
                     energy_only=blend(out, .5 * out["fast_share"]),
                     ratio_only=blend(out, out["balance"]),
                     no_phase=no_phase["prediction"], fusion=out["prediction"])
        for h in LENGTHS:
            cut = len(a["m"]) - h + 1
            valid = a["m"][:cut, :h]
            alpha = out["spectral_weight"][:cut, :h][valid]
            weights.append(dict(**meta, h=h, valid=len(alpha), mean=alpha.mean(),
                                p10=np.quantile(alpha, .1), p90=np.quantile(alpha, .9),
                                first=out["spectral_weight"][:cut, 0][valid[:, 0]].mean(),
                                last=out["spectral_weight"][:cut, h - 1][valid[:, -1]].mean()))
            for name, pred in preds.items():
                v = np.array(prefix(a, pred, h))
                assert np.isfinite(v).all()
                if name in ("base", "lasc6"):
                    r = ref.pop((meta["cohort"], *key, meta["seed"], h, name))
                    np.testing.assert_allclose(v, r, rtol=0., atol=1.e-8)
                    max_diff = max(max_diff, float(np.max(abs(v - r))))
                rows.append(dict(**meta, h=h, model=name, NMAE=v[0], NRMSE=v[1]))
    assert not ref and len(checks) == 200 and len(phases) == 40
    print("Max absolute reference deviation:", max_diff)
    write("scores", rows)
    write("weights", weights)
    write("checkpoints", checks)
    write("harmonics", list(phases.values()))
    report(rows)


@torch.no_grad()
def run(stage, data):
    OUT.mkdir(parents=True, exist_ok=True)
    if stage in ("lasc-fusion", "lasc-fusion-val"):
        validate(data)
    if stage in ("lasc-fusion", "lasc-fusion-test"):
        test(data)
