"""Train the existing TQD and single residual gate separately for each DATP-Net paper horizon."""
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from exp.exp_lasc_fusion import fit_phase, infer
from exp.exp_lasc_gate import STOPS
from exp.exp_lasc_leads import errors, signature
from exp.exp_lasc_supplement import MAIN, ROOT, batch_fn, matrix, newnet, predict, windows
from exp.exp_selective_lasc import alignment
from layers.LASCGate import LASCGate
from layers.LASCSingleGate import LASCSingleGate

OUT = ROOT / "results" / "lasc_datp_main"
CK = OUT / "checkpoints"
DATP = Path(os.environ.get("DATP_ROOT", "D:/DATP-Net"))
DATASETS = {"abilene": "Abilene", "geant": "Geant"}
HASH = {"abilene": "cf19ae44226eed9eedfc00dbda45155f4bf68dc02abd1f3ca4e3e212cff5f74e",
        "geant": "2edefda3f6e004e44f546bbf33c8fe7c84e7c5bf0592b5bb7bc75744920cdc55"}
HORIZONS = (5, 20)
SEEDS = tuple(range(2026, 2036))
JOBS = [(ds, h, seed) for seed in SEEDS for h in HORIZONS for ds in DATASETS]


def input_path(ds):
    name = DATASETS[ds]
    return DATP / "datasets" / name / (name + "_single.csv")


def dataset(ds, h):
    """Read the reference CSV at its original precision. Scale from training data only."""
    path = input_path(ds)
    if signature(path) != HASH[ds]:
        raise ValueError("Unexpected reference data: " + str(path))
    values = np.loadtxt(path, delimiter=",").reshape(-1, 1)
    raw = matrix(ds)[:, MAIN[ds]] / (3.e9 if ds == "abilene" else 1.)
    np.testing.assert_allclose(values[:, 0], raw, rtol=5.e-8, atol=0)
    observed = np.isfinite(values) & (values > 0)
    scale = float(values[:2100][observed[:2100]].mean())
    if len(values) != 3000 or not observed[2399:].all():
        raise ValueError("Unexpected test coverage")
    return SimpleNamespace(values=values, observed=observed, history=96, horizon=h,
                           start=0, statistics=SimpleNamespace(scale=[scale]), factor=scale)


def path_for(job):
    return CK / ("%s_H%d_seed%d.pt" % job)


def sources():
    return {p.name: signature(p) for p in [
        Path(__file__), ROOT/"exp/exp_lasc_supplement.py", ROOT/"exp/exp_selective_lasc.py",
        ROOT/"exp/exp_lasc_fusion.py", ROOT/"exp/exp_lasc_gate.py", ROOT/"exp/exp_lasc_leads.py",
        ROOT/"layers/TemporalQueryDecoder.py", ROOT/"layers/LASCFusion.py",
        ROOT/"layers/LASCGate.py", ROOT/"layers/LASCSingleGate.py"]}


def load(job):
    record = torch.load(path_for(job), map_location="cpu", weights_only=True)
    if record["job"] != job or record["sources"] != sources() or record["data"] != HASH[job[0]]:
        raise ValueError("Checkpoint does not match the experiment: " + str(job))
    return record


def train_tqd(w):
    h = w.horizon
    q = torch.arange(1, h + 1, dtype=torch.float32)
    x, s, _, _ = windows(w, "train", h)
    xv, sv, yv, mv = windows(w, "val", h)
    # TQD uses every observed future label, as in the full study.
    idx = np.arange(96, 2101-h)[:, None] + np.arange(h)
    mask = torch.tensor(w.observed[idx, 0], dtype=torch.float32)
    y = torch.tensor(np.where(w.observed[idx, 0], w.values[idx, 0]/w.factor, 0.), dtype=torch.float32)
    _, _, _, _, avg = alignment(mv, h, h)
    target = avg(yv)
    net = newnet("TQD")
    forward = batch_fn(net, x, s, q)
    net.eval()
    with torch.no_grad():
        torch.testing.assert_close(forward(slice(0, 17)), predict(net, x[:17], s[:17], q))
    opt = torch.optim.Adam(net.parameters(), lr=5.e-4, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=.5)
    best, at, trace = float("inf"), 0, []
    for ep in range(1, 201):
        net.train()
        for i in torch.randperm(len(x)).split(32):
            opt.zero_grad(set_to_none=True)
            loss = ((forward(i)-y[i]).abs()*mask[i]).sum()/mask[i].sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = predict(net, xv, sv, q).numpy()
        rmse = float(np.mean((avg(pred)-target)**2)**.5)
        if not np.isfinite(rmse):
            raise ValueError("Nonfinite validation RMSE")
        schedule.step(rmse)
        trace.append(rmse)
        if rmse < best:
            best, at = rmse, ep
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if ep - at >= 40:
            break
    net.load_state_dict(state)
    return net.eval().requires_grad_(False), at, trace


@torch.no_grad()
def branches(w, net, phase, split):
    h = w.horizon
    x, s, y, mask = windows(w, split, h)
    q = torch.arange(1, h + 1, dtype=torch.float32)
    temporal = predict(net, x, s, q).double()
    first = {"train": 96, "val": 2100, "test": 2400}[split]
    out = infer(phase, dict(x=x.double().numpy(), s=s.numpy(), b=temporal.numpy()), first)
    args = (temporal, torch.from_numpy(out["spectral_prediction"]), torch.from_numpy(out["fast_share"]),
            q, torch.from_numpy(out["valid"]))
    return args, y, mask


def fit_gate(w, net, phase, seed):
    """Original single-gate objective, restricted to the one horizon under study."""
    args, y, mask = branches(w, net, phase, "train")
    t, f, r, q, valid = args
    keep = mask & valid.numpy()
    z = LASCGate.features(t, f, r, q)[keep].float()
    t, f = t[keep].float(), f[keep].float()
    target = torch.from_numpy(y[keep]).float()
    den1, den2 = target.abs().sum(), target.square().sum()
    val, truth, vm = branches(w, net, phase, "val")

    def objective(pred):
        return errors(truth[vm]*w.factor, pred.numpy()[vm]*w.factor)

    ref = objective(val[0]).clip(min=1.e-10)
    torch.manual_seed(seed)
    gate = LASCSingleGate()
    opt = torch.optim.Adam(gate.parameters(), lr=.01)
    best, trace = float("inf"), []
    for ep in range(1, max(STOPS) + 1):
        err = gate.fuse(t, f, z)["prediction"] - target
        loss = .75*err.abs().sum()/den1 + .25*(err.square().sum()/den2 + 1.e-12).sqrt()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if ep not in STOPS:
            continue
        with torch.no_grad():
            pair = objective(gate(*val)["prediction"])
        score = float((pair/ref).mean())
        if not np.isfinite(score):
            raise ValueError("Nonfinite gate selection criterion")
        trace.append([ep, *pair.tolist(), score])
        if score < best:
            best, at = score, ep
            state = {k: v.detach().clone() for k, v in gate.state_dict().items()}
    return state, at, trace


def fit(job):
    dest = path_for(job)
    if dest.exists():
        load(job)
        return
    start = time.perf_counter()
    ds, h, seed = job
    w = dataset(ds, h)
    torch.manual_seed(seed)
    net, at, scores = train_tqd(w)
    phase = fit_phase(w, ds, 2100)
    gate, step, trace = fit_gate(w, net, phase, seed)
    record = dict(job=job, data=HASH[ds], sources=sources(), tqd=net.state_dict(), best=at,
                  val=scores, phase=phase.coef, gate=gate, gate_best=step, gate_trace=trace)
    tmp = dest.with_suffix(".partial")
    torch.save(record, tmp)
    tmp.replace(dest)
    print(dest.stem, "epochs", len(scores), "TQD", at, "gate", step,
          "seconds", round(time.perf_counter()-start, 1), flush=True)


def run(stage, i=0, n=1):
    if stage != "datp-main-fit" and (i, n) != (0, 1):
        raise ValueError("Only datp-main-fit supports training shards")
    CK.mkdir(exist_ok=True, parents=True)
    if stage != "datp-main-test":
        for job in JOBS[i::n]:
            fit(job)
    if stage != "datp-main-fit":
        from exp.exp_datp_main_report import evaluate
        evaluate()
