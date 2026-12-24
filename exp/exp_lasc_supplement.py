"""Reproducible paired LASC study. Run via run_train.py --mode lasc-study."""
import csv
import hashlib
import importlib
import json
import math
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from exp.exp_selective_lasc import _history, alignment
from exp.exp_continuous_lasc import fit_readout
from layers.ContinuousLASC import ContinuousLASC
from layers.TemporalQueryDecoder import TemporalQueryDecoder, _time_inputs
from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "continuous_lasc_single"
OUT = ROOT / "results" / "lasc_supplement"
CK = OUT / "checkpoints"
MAIN = {"abilene": 12, "geant": 1}
H = (5, 10, 15, 20)
SEEDS = tuple(range(2026, 2031))
BACK = ("DLinear", "PatchTST", "TimeMixer")
DROPS = {"odd": list(range(3, 20, 2)), "sparse": [2, 7, 13, 17, 19]}
Q = torch.arange(1, 21, dtype=torch.float32)


def old(ds, seed):
    (p,) = (SRC/"runs").glob(f"*-{ds}-continuous_lasc-seed{seed}-L96-*")
    return p


@lru_cache(None)
def matrix(ds):
    cfg = json.loads((old(ds, 2026)/"config.json").read_text(encoding="utf8"))
    p = Path(cfg["source"]["path"])
    assert hashlib.sha256(p.read_bytes()).hexdigest() == cfg["file_sha256"]
    return np.loadtxt(p, delimiter=",")


def plan():
    data = dict(seeds=SEEDS, main=MAIN, held_out=DROPS, networks={}, train_end=2100, val_end=2400, end=3000,
                train="Adam lr=.001 wd=.0001 clip=1, validation-only macro aggregate RMSE",
                TQD=[32, 200, 40], additional_backbones=[128, 60, 12])
    for ds, col in MAIN.items():
        z = matrix(ds)[:2100]
        n = round(math.sqrt(z.shape[1]))
        index = np.arange(n*n)
        incl = index[((z > 0).mean(0) > .95) & (index % (n+1) != 0) & (index != col)]
        cv = np.nanstd(np.where(z[:, incl] > 0, z[:, incl], np.nan), 0) / \
            np.nanmean(np.where(z[:, incl] > 0, z[:, incl], np.nan), 0)
        rank = np.argsort(cv, kind="stable")
        pick = rank[np.floor((np.arange(10)+.5)*len(rank)/10).astype(int)]
        data["networks"][ds] = dict(eligible=len(rank), cols=incl[pick].tolist(), cv=cv[pick].tolist(),
                                    sha256=json.loads((old(ds, 2026)/"config.json").read_text(encoding="utf8"))["file_sha256"])
    file = OUT/"plan.json"
    value = json.dumps(data, indent=2)
    if not file.exists():
        file.write_text(value, encoding="utf8")
    assert file.read_text(encoding="utf8") == value
    return data


def stream(ds, col, L=96, pct=100):
    z = matrix(ds)[:, col:col+1]
    ok = np.isfinite(z) & (z > 0)
    start = 2100-21*pct
    scale = float(z[start:2100][ok[start:2100]].mean())
    assert np.isfinite(scale) and scale > 0
    return SimpleNamespace(values=z, observed=ok, history=L, horizon=20, start=start,
                           statistics=SimpleNamespace(scale=[scale]), factor=scale/(3.e9 if ds == "abilene" else 1.))


def windows(w, split, minimum=5):
    start, end = {"train": (w.start+w.history, 2100), "val": (2100, 2400), "test": (2400, 3000)}[split]
    x, s, y, m = _history(w, start, end, minimum)
    return torch.from_numpy(x), torch.from_numpy(s), y, m


def tasks(data, ext):
    for seed in SEEDS:
        for ds, col in MAIN.items():
            if ext:
                for net in BACK:
                    yield (ds, col, 96, 100, net, seed)
            else:
                for name in DROPS:
                    yield (ds, col, 96, 100, name, seed)
                for L in (24, 48, 192, 288):
                    yield (ds, col, L, 100, "TQD", seed)
                for pct in (20, 40, 60, 80):
                    yield (ds, col, 96, pct, "TQD", seed)
                for c in data["networks"][ds]["cols"]:
                    yield (ds, c, 96, 100, "TQD", seed)


def ckpt(task):
    return CK/("_".join(map(str, task))+".pt")


def newnet(name):
    if name not in BACK:
        return TemporalQueryDecoder(256)
    cfg = SimpleNamespace(seq_len=96, pred_len=20, enc_in=1, c_out=1, dec_in=1, label_len=48,
                          task_name="long_term_forecast", moving_avg=25, d_model=16, d_ff=32, n_heads=2,
                          dropout=.1, factor=3, e_layers=1, activation="gelu", top_k=5, channel_independence=1,
                          down_sampling_layers=1, down_sampling_method="avg", down_sampling_window=2,
                          use_norm=1, embed="timeF", freq="t", decomp_method="moving_avg")
    return importlib.import_module("baselines."+name).Model(cfg)


def predict(net, x, s, q=Q):
    if isinstance(net, TemporalQueryDecoder):
        return net(x, s, q)[0]
    return net(x.unsqueeze(-1), None, None, None)[:, :, 0].relu()


def batch_fn(net, x, s, q=Q):
    # Cache the deterministic, parameter-free window statistics and query basis.
    if not isinstance(net, TemporalQueryDecoder):
        return lambda idx: predict(net, x[idx], s[idx])
    a, b = _time_inputs(x, s, 1.)
    basis = (-.5*((q.log()[:, None]-net.log_knots)/.60).square()).softmax(1)
    prior = torch.stack((2.6-q/5, 1-q/12, .1*q-1, -.8+q/14, -1+q/15), 1)

    def f(i):
        v = basis@net.time_head(net.dropout(net.encoder(a[i]))).reshape(-1, 4, 6)
        return (((v[:, :, :5]+prior).softmax(-1)*b[i, None]).sum(-1)+.25*v[:, :, 5]).relu()
    return f


def known(name):
    if name == "even":
        return np.arange(1, 21) % 2 == 0
    return ~np.isin(np.arange(1, 21), DROPS.get(name, []))


def auxiliary():
    for seed in SEEDS:
        for ds, col in MAIN.items():
            for mode in ("fresh", "even", "roll900", "roll1300", "roll1700"):
                yield (ds, col, 96, 100, mode, seed)


def fold_data(ds, col, cut):
    w = stream(ds, col)
    z = w.values[:cut-150, 0]
    w.statistics.scale[0] = float(z[z > 0].mean())
    return w


def valobj(yy, valid, support):
    work = []
    for h in H:
        m, t, c, u, avg = alignment(valid & support[None], h, 5)
        y = avg(yy)
        if len(y):
            work.append((h, m, t, c[u], u, y))
    assert work

    def score(pred):
        return float(np.mean([np.mean((np.bincount(t, weights=pred[:len(m), :h][m])[u]/cu-y)**2)**.5
                              for h, m, t, cu, u, y in work]))
    return score


def train(task, *, destination=None):
    path = ckpt(task) if destination is None else destination / ckpt(task).name
    if path.exists():
        return
    ds, col, L, pct, name, seed = task
    torch.manual_seed(seed)
    w = stream(ds, col, L, pct)
    cut = int(name[4:]) if name.startswith("roll") else 2400
    end = cut-150 if cut < 2400 else 2100
    if cut < 2400:
        w = fold_data(ds, col, cut)
    xt, st, _, _ = _history(w, w.start+L, end, 20)
    x, s = torch.from_numpy(xt), torch.from_numpy(st)
    idx = np.arange(w.start+L, end-19)[:, None]+np.arange(20)
    yy = torch.tensor(np.where(w.observed[idx, 0], w.values[idx, 0] /
                               w.statistics.scale[0], 0.), dtype=torch.float32)
    sup = known(name)
    valid = torch.tensor(w.observed[idx, 0] & sup[None], dtype=torch.float32)
    xv, sv, yv, mv = _history(w, end, cut, 5)
    xv, sv = torch.from_numpy(xv), torch.from_numpy(sv)
    objective = valobj(yv, mv, sup)
    net = newnet(name)
    f = batch_fn(net, x, s)
    net.eval()
    with torch.no_grad():
        torch.testing.assert_close(f(slice(0, 17)), predict(net, x[:17], s[:17]))
    opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=.5)
    bs, epochs, patience = (128, 60, 12) if name in BACK else (32, 200, 40)
    best, at, trace = float("inf"), 0, []
    start = time.perf_counter()
    for ep in range(1, epochs+1):
        net.train()
        for i in torch.randperm(len(x)).split(bs):
            mask = valid[i]
            opt.zero_grad(set_to_none=True)
            loss = ((f(i)-yy[i]).abs()*mask).sum()/mask.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        net.eval()
        with torch.no_grad():
            metric = objective(predict(net, xv, sv).numpy())
        assert np.isfinite(metric), (task, ep)
        trace.append(metric)
        scheduler.step(metric)
        if metric < best:
            best, at = metric, ep
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if ep-at >= patience:
            break
    duration = time.perf_counter()-start
    partial = path.with_suffix(".partial")
    torch.save(dict(state=state, task=task, score=trace, best=at, seconds=duration), partial)
    partial.replace(path)
    print(path.stem, "ep", ep, "best", at, "sec", round(duration, 2), flush=True)


def run_study(config):
    torch.set_num_threads(1)
    CK.mkdir(parents=True, exist_ok=True)
    stage = config.study_stage
    data = plan()
    i, n = map(int, config.study_shard.split("/"))
    assert 0 <= i < n
    if stage == "plan":
        print(data)
    elif stage in ("datp-main", "datp-main-fit", "datp-main-test"):
        from exp.exp_datp_main import run
        return run(stage, i, n)
    elif stage.startswith("single-full"):
        from exp.exp_lasc_full import run
        return run(stage, data, i, n)
    elif stage in ("lasc-single-gate", "lasc-single-gate-fit", "lasc-single-gate-test"):
        from exp.exp_lasc_single_gate import run
        return run(stage, data, i, n)
    elif stage in ("lasc-gate", "lasc-gate-fit", "lasc-gate-test"):
        from exp.exp_lasc_gate import run
        return run(stage, data, i, n)
    elif stage == "lasc-fusion-check":
        from exp.exp_lasc_fusion_check import check
        return check(data)
    elif stage in ("lasc-fusion-val", "lasc-fusion-test", "lasc-fusion"):
        if (i, n) != (0, 1):
            raise ValueError("Prediction fusion uses the complete validation cohort")
        from exp.exp_lasc_fusion import run
        return run(stage, data)
    elif stage == "lead-extra":
        from exp.exp_lead_paths import train_extra
        return train_extra(data, i, n)
    elif stage == "lead-match":
        from exp.exp_lead_controls import complete
        return complete(data, i, n)
    elif stage == "lead-probe":
        from exp.exp_lead_probe import probe
        return probe(data)
    elif stage in ("lead-dev", "lead-lock", "lead-eval", "lead-confirm", "lead-report"):
        from exp.exp_lead_search import run
        return run(stage, data, i, n)
    elif stage == "simple-leads":
        from exp.exp_lasc_leads import run_leads
        return run_leads(data, i, n)
    elif stage == "simple":
        from exp.exp_lasc_simple import run_simple
        return run_simple(data)
    elif stage == "summary":
        from exp.exp_lasc_report import summarize
        summarize()
    elif stage == "auxiliary":
        for task in list(auxiliary())[i::n]:
            train(task)
    elif stage in ("train", "transfer", "smoke"):
        if stage == "smoke":
            for name in BACK:
                net = newnet(name)
                pred = predict(net, torch.rand(8, 96), torch.ones(8, 96))
                pred.sum().backward()
                print(name, pred.shape)
            return
        for task in list(tasks(data, stage == "transfer"))[i::n]:
            train(task)
    else:
        from exp.exp_lasc_measure import measure
        measure(stage, data)
