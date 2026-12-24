"""Paired LASC analyses with identical masks and forecasts within each intervention."""
import csv
import json
import time
import math
import numpy as np
import torch
from exp.exp_lasc_supplement import (MAIN, SEEDS, BACK, DROPS, H, Q, OUT, SRC, ROOT,
                                     stream, windows, old, tasks, ckpt, newnet, known, predict, alignment, fit_readout,
                                     ContinuousLASC, AdaptiveTrafficForecast)
from script.compare_selective_lasc import metrics


def write(stem, rows):
    path = OUT/(stem+".csv")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(stem, len(rows), flush=True)


def split(w, net, part):
    x, s, y, m = windows(w, part)
    b = predict(net, x, s).double().numpy()
    return dict(x=x.double().numpy(), s=s.numpy(), y=y, m=m, b=b, k=w.factor)


def spectrum(a, q=None):
    x = a["x"]
    n = x.shape[1]
    q = np.arange(1, a["b"].shape[1]+1) if q is None else np.asarray(q)
    omega = np.pi*np.arange(1, n)/n
    D = np.cos(np.outer(np.arange(n)+.5, omega))*math.sqrt(2/n)
    c = (x-x.mean(1, keepdims=True))@D
    power = c*c
    rho = (power@np.cos(np.outer(omega, q)))/power.sum(1, keepdims=True).clip(1.e-24)
    a.update(q=q, omega=omega, r=c*D[-1], rho=rho.clip(-1, 1))


def feat(a, kind="full"):
    x, b, q, r = a["x"], a["b"], a["q"], a["r"]
    if kind == "time":
        slow = x[:, -12:].mean(1, keepdims=True)-x.mean(1, keepdims=True)
        slow = np.broadcast_to(slow, b.shape)
    else:
        freqpower = float(kind[3:]) if kind.startswith("pow") else 2.
        req = np.full(len(q), float(kind[3:])) if kind.startswith("fix") else q
        slow = r@(1./(1+np.outer(a["omega"]**freqpower, req)))
    fast = r.sum(1, keepdims=True)-slow
    u = np.stack((slow, fast), -1)
    if kind == "dropSlow":
        u = u[:, :, 1:]
    if kind == "dropFast":
        u = u[:, :, :1]
    if kind == "merged":
        u = u.sum(2, keepdims=True)
    values = [u]
    if kind != "dropDistance":
        values.append(u*(2*np.log(q)/np.log(20)-1)[None, :, None])
    if kind != "dropMismatch":
        values.append(u*((x[:, -1:]-b)/(x[:, -1:]+b+.01))[:, :, None])
    return np.concatenate(values, -1)


def calibrate(tr, kind="full", support=None):
    mask = tr["m"] if support is None else tr["m"] & support[None]
    return fit_readout(feat(tr, kind), tr["y"]-tr["b"], mask, H).numpy()


def adjust(a, z, limit=.15):
    cap = limit*(a["b"]+.1)
    vals = z if limit == 0 else cap[..., None]*np.tanh(z/cap[..., None])
    good = (a["s"][:, -1] > 0) & (a["s"].sum(1) >= 2)
    return vals*good[:, None, None]


def mix(a, adj, weight=None):
    w = a["rho"]**2 if weight is None else weight
    return np.maximum(0., a["b"]+adj[:, :, 0]+w*(adj[:, :, 1]-adj[:, :, 0]))


def score(a, choices, info, hs=H):
    result = []
    for h in hs:
        m, t, _, used, mean = alignment(a["m"], h, 5)
        y = a["y"]*a["k"]
        dest = mean(y)
        assert len(dest) > 0
        target = y[:len(m), :h]
        for tag, z in choices.items():
            p = z*a["k"]
            pred = p[:len(m), :h]
            g = metrics(dest, mean(p))
            u = metrics(target[m], pred[m])
            v = metrics(target[m[:, -1], -1], pred[m[:, -1], -1])
            result.append(dict(**info, h=h, model=tag, targets=len(dest), NMAE=g[0], NRMSE=g[1], COS=g[2],
                               window=u[0], wrmse=u[1], last=v[0], lrmse=v[1]))
    return result


def mains():
    for ds, col in MAIN.items():
        for seed in SEEDS:
            path = old(ds, seed)
            model = AdaptiveTrafficForecast(20, 256, continuous=True).eval()
            model.load_state_dict(torch.load(path/"best.pt", weights_only=True, map_location="cpu"))
            w = stream(ds, col)
            tr, v, t = [split(w, model.temporal, k) for k in ("train", "val", "test")]
            for a in (tr, v, t):
                spectrum(a)
            coef = calibrate(tr)
            np.testing.assert_allclose(coef, model.spectral.coef.numpy(), atol=3.e-6)
            with np.load(path/"predictions.npz") as ref:
                for k, val in (("baseline", t["b"]), ("prediction", mix(t, adjust(t, feat(t)@coef))),
                               ("truth", t["y"]), ("spectral_weight", t["rho"]**2)):
                    np.testing.assert_allclose(
                        val[:581], ref[k][:, :, 0]/(1 if k == "spectral_weight" else w.statistics.scale[0]), atol=5.e-6)
            yield ds, seed, w, model, tr, v, t, coef


def macro(rows):
    return {k: np.mean([x[k] for x in rows]) for k in ("NMAE", "NRMSE", "window", "wrmse", "last", "lrmse")}


def interventions():
    rows, shuf, miss = [], [], []
    for ds, seed, w, model, tr, v, t, coef in mains():
        print(ds, seed, flush=True)
        meanw = np.mean(tr["rho"]**2, 0)
        info = dict(ds=ds, seed=seed)
        variants = ["dropSlow", "dropFast", "dropMismatch", "dropDistance", "time", "merged",
                    "fix1", "fix5", "fix10", "fix15", "fix20", "pow1", "pow1.5", "pow3", "pow4"]
        coefs = {k: calibrate(tr, k) for k in variants}
        for part, a in (("val", v), ("test", t)):
            z = feat(a)@coef
            adj = adjust(a, z)
            pred = {"base": a["b"], "full": mix(a, adj), "byLead": mix(a, adj, meanw)}
            for k, c in coefs.items():
                d = adjust(a, feat(a, k)@c)
                pred[k] = mix(a, d)
                if k in ("time", "merged"):
                    pred[k+"Mean"] = mix(a, d, meanw)
                if k == "time":
                    x = a["x"]-a["x"].mean(1, keepdims=True)
                    # Ordinary overlap correlation on the observed interval, without the mirror extension.
                    W = np.stack([(x[:, :-j]*x[:, j:]).sum(1)**2 /
                                  ((x[:, :-j]**2).sum(1)*(x[:, j:]**2).sum(1)).clip(1.e-24) for j in range(1, 21)], 1)
                    pred["timeACF"] = mix(a, d, W)
                    pred["fullACF"] = mix(a, adj, W)
            for p in (.5, 1, 3, 4):
                pred[f"rho{p}"] = mix(a, adj, np.abs(a["rho"])**p)
            for l in (0, .05, .1, .2, .3):
                pred[f"cap{l}"] = mix(a, adjust(a, z, l))
            for j in range(11):
                pred[f"w{j}"] = mix(a, adj, j/10.)
            rows += score(a, pred, dict(**info, part=part))
        # The same origin permutation is used across leads and seeds, preserving each lead's marginal.
        rng = np.random.default_rng(191218+(ds == "geant"))
        for rep in range(100):
            rnd = mix(t, adj, rng.permutation(t["rho"])**2)
            shuf.append(dict(**info, rep=rep, **macro(score(t, {"shuffle": rnd}, info))))
        # A timestamp is removed consistently in every overlapping input, keeping all labels fixed.
        for rep in range(10):
            u = np.random.default_rng(13271+rep+100*(ds == "geant")).random((3000, 1))
            for level in (.05, .1, .2, .3):
                original = w.observed
                w.observed = original & (u >= level)
                a = split(w, model.temporal, "test")
                w.observed = original
                a.update(y=t["y"], m=t["m"])
                spectrum(a)
                est = mix(a, adjust(a, feat(a)@coef))
                miss += score(a, {"base": a["b"], "full": est}, dict(**info, level=level, rep=rep,
                                                                     valid_endpoint=a["s"][:, -1].mean()))
    for tag in ("base", "full"):
        u = macro([row for row in rows if row["part"] == "test" and row["model"] == tag])
        ref = {"base": .510236086861, "full": .502728805832}[tag]
        assert abs(u["NMAE"]-ref) < 1.e-6, (u, ref)
    write("interventions", rows)
    write("permutation", shuf)
    write("missing", miss)


@torch.no_grad()
def measure(stage, data):
    torch.set_num_threads(1)
    if stage == "interventions":
        interventions()
    else:
        from exp.exp_lasc_analysis import run_analysis
        run_analysis(stage, data)
