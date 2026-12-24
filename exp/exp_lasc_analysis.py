"""Generalization, held-out queries and window-level diagnostics for the LASC study."""
import json
import csv
import math
import time
import platform
from collections import defaultdict
import numpy as np
import torch
from exp.exp_lasc_measure import (MAIN, SEEDS, BACK, DROPS, H, Q, OUT, SRC, ROOT, stream, windows,
                                  old, tasks, ckpt, newnet, known, predict, ContinuousLASC, AdaptiveTrafficForecast, split, spectrum,
                                  feat, calibrate, adjust, mix, score, mains, macro, write, metrics, alignment)


def held(net, w, coef, leads, end=20):
    first = 2400
    # Every evaluated lead uses the exact same set of target timestamps and valid histories.
    tgt = np.arange(2400+end-1, 3000)
    p = np.array(leads)
    j = tgt[:, None]-first-p[None, :]+1
    assert j.min() >= 0 and j.max() < 600
    # Use one extra set of histories at the right boundary for h < 5.
    x, s, _, _ = windows(w, "test", 1)
    b = predict(net, x, s, torch.tensor(leads, dtype=torch.float32)).double().numpy()
    a = dict(x=x.double().numpy(), b=b, s=s.numpy())
    spectrum(a, p)
    pred = mix(a, adjust(a, feat(a)@coef))
    assert w.observed[2399:3000].all()
    y = w.values[tgt, 0]/w.statistics.scale[0]*w.factor
    return y, b[j, np.arange(len(p))]*w.factor, pred[j, np.arange(len(p))]*w.factor


def pairrow(meta, y, b, p):
    bm, pm = metrics(y, b), metrics(y, p)
    return dict(**meta, n=y.size, base=bm[0], full=pm[0], gain=bm[0]-pm[0], baseRMSE=bm[1], fullRMSE=pm[1])


def trainings(data):
    paired, unseen, log = [], [], []
    for task in list(tasks(data, False))+list(tasks(data, True)):
        ds, col, L, pct, name, seed = task
        w = stream(ds, col, L, pct)
        pack = torch.load(ckpt(task), weights_only=True, map_location="cpu")
        assert tuple(pack["task"]) == task
        net = newnet(name).eval()
        net.load_state_dict(pack["state"])
        info = dict(ds=ds, col=col, L=L, pct=pct, net=name, seed=seed)
        tr = split(w, net, "train")
        spectrum(tr)
        start = time.perf_counter()
        coef = calibrate(tr, support=known(name))
        fit = time.perf_counter()-start
        log.append(dict(**info, epoch=len(pack["score"]), best=pack["best"], seconds=pack["seconds"],
                        fit_seconds=fit, params=sum(v.numel() for v in net.parameters()), coeff=json.dumps(coef.tolist())))
        if name in DROPS:
            leads = DROPS[name]
            assert not known(name)[np.array(leads)-1].any()
            y, b, p = held(net, w, coef, leads)
            for j, h in enumerate(leads):
                unseen.append(pairrow(dict(**info, h=h), y, b[:, j], p[:, j]))
        else:
            stage = "backbone" if name in BACK else (
                "length" if L != 96 else ("few" if pct != 100 else "path"))
            alternatives = {k: calibrate(tr, k) for k in ("time", "fix20")} if stage == "path" else {}
            for part in ("val", "test"):
                a = split(w, net, part)
                spectrum(a)
                pred = mix(a, adjust(a, feat(a)@coef))
                assert np.isfinite(pred).all()
                choices = dict(base=a["b"], full=pred)
                if alternatives:
                    ad = adjust(a, feat(a, "time")@alternatives["time"])
                    x = a["x"]-a["x"].mean(1, keepdims=True)
                    weight = np.stack([(x[:, :-j]*x[:, j:]).sum(1)**2 /
                                       ((x[:, :-j]**2).sum(1)*(x[:, j:]**2).sum(1)).clip(1.e-24) for j in range(1, 21)], 1)
                    choices.update(timeACF=mix(a, ad, weight), time=mix(a, ad),
                                   fix20=mix(a, adjust(a, feat(a, "fix20")@alternatives["fix20"])),
                                   byLead=mix(a, adjust(a, feat(a)@coef), np.mean(tr["rho"]**2, 0)))
                paired += score(a, choices, dict(**info, experiment=stage, part=part))
    assert len(log) == 230
    write("paired", paired)
    write("unseen", unseen)
    write("training", log)


def corr_cases():
    scenes, peak, byw, examples, extra, even = [], [], [], [], [], []
    for ds, seed, w, model, tr, v, a, coef in mains():
        info = dict(ds=ds, seed=seed)
        y, b, p = held(model.temporal, w, coef, [24, 32, 40], 40)
        for j, h in enumerate([24, 32, 40]):
            extra.append(pairrow(dict(**info, h=h), y, b[:, j], p[:, j]))
        adj = adjust(a, feat(a)@coef)
        pr = mix(a, adj)
        temp = a["b"]
        tt = w.values[:2100, 0]
        good = w.observed[:2100, 0]
        lo, hi = np.quantile(tt[good], [.90, .95])/w.statistics.scale[0]
        # Actual adjacent changes are used only for post-hoc stratification.
        gap = np.diff(tt)[good[:-1] & good[1:]]
        dn, up = np.quantile(gap, [.1, .9])/w.statistics.scale[0]

        def concentration(x):
            spec = np.abs(np.fft.rfft(x-x.mean(1, keepdims=True), axis=1)[:, 1:])**2
            return spec.max(1)/spec.sum(1).clip(1.e-24)
        u0, u1 = np.quantile(concentration(tr["x"]), [.25, .75])
        levels = concentration(a["x"])
        for h in H:
            n = 601-h
            assert a["m"][:n, :h].all()
            yy = a["y"][:n, :h]
            diff = yy-np.column_stack([a["x"][:n, -1], yy[:, :-1]])
            zz = temp[:n, :h]
            pp = pr[:n, :h]
            for cat, mask in dict(normal=yy < lo, high=yy >= lo, extreme=yy >= hi, rising=diff >= up, falling=diff <= dn,
                                  diffuse=np.broadcast_to(levels[:n, None] <= u0, yy.shape),
                                  concentrated=np.broadcast_to(levels[:n, None] >= u1, yy.shape)).items():
                y0, b0, p0 = yy[mask], zz[mask], pp[mask]
                scenes.append(dict(**pairrow(dict(**info, h=h, cat=cat), y0, b0, p0),
                                   MAE0=np.abs(y0-b0).mean(), MAE1=np.abs(y0-p0).mean(), under0=(b0 < y0).mean(), under1=(p0 < y0).mean(),
                                   better=(np.abs(y0-p0) < np.abs(y0-b0)).mean(), worse=(np.abs(y0-p0) > np.abs(y0-b0)).mean()))
            hits = yy.max(1) >= hi
            for key, o in [("base", zz), ("full", pp)]:
                peak.append(dict(**info, h=h, model=key, n=int(hits.sum()),
                                 amplitude=np.abs(yy[hits].max(1)-o[hits].max(1)).mean(),
                                 shift=np.abs(yy[hits].argmax(1)-o[hits].argmax(1)).mean()))
        for j in range(20):
            weights = a["rho"][:581, j]**2
            bounds = np.quantile(tr["rho"][:, j]**2, [.25, .75])
            for cat, ind in dict(low=weights <= bounds[0], high=weights >= bounds[1]).items():
                y = a["y"][:581, j][ind]
                b = temp[:581, j][ind]
                errs = {}
                for tag, obj in (("base", b), ("point", np.maximum(0, b+adj[:581, j, 0][ind])),
                                 ("aligned", np.maximum(0, b+adj[:581, j, 1][ind])), ("full", pr[:581, j][ind])):
                    errs[tag] = metrics(y, obj)[0]
                byw.append(dict(**info, h=j+1, cat=cat, n=len(y), **errs))
        ph = feat(a)
        for k in (2585, 2780, 2784, 2907, 2781):
            i = k-2399
            for j in range(20):
                examples.append(dict(**info, origin=k, h=j+1, current=a["x"][i, -1], truth=a["y"][i, j],
                                     base=temp[i, j], full=pr[i, j], point=adj[i, j, 0], aligned=adj[i, j, 1],
                                     slow=ph[i, j, 0], fast=ph[i, j, 1], weight=a["rho"][i, j]**2))
        # Discarding intermediate observations only; the targets and query lags stay fixed.
        for step in (1, 2, 4):
            x = torch.from_numpy(a["x"][:581, step-1::step]).float()
            s = torch.from_numpy(a["s"][:581, step-1::step])
            q = torch.arange(4, 21, 4).float()
            b = model.temporal(x, s, q, float(step))[0]
            adj2 = model.spectral(x, s, b, q, float(step))["correction"]
            y = a["y"][:581, 3::4]
            p = (b+adj2).relu().numpy()
            if step == 1:
                np.testing.assert_allclose(p, pr[:581, 3::4], atol=3.e-6)
            even.append(pairrow(dict(**info, stride=step), y, b.numpy(), p))
    for key, items in dict(scenes=scenes, peaks=peak, weight_strata=byw, cases=examples,
                           extrapolation=extra, subsample=even).items():
        write(key, items)


def contrast():
    rng = np.random.default_rng(20261219)
    terms = defaultdict(list)
    for ds, seed, w, model, tr, v, a, coef in mains():
        d = adjust(a, feat(a)@coef)
        mid = adjust(a, feat(a, "time")@calibrate(tr, "time"))
        x = a["x"]-a["x"].mean(1, keepdims=True)
        wt = np.stack([(x[:, :-j]*x[:, j:]).sum(1)**2/((x[:, :-j]**2).sum(1)*(x[:, j:]**2).sum(1)).clip(1.e-24)
                       for j in range(1, 21)], 1)
        est = dict(base=a["b"], full=mix(a, d), time=mix(a, mid), timeACF=mix(a, mid, wt))
        for k in ("fix20", "dropSlow", "dropFast", "dropMismatch", "merged"):
            est[k] = mix(a, adjust(a, feat(a, k)@calibrate(tr, k)))
        for h in H:
            _, _, _, _, mean = alignment(a["m"], h, 5)
            y = mean(a["y"])
            ref = abs(mean(est["full"])-y)
            terms[ds].append(np.column_stack([y]+[abs(mean(val)-y)-ref for val in est.values()]))
    boot, actual = 0, 0
    for ds, ls in terms.items():
        a = np.mean(ls, 0)
        N = len(a)
        idx = ((rng.integers(N, size=(4000, math.ceil(N/48)))
                [:, :, None]+np.arange(48)) % N).reshape(4000, -1)[:, :N]
        cnt = np.bincount((idx+np.arange(4000)[:, None]*N).ravel(), minlength=4000*N).reshape(4000, N)
        v = cnt@a
        boot += .5*v[:, 1:]/v[:, :1]
        actual += .5*a[:, 1:].sum(0)/a[:, 0].sum()
    intervals = np.percentile(boot, [2.5, 97.5], axis=0)
    write("paired_intervals", [dict(model=k, minus_full=actual[j],
                                    low=intervals[0, j], high=intervals[1, j]) for j, k in enumerate(est)])


def rolled():
    from exp.exp_lasc_supplement import fold_data, _history
    from exp.exp_selective_lasc import _robust_fit, _training_table
    controls, heldout, log = [], [], []
    for ds, seed, w, main, tr, v, t, coef in mains():
        info = dict(ds=ds, seed=seed)
        cache = {}
        for mode in ("fresh", "even", "roll900", "roll1300", "roll1700"):
            task = (ds, MAIN[ds], 96, 100, mode, seed)
            z = torch.load(ckpt(task), weights_only=True, map_location="cpu")
            assert z["task"] == task
            net = newnet(mode).eval()
            net.load_state_dict(z["state"])
            cache[mode] = net
            log.append(dict(**info, mode=mode, seconds=z["seconds"], best=z["best"], epoch=len(z["score"])))
        for name in ("even", "fresh"):
            net = cache[name]
            a = split(w, net, "train")
            spectrum(a)
            params = calibrate(a, support=known(name))
            if name == "even":
                leads = list(range(3, 20, 2))
                assert not known(name)[np.asarray(leads)-1].any()
                y, b, p = held(net, w, params, leads)
                for j, h in enumerate(leads):
                    heldout.append(pairrow(dict(**info, h=h), y, b[:, j], p[:, j]))
            else:
                for part in ("val", "test"):
                    b = split(w, net, part)
                    spectrum(b)
                    controls.extend(score(b, {"base": b["b"], "full": mix(b, adjust(b, feat(b)@params))},
                                          dict(**info, part=part, mode="fresh")))
        results = dict(base=t["b"], full=mix(t, adjust(t, feat(t)@coef)))
        for use_oof in (False, True):
            points, targets = [], []
            for cut in (900, 1300, 1700):
                f = fold_data(ds, MAIN[ds], cut) if use_oof else w
                x, s, y, m = _history(f, cut, cut+400, 5)
                net = cache["roll"+str(cut)] if use_oof else main.temporal
                b = predict(net, torch.from_numpy(x), torch.from_numpy(s)).double().numpy()
                # Forecast first, then express the errors and calibration inputs in final training units.
                ratio = f.statistics.scale[0]/w.statistics.scale[0]
                a = dict(x=x.astype(float)*ratio, b=b*ratio, s=s)
                spectrum(a)
                ph = feat(a)
                resid = (y-b)*ratio
                points.append(np.column_stack((np.zeros(m.sum()), resid[m], ph[m])))
                targets.append(_training_table(resid, ph, m, H))
            params = np.stack([_robust_fit(np.vstack(ls)).numpy() for ls in (points, targets)], 1)
            results["out_of_fold" if use_oof else "in_sample"] = mix(t, adjust(t, feat(t)@params))
        controls.extend(score(t, results, dict(**info, part="test", mode="rolling")))
    write("rolling", controls)
    write("interpolated", heldout)
    write("aux_train", log)


def run_analysis(stage, data):
    if stage == "diagnose":
        corr_cases()
        contrast()
        from exp.exp_lasc_deadline import deadline
        deadline()
    elif stage == "paired":
        trainings(data)
    elif stage == "rolled":
        rolled()
    elif stage == "cost":
        from exp.exp_lasc_cost import profile
        profile()
    else:
        raise ValueError(stage)
