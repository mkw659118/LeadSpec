"""Score frozen, independently selected gate checkpoints using paired test origins."""
import json

import numpy as np
import torch

from exp.exp_lasc_gate import (CASES, CK, HORIZONS, OUT, PRIOR, STOPS, batch, checked,
                               inputs, metrics, model_path, restore, rows, write)
from exp.exp_lasc_leads_report import boot_indices
from exp.exp_lead_results import intervals, path_scores
from layers.LASCGate import LASCGate


def summarize(records, *, candidate="dual_gate", save=write):
    summary, paired, per_path = [], [], []
    for group in ("all", "original", "extra"):
        for ds in ("all", "abilene", "geant"):
            for h in ("all", *HORIZONS):
                sub = [r for r in records if group in ("all", r["cohort"]) and
                       ds in ("all", r["ds"]) and h in ("all", r["h"])]
                keys, scores = path_scores(sub)
                meta = dict(cohort=group, ds=ds, h=h, paths=len(keys))
                assert len(keys) == (40 if group == "all" else 20) // (1 if ds == "all" else 2)
                count = np.stack([np.bincount(sample, minlength=len(keys))
                                  for sample in boot_indices(keys)]) / len(keys)
                for name, values in scores.items():
                    mae, rmse = values.mean(0)
                    gain = 100 * (1 - values.mean(0) / scores["base"].mean(0))
                    summary.append(dict(**meta, model=name, NMAE=mae, NRMSE=rmse,
                                        NMAE_gain_pct=gain[0], NRMSE_gain_pct=gain[1]))
                    if group == ds == h == "all":
                        print(name, values.mean(0).round(8), "gain %", gain.round(4))
                        for (network, col), pair in zip(keys, values):
                            per_path.append(dict(ds=network, col=col, model=name, NMAE=pair[0], NRMSE=pair[1]))
                    if name == candidate:
                        continue
                    wins = int((scores[candidate] < values).all(1).sum())
                    paired.extend(intervals(dict(**meta, both_better=wins), values, scores[candidate],
                                            count, name, candidate))
    save("summary", summary)
    save("paired", paired)
    save("per_path", per_path)


@torch.no_grad()
def evaluate(jobs, frozen, layers, stamp):
    # Verify every model and record the validation-only decisions before reading test labels.
    traces = []
    for task, extra in jobs:
        obj = checked(CK / model_path(task, extra).name, task, stamp)
        for tag in CASES:
            for epoch, mae, rmse, score in obj[tag]["trace"]:
                traces.append(dict(ds=task[0], col=task[1], seed=task[-1], model=tag, epoch=epoch,
                                   NMAE=mae, NRMSE=rmse, objective=score, selected=int(obj[tag]["best"] == epoch)))
    write("validation", traces)
    selection = dict(main="dual_gate", validation_epochs=STOPS, sources=stamp,
                     objective="mean of two validation error ratios to TQD, after averaging H=5,20",
                     training="Adam lr=0.01 full batch, 0.75 normalized MAE + 0.25 normalized RMSE")
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf8")
    refs = {(r["ds"], int(r["col"]), int(r["seed"]), int(r["h"]), r["model"]):
            [float(r["NMAE"]), float(r["NRMSE"])] for r in rows(PRIOR / "scores.csv")
            if r["model"] in ("base", "fusion")}
    assert len(refs) == 800
    records, stats = [], []
    max_dev = 0.
    for i, job in enumerate(jobs, 1):
        task, extra = job
        ds, col, _, _, _, seed = task
        meta = dict(cohort="extra" if extra else "original", ds=ds, col=col, seed=seed)
        w, net, phase, path = inputs(job, frozen, layers)
        obj = checked(path, task, stamp)
        a, args, original = batch(w, net, phase, "test")
        torch.manual_seed(seed)
        initial = LASCGate().eval()(*args)["prediction"].numpy()
        preds = dict(base=a["b"], fusion=original, initial=initial)
        for tag in CASES:
            out = restore(obj, tag)(*args)
            preds[tag] = out["prediction"].numpy()
            if tag == "dual_gate":
                t, f = out["temporal_gate"].numpy(), out["spectral_gate"].numpy()
            else:
                np.testing.assert_allclose((out["temporal_gate"] + out["spectral_gate"]).numpy(),
                                           1., atol=2.e-7, rtol=0.)
        for name, pred in preds.items():
            assert np.isfinite(pred).all() and (pred >= 0).all()
            for h, pair in zip(HORIZONS, metrics(a, pred)):
                if name in ("base", "fusion"):
                    ref = refs.pop((ds, col, seed, h, name))
                    np.testing.assert_allclose(pair, ref, atol=1.e-8, rtol=0.)
                    max_dev = max(max_dev, float(np.max(np.abs(pair - ref))))
                records.append(dict(**meta, h=h, model=name, NMAE=pair[0], NRMSE=pair[1]))
        if i == 1:
            j = np.flatnonzero(a["m"].all(axis=1))[0]
            write("example", [dict(**meta, first_target=2400 + int(j), h=k+1, T=args[0][j,k].item(),
                                   F=args[1][j,k].item(), fast_share=args[2][j,k].item(),
                                   g_T=t[j,k], g_F=f[j,k], gate_sum=t[j,k]+f[j,k],
                                   forecast=preds["dual_gate"][j,k], truth=a["y"][j,k]) for k in range(20)])
        for k in range(20):
            valid = a["m"][:len(t)-19, k]
            gt, gf = t[:len(t)-19,k][valid], f[:len(t)-19,k][valid]
            stats.append(dict(**meta, lead=k+1, n=len(gt), g_T=gt.mean(), g_F=gf.mean(),
                              sum_mean=(gt+gf).mean(), abs_sum_deviation=np.abs(gt+gf-1).mean(),
                              sum_below_one=(gt+gf<1).mean(), sum_above_one=(gt+gf>1).mean()))
        if i % 50 == 0:
            print("Scored", i, "matched cases", flush=True)
    assert not refs and len(records) == 2000
    print("Maximum deviation from archived scores", max_dev)
    write("scores", records)
    write("gates", stats)
    summarize(records)
