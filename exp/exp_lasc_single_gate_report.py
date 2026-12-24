"""Test single-gate forecasts without refitting either branch or any previous gate."""
import json
import numpy as np
import torch

from exp import exp_lasc_gate as prior
from exp.exp_lasc_gate_report import summarize
from exp.exp_lasc_single_gate import OUT, checkpoint, restore, save_csv
from layers.LASCSingleGate import LASCSingleGate


@torch.no_grad()
def evaluate(jobs, frozen, layers, sources):
    validations, coefficients = [], []
    for job in jobs:
        task, extra = job
        rec = prior.checked(checkpoint(job), task, sources)
        assert rec["best"] == min(rec["trace"], key=lambda v: v[3])[0]
        ds, col, _, _, _, seed = task
        meta = dict(cohort="extra" if extra else "original", ds=ds, col=col, seed=seed)
        for epoch, mae, rmse, obj in rec["trace"]:
            validations.append(dict(**meta, epoch=epoch, NMAE=mae, NRMSE=rmse,
                                    objective=obj, selected=int(epoch == rec["best"])))
        a, b = rec["state"]["projection"].tolist()
        coefficients.append(dict(**meta, epoch=rec["best"], w_T=a, w_F=b, sum_projection=a+b))
    save_csv("validation", validations)
    save_csv("projection", coefficients)
    info = dict(main="single_gate", validation_epochs=prior.STOPS, sources=sources, parameters=23,
                training="Adam 0.01, full batch, 0.75 NMAE + 0.25 NRMSE",
                selection="per path and seed, validation mean error ratios to frozen TQD")
    (OUT / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    ref = {(r["ds"], int(r["col"]), int(r["seed"]), int(r["h"]), r["model"]):
           np.array([float(r["NMAE"]), float(r["NRMSE"])]) for r in prior.rows(prior.OUT / "scores.csv")}
    assert len(ref) == 2000
    records, gate_stats = [], []
    worst = 0.
    for i, job in enumerate(jobs, 1):
        task, extra = job
        ds, col, _, _, _, seed = task
        meta = dict(cohort="extra" if extra else "original", ds=ds, col=col, seed=seed)
        w, net, phase, old_path = prior.inputs(job, frozen, layers)
        record = prior.checked(checkpoint(job), task, sources)
        model = restore(record)
        old = prior.checked(old_path, task, sources[:4])
        a, args, rule = prior.batch(w, net, phase, "test")
        out = model(*args)
        g, delta, y = [out[key].numpy() for key in ("gate", "delta", "prediction")]
        assert np.isfinite(y).all() and (y >= 0).all() and (g >= 0).all() and (g <= 1).all()
        torch.manual_seed(seed)
        init = LASCSingleGate().eval()(*args)["prediction"].numpy()
        preds = dict(base=a["b"], fusion=rule, initial=init, single_gate=y)
        for tag in prior.CASES:
            preds[tag] = prior.restore(old, tag)(*args)["prediction"].numpy()
        for tag, pred in preds.items():
            for h, pair in zip(prior.HORIZONS, prior.metrics(a, pred)):
                if tag != "single_gate":
                    archived = ref.pop((ds, col, seed, h, tag))
                    # The initial residual forecast uses a different float32 evaluation order.
                    tol = 2.e-7 if tag == "initial" else 1.e-10
                    np.testing.assert_allclose(pair, archived, atol=tol, rtol=0.)
                    if tag != "initial":
                        worst = max(worst, float(abs(pair - archived).max()))
                records.append(dict(**meta, h=h, model=tag, NMAE=pair[0], NRMSE=pair[1]))
        if i == 1:
            j = np.flatnonzero(a["m"].all(axis=1))[0]
            save_csv("example", [dict(**meta, first_target=2400+int(j), h=k+1, T=args[0][j,k].item(),
                                      F=args[1][j,k].item(), fast_share=args[2][j,k].item(),
                                      gate=g[j,k], delta=delta[j,k], adjustment=y[j,k]-a["b"][j,k],
                                      forecast=y[j,k], truth=a["y"][j,k]) for k in range(20)])
        for k in range(20):
            valid = a["m"][:len(y)-19, k]
            values = g[:len(y)-19,k][valid]
            diff = (y-a["b"])[:len(y)-19,k][valid]
            gate_stats.append(dict(**meta, lead=k+1, n=len(values), gate_mean=values.mean(),
                                   upward=(diff > 0).mean(), downward=(diff < 0).mean(),
                                   mean_abs_adjustment=abs(diff).mean()))
        if i % 50 == 0:
            print("Scored", i, "paired gate cases", flush=True)
    assert not ref and len(records) == 2400
    print("Max deviation from prior TQD, fusion, dual and Softmax metrics:", worst)
    save_csv("scores", records)
    save_csv("gates", gate_stats)
    summarize(records, candidate="single_gate", save=save_csv)
