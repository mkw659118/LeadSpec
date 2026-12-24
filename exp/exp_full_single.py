"""Train only missing single gates and score all full-window prefixes."""
import json
import time
import numpy as np
import torch

from exp import exp_lasc_gate as gate
from exp import exp_lasc_single_gate as single
from exp.exp_lasc_fusion import fit_phase, PERIOD
from exp.exp_lasc_full import GATES, SCORES, model_file, save_json
from exp.exp_lasc_leads import signature, prefix
from exp.exp_lasc_supplement import H, stream, ckpt, newnet
from exp.exp_selective_lasc import alignment
from script.compare_selective_lasc import metrics
from layers.LASCSingleGate import LASCSingleGate


def files(task, cohort):
    name = ckpt(task)
    return (model_file(task, cohort),
            (single.CK if cohort == "matched40" else GATES) / name.name,
            SCORES / (name.stem + ".json"))


def evaluate(a, pred):
    result = []
    for h in H:
        # alignment() is the legacy minimum=5 scorer. a retains all 600 origins.
        mask, _, _, _, mean = alignment(a["m"][:-4], h, 5)
        y = a["y"] * a["k"]
        mean_y = mean(y)
        assert len(mask) == len(y)-h+1 and mask[:, -1].any()
        for name, p in pred.items():
            assert np.isfinite(p).all() and (p >= 0).all()
            f = p*a["k"]
            u = metrics(y[:len(mask), :h][mask], f[:len(mask), :h][mask])
            g = metrics(mean_y, mean(f))
            last = metrics(y[:len(mask), h-1][mask[:, -1]], f[:len(mask), h-1][mask[:, -1]])
            assert np.isfinite([u, g, last]).all()
            if name in ("base", "single_gate"):
                np.testing.assert_allclose(u[:2], prefix(a, p, h), rtol=1.e-10, atol=1.e-10)
            result.append(dict(h=h, model=name, cells=int(mask.sum()), targets=len(mean_y),
                               NMAE=u[0], NRMSE=u[1], COS=u[2], aggregate_NMAE=g[0], aggregate_NRMSE=g[1],
                               aggregate_COS=g[2], last_NMAE=last[0], last_NRMSE=last[1]))
    return result


def run_case(task, cohort, stage, sources, ref, archive, coeffs):
    src, gate_path, path = files(task, cohort)
    ds, col, _, _, name, seed = task
    digest = signature(src)
    if cohort == "matched40":
        assert digest == archive[ds, col, seed]
    pack = torch.load(src, map_location="cpu", weights_only=True)
    expected = (*task[:4], "fresh", seed) if cohort == "main2" else task
    assert tuple(pack["task"]) == expected and int(np.argmin(pack["score"]))+1 == pack["best"]
    net = newnet(name).eval().requires_grad_(False)
    net.load_state_dict(pack["state"], strict=True)
    w = stream(*task[:4])
    phase = fit_phase(w, ds, 2100)
    if cohort == "matched40":
        np.testing.assert_allclose(phase.coef.numpy(), coeffs[ds, col], rtol=0., atol=1.e-12)
    if not gate_path.exists():
        if cohort == "matched40" or stage == "single-full-score":
            raise FileNotFoundError(gate_path)
        tr = gate.training_table(gate.batch(w, net, phase, "train"))
        valid = gate.batch(w, net, phase, "val")
        obj = single.fit(tr, valid, seed)
        obj.update(task=task, source=sources, cells=len(tr[0]), tqd=digest,
                   period=PERIOD[ds], phase=phase.coef.clone())
        tmp = gate_path.with_suffix(".partial")
        torch.save(obj, tmp)
        tmp.replace(gate_path)
    obj = gate.checked(gate_path, task, sources)
    if cohort != "matched40":
        assert obj["tqd"] == digest and obj["period"] == PERIOD[ds]
        torch.testing.assert_close(obj["phase"], phase.coef, rtol=0., atol=1.e-12)
    assert obj["best"] == min(obj["trace"], key=lambda r:r[-1])[0]
    if stage == "single-full-fit":
        return
    with torch.no_grad():
        model = single.restore(obj)
        a, args, rule = gate.batch(w, net, phase, "test")
        output = model(*args)
        t, f, fast, _, valid = args
        y = output["prediction"].numpy()
        weights = output["gate"].numpy()
        delta = output["delta"].numpy()
        np.testing.assert_allclose(y, np.maximum(0., a["b"]+weights*delta), rtol=0., atol=1.e-12)
        torch.manual_seed(seed)
        initial = LASCSingleGate().eval()(*args)["prediction"].numpy()
        pred = dict(base=a["b"], fusion=rule, initial=initial, single_gate=y)
        result = evaluate(a, pred)
        if cohort == "matched40":
            for row in result:
                if row["h"] in gate.HORIZONS:
                    pair = ref[ds, col, seed, row["h"], row["model"]]
                    np.testing.assert_allclose([row["NMAE"], row["NRMSE"]], pair, rtol=0., atol=1.e-10)
        # Keep exact paired forecasts; the last 19 incomplete origins remain masked at scoring time.
        npz = path.with_suffix(".npz")
        tmp = npz.with_suffix(".partial")
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, truth=a["y"], mask=a["m"], temporal=a["b"], single_gate=y,
                                spectral=f.numpy(), gate=weights.astype("f"), fast_share=fast.numpy().astype("f"),
                                train_mean=w.statistics.scale[0], factor=a["k"], first_target=2400)
        tmp.replace(npz)
        leads = []
        for j in range(20):
            m = a["m"][:-19,j]
            measure = lambda arr: arr[:-19,j][m]
            yy = measure(a["y"])*a["k"]
            r = metrics(yy, measure(a["b"])*a["k"])
            s = metrics(yy, measure(y)*a["k"])
            leads.append(dict(lead=j+1, gate=float(measure(weights).mean()), cells=int(m.sum()),
                              T_NMAE=r[0], T_NRMSE=r[1], NMAE=s[0], NRMSE=s[1]))
    save_json(path, dict(task=task, cohort=cohort, source=sources, tqd=digest,
                         backend=pack.get("engine", "archived CPU"), gate_sha=signature(gate_path),
                         predictions_sha=signature(npz), tqd_epoch=int(pack["best"]), epochs=len(pack["score"]),
                         gate_epoch=obj["best"], trace=obj["trace"], projection=model.projection.tolist(),
                         phase=phase.coef.tolist(), scores=result, by_lead=leads))


def process(jobs, stage):
    sources = single.stamp()
    archive = {(r["ds"], int(r["col"]), int(r["seed"])):r["sha256"]
               for r in gate.rows(gate.PRIOR / "checkpoints.csv")}
    coeffs = {(r["ds"], int(r["col"])):json.loads(r["coef"]) for r in gate.rows(gate.PRIOR / "harmonics.csv")}
    ref = {(r["ds"], int(r["col"]), int(r["seed"]), int(r["h"]), r["model"]):
           (float(r["NMAE"]),float(r["NRMSE"])) for r in gate.rows(single.OUT / "scores.csv")}
    pending = list(jobs)
    done, start = 0, time.monotonic()
    last_progress = start
    while pending:
        missing = []
        for task, cohort in pending:
            src, target, case = files(task, cohort)
            if case.exists() and case.with_suffix(".npz").exists() and target.is_file():
                continue
            if not src.exists():
                if stage != "single-full-ready":
                    raise FileNotFoundError(src)
                missing.append((task, cohort))
                continue
            run_case(task, cohort, stage, sources, ref, archive, coeffs)
            done += 1
            last_progress = time.monotonic()
            if done == 1 or done % 50 == 0:
                print("Completed", done, "new cases in", round(last_progress-start, 1), "s", flush=True)
        pending = missing
        if pending:
            if time.monotonic() - last_progress > 240:
                raise TimeoutError("Waiting for TQD files. Resume this shard when training is complete.")
            time.sleep(3)
    print("Done", done, "new cases of", len(jobs), flush=True)
