"""PGSC calibration from rolling forecasts, independent validation and locked evaluation."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from exp import exp_datp_main as main
from exp.exp_lasc_fusion import PERIOD
from exp.exp_pgsc_folds import OUT, FOLDS, WARMUP, block, cache, load_fold
from exp.exp_selective_lasc import alignment
from layers.PGSC import PGSC
from script.compare_selective_lasc import metrics

STRENGTHS = (0., .25, .5, .75, 1.)
LOCK = OUT/"selection.json"
CK = OUT/"calibrators"
sign = main.signature


def emit(name, rows):
    path = OUT/(name+".csv")
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as fd:
        writer = csv.DictWriter(fd, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sources():
    return {**main.sources(), **{file.name:sign(file) for file in (
        Path(__file__), main.ROOT/"exp/exp_pgsc_folds.py", main.ROOT/"layers/PGSC.py",
        main.ROOT/"script/compare_selective_lasc.py")}}


def original():
    archive = json.loads((main.OUT/"verified.json").read_text(encoding="utf8"))
    if archive["status"] != "passed":
        raise RuntimeError("Need verified original experiments")
    for name,digest in archive["sha256"].items():
        if sign(main.OUT/name) != digest:
            raise ValueError("Original result changed: "+name)
    result = {(r["dataset"],int(r["horizon"]),int(r["seed"])): r for r in rows(main.OUT/"manifest.csv")}
    if set(result) != set(main.JOBS):
        raise ValueError("Expected the original four settings and ten seeds")
    for job,r in result.items():
        if sign(main.path_for(job)) != r["sha256"]:
            raise ValueError("Unexpected TQD checkpoint: "+str(job))
    return result


def fit_gain(z, target, base, mask):
    """Fit a nine-coefficient gain estimate on a single strictly out-of-time block.

    For error e=y-T and correction d, squared gain is 2*e*d-d*d.
    Maximize its regularized combination with smooth absolute-error reduction.
    Give equal total mass to the timestamp aggregate and the fixed-lead scores.
    """
    h = mask.shape[1]
    *_, avg = alignment(mask, h, h)
    error = np.where(mask, target-base, 0.)
    ea = avg(error)
    za = np.stack([avg(v) for v in z.transpose(2,0,1)], axis=-1)
    y = np.concatenate([ea, error[mask]])
    features = np.vstack([za, z[mask]])
    # Denominators make each loss relative to the corresponding TQD risk.
    def weights(fn):
        den = np.maximum(fn(error).sum(0), 1.e-10)
        aggregate = np.full_like(ea, .5/max(fn(ea).sum(), 1.e-10))
        individual = np.broadcast_to(.5/(h*den), error.shape)[mask]
        return np.concatenate([aggregate,individual])
    wa, ws = weights(np.abs), weights(np.square)
    beta = np.zeros(features.shape[1])
    for _ in range(10):
        err = y-features@beta
        weight = .5*wa/np.sqrt(err**2+.04**2)+.5*ws
        gram = features.T*weight
        beta = np.linalg.solve(gram@features+.03*np.eye(len(beta)), gram@y)
    if not np.isfinite(beta).all():
        raise ValueError("Invalid calibration coefficients")
    return torch.from_numpy(beta)


def time_grid(first, n, horizon):
    return torch.arange(n)+first, torch.arange(1,horizon+1,dtype=torch.float32)


def frozen(job):
    ds,h,_ = job
    data = main.dataset(ds,h)
    saved = main.load(job)
    net = main.newnet("TQD").eval().requires_grad_(False)
    net.load_state_dict(saved["tqd"])
    return data,net,saved


@torch.no_grad()
def calibrate(job, w, net, saved):
    ds,h,seed = job
    model = PGSC(PERIOD[ds]).eval()
    model.season.fitted.fill_(True)
    trace = []
    for j,(cut,end) in enumerate(FOLDS):
        part = load_fold(job,cut)
        x,s,y,mask = block(w,cut,end,part["scale"])
        starts,q = time_grid(cut,len(x),h)
        model.season.coef.copy_(part["phase"])
        aux = main.newnet("TQD").eval()
        aux.load_state_dict(part["state"])
        t = main.predict(aux,x,s,q).double()
        torch.testing.assert_close(t,part["pred"].double(),rtol=0.,atol=0.)
        z = model.features(x,s,t,starts,q).numpy()
        coef = fit_gain(z,y,t.numpy(),mask)
        model.readout[j].copy_(coef)
        trace.append(dict(dataset=ds, horizon=h, seed=seed, fit_end=cut-WARMUP, stop_end=cut,
                          first_target=cut, end_exclusive=end, windows=len(x), best=part["at"],
                          epochs=part["epochs"], checksum=sign(cache(job,cut))))
    model.season.coef.copy_(saved["phase"])
    phase = main.fit_phase(w,ds,2100)
    torch.testing.assert_close(phase.coef, saved["phase"],rtol=0.,atol=1.e-12)
    x,s,y,mask = block(w,2100,2400,w.factor)
    starts,q = time_grid(2100,len(x),h)
    t = main.predict(net,x,s,q).double()
    z = model.features(x,s,t,starts,q)
    *_, avg = alignment(mask,h,h)

    def report(v):
        a = metrics(avg(y)*w.factor,avg(v)*w.factor)
        b = metrics(y[mask]*w.factor,v[mask]*w.factor)
        return np.array([*a[:2],*b[:2]])
    ref = report(t.numpy())
    val = []
    for strength in STRENGTHS:
        model.strength.fill_(strength)
        pred = model.calibrate(t,z)["prediction"].numpy()
        vals = report(pred)
        val.append(dict(dataset=ds,horizon=h,seed=seed,strength=strength,
                        aggregate_NMAE=vals[0],aggregate_NRMSE=vals[1],
                        direct_NMAE=vals[2],direct_NRMSE=vals[3],relative_loss=float((vals/ref).mean())))
    return model,trace,val


def select():
    manifest = original()
    fp = sources()
    val,roll,models = [],[],{}
    for job in main.JOBS:
        net,tr,v = calibrate(job,*frozen(job))
        models[job] = net
        roll.extend(tr)
        val.extend(v)
    scores = {s:float(np.mean([r["relative_loss"] for r in val if r["strength"]==s])) for s in STRENGTHS}
    chosen = min(STRENGTHS, key=lambda s:(scores[s],s))
    CK.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for job,model in models.items():
        model.strength.fill_(chosen)
        f = CK/main.path_for(job).name
        tmp = f.with_suffix(".partial")
        torch.save(dict(job=job, tqd_sha256=manifest[job]["sha256"],state=model.state_dict()),tmp)
        tmp.replace(f)
        hashes[f.name] = sign(f)
    emit("validation",val)
    emit("rolling",roll)
    protocol = dict(sources=fp, training_data=main.HASH, horizons=main.HORIZONS, seeds=main.SEEDS,
                    split=[2100,300,600], folds=FOLDS, inner_validation=WARMUP, history=96,
                    criterion="Mean of aggregate and pooled-window NMAE/NRMSE relative to TQD on validation, all 40 runs",
                    scores=scores,strength=chosen,calibrators=hashes,validation_sha256=sign(OUT/"validation.csv"),
                    rolling_sha256=sign(OUT/"rolling.csv"))
    LOCK.write_text(json.dumps(protocol,indent=2),encoding="utf8")
    print("Validation relative loss",scores,"selected",chosen,flush=True)


def locked():
    choice = json.loads(LOCK.read_text(encoding="utf8"))
    if (choice["sources"]!=sources() or choice["validation_sha256"]!=sign(OUT/"validation.csv")
            or choice["rolling_sha256"]!=sign(OUT/"rolling.csv")):
        raise ValueError("Calibration recipe or evidence changed. Run pgsc-main-fit again.")
    if choice["strength"] != float(min(choice["scores"],key=choice["scores"].get)):
        raise ValueError("Strength does not match the validation decision")
    return choice


def restore(job,choice):
    f = CK/main.path_for(job).name
    if sign(f)!=choice["calibrators"][f.name]:
        raise ValueError("Calibration checkpoint has changed")
    obj = torch.load(f,map_location="cpu",weights_only=True)
    if obj["job"]!=job or obj["tqd_sha256"]!=sign(main.path_for(job)):
        raise ValueError("Wrong frozen TQD")
    model = PGSC(PERIOD[job[0]]).eval()
    model.load_state_dict(obj["state"])
    if model.strength.item()!=choice["strength"]:
        raise ValueError("Mismatch in global strength")
    return model


def study(stage):
    if stage=="pgsc-main-fit" or (stage=="pgsc-main" and not LOCK.exists()):
        select()
    if stage!="pgsc-main-fit":
        from exp.exp_pgsc_report import evaluate
        evaluate(locked(),original())
