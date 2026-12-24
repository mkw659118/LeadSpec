"""Fixed, paired calibration experiments on frozen LeadSpec archives."""
import json
from pathlib import Path

import numpy as np
import torch

from configs.LeadSpecConfig import DEFAULTS, SEEDS, TASKS
from configs.SASCConfig import ARCHIVE
from exp import exp_leadspec as ref
from exp.exp_pgsc_folds import cache as fold_path
from exp.exp_sasc import reference_index
from layers.LeadSpec import LeadSpecCalibration
from modules.CalibrationStudy import CalibratedLeadSpec

MAIN = ("hier", "incr")
OLD = ("TQD", "LeadSpec", "last_only", "no_anchor", "no_level", "fixed_band",
       "time_mean", "no_inverse", "fixed_no_inverse")
NEW = ("hier", "incr", "parallel", "hier_reverse", "hier_raw", "hier_flat", "hier_fixed",
       "hier_mean", "incr_only", "incr_shared", "incr_reverse", "incr_flat", "incr_fixed", "incr_mean")
CORE = {"hier": ("last_only", "no_anchor", "parallel", "hier_raw", "hier_reverse"),
        "incr": ("last_only", "incr_only", "parallel", "incr_shared", "incr_reverse")}
ENDS = {"dynamic": "LeadSpec", "fixed": "fixed_band", "mean": "time_mean"}
EPS = 1.e-8
SRC = ("layers/CalibrationStudy.py", "modules/CalibrationStudy.py", "exp/exp_calibration_study.py")
STUDY = "LeadSpec calibration comparison"


def load(folder, stem):
    return json.loads((folder / (stem + ".json")).read_text(encoding="utf8"))


def plan():
    return dict(study=STUDY, tasks=TASKS, seeds=SEEDS, jobs=ref.JOBS, folds=ref.FOLDS,
                split=[2100, 300, 600], settings=vars(DEFAULTS), archive=str(ARCHIVE),
                conditions=ref.CONDITIONS, primary=MAIN, new=NEW, reused=OLD, core_controls=CORE,
                sources={f: ref.sign(ref.ROOT/f) for f in SRC}, archived_sources=ref.fingerprint(),
                primary_outcome="Clean timestamp aggregate, both NMAE and NRMSE lower than LeadSpec. "
                    "Within each H average seeds then networks equally. Also disclose both networks.",
                mechanism="Compare to each re-fitted core control, record simultaneous paired wins. "
                    "Assess fixed filter, time mean and flat weights separately. No test-set selection.",
                intervals="Paired circular time blocks of length 96, sensitivity 48. 3000 repeats, "
                    "all seeds and leads together per dataset. Pointwise 95% intervals.",
                coefficients="a_D,a_R,b_D,b_R. Each weight is a+b/h. Average three training-fold "
                    "coefficient vectors, and separately average fold-specific projection vectors.",
                hier="Use saved last_only then regress remaining error on S-P where P=T+u*D. "
                     "Only the final forecast is nonnegative clipped. Reverse starts with no_anchor.",
                incr="D=x_last-T, R=S-T. Estimate rho=sum(D*R)/(sum(D*D)+1e-8) within each "
                     "training fold by lead. Jointly fit D and R-rho*D. No validation or test fit.",
                ridge=DEFAULTS.ridge, selection="None", test_clock=[2400,3000])


def project(d, r, valid, shared=False):
    """Zero-intercept projection in normalized units, using a single training fold."""
    x, z = np.where(valid, d, 0.), np.where(valid, r, 0.)
    axis = None if shared else 0
    rho = (x*z).sum(axis) / ((x*x).sum(axis) + EPS)
    return np.broadcast_to(rho, (d.shape[1],)).copy()


def fit_readout(y, base, valid, q, *columns, flat=False):
    z = np.stack(columns, axis=-1)
    if not flat:
        z = np.concatenate([z, z/q[:, None]], -1)
    w, = ref.six.fit_readouts(z, y, base, valid, True, (DEFAULTS.ridge,))
    return np.r_[w, np.zeros_like(w)] if flat else w


def weight(pair, q):
    return pair[0] + pair[1]/q


def pair(u, v):
    return np.column_stack([u, v]).ravel()


def features(x, s, b, cache):
    # Reuse exactly the original validity mask for D as well as the spectral signal.
    r = {}
    for name, source in ENDS.items():
        two = LeadSpecCalibration.features(x, s, b, cache[source]).numpy()
        r[name] = two[..., 0]
        if name == "dynamic":
            d = two.sum(-1)
    return d, r


def fit_fold(y, valid, t, d, endpoints, archived):
    q = np.arange(1, y.shape[1]+1, dtype=float)
    u, v = np.asarray(archived["last_only"]), np.asarray(archived["no_anchor"])
    r = endpoints["dynamic"]
    local = weight(u, q)*d
    first_s = weight(v, q)*r
    flat = fit_readout(y, t, valid, q, d, flat=True)
    const = weight(flat, q)*d
    w, rho = {}, {}
    for key, a in endpoints.items():
        suffix = "" if key == "dynamic" else "_"+key
        w["hier"+suffix] = pair(u, fit_readout(y, t+local, valid, q, a-local))
        rho[key] = project(d, a, valid)
        w["incr"+suffix] = fit_readout(y, t, valid, q, d, a-rho[key]*d)
    w["hier_reverse"] = pair(fit_readout(y, t+first_s, valid, q, d-first_s), v)
    w["hier_raw"] = pair(u, fit_readout(y, t+local, valid, q, r))
    w["hier_flat"] = pair(flat, fit_readout(y, t+const, valid, q, r-const, flat=True))
    w["parallel"] = fit_readout(y, t, valid, q, d, r)
    rho["shared"] = project(d, r, valid, True)
    rho["reverse"] = rho["dynamic"][::-1]
    for k in ("shared", "reverse"):
        w["incr_"+k] = fit_readout(y, t, valid, q, d, r-rho[k]*d)
    innovation = r-rho["dynamic"]*d
    w["incr_only"] = pair(np.zeros(2), fit_readout(y, t, valid, q, innovation))
    w["incr_flat"] = fit_readout(y, t, valid, q, d, innovation, flat=True)
    if set(w) != set(NEW):
        raise RuntimeError("Incomplete calibration set")
    # The unregularized cross-product must equal epsilon*rho under this projection.
    dot = np.sum(np.where(valid, d*innovation, 0.), axis=0)
    np.testing.assert_allclose(dot, EPS*rho["dynamic"], atol=1.e-9, rtol=1.e-5)
    return dict(weights={k: v.tolist() for k, v in w.items()},
                rho={k: v.tolist() for k, v in rho.items()},
                projection_max_error=float(np.max(abs(dot-EPS*rho["dynamic"]))))


def average(folds, field):
    return {k: np.mean([f[field][k] for f in folds], axis=0).tolist() for k in folds[0][field]}


def fit_task(ds, h, archive):
    folds = {s: [] for s in SEEDS}
    q = torch.arange(1, h+1).float()
    layer = LeadSpecCalibration()
    for i, (start, end) in enumerate(ref.FOLDS):
        x, s, y, valid, idx, _, scale, saved = ref.get_block(ds, h, i)
        if int(idx[0]) != start or int(idx[-1])+h != end or end > 2100:
            raise ValueError("Unexpected calibration interval")
        cache = ref.candidates(x, q, layer, False)
        for seed, ck in zip(SEEDS, saved):
            prior = archive[ref.code(ds, h, seed)]
            if ck["scale"] != scale or prior["folds"][i]["factor"] != scale:
                raise ValueError("Mismatched training normalization")
            b = ck["pred"].double()
            d, r = features(x, s, b, cache)
            row = fit_fold(y, valid, b.numpy(), d, r, prior["estimates"][i])
            row["source_sha256"] = ref.sign(fold_path((ds, h, seed), start))
            folds[seed].append(row)
    jobs = {}
    for seed, records in folds.items():
        tag = ref.code(ds, h, seed)
        w = average(records, "weights")
        np.testing.assert_array_equal(w["hier"][::2], archive[tag]["weights"]["last_only"])
        np.testing.assert_array_equal(w["hier_reverse"][1::2], archive[tag]["weights"]["no_anchor"])
        jobs[tag] = dict(horizon=h, folds=records, weights=w, rho=average(records, "rho"))
    return jobs


def predict_all(t, d, endpoints, job):
    """Vectorized controls and an independent NumPy version of each full readout."""
    q = np.arange(1, t.shape[1]+1, dtype=float)
    preds = {}
    for name, w in job["weights"].items():
        u, v = weight(w[::2], q), weight(w[1::2], q)
        key = name.split("_")[-1]
        r = endpoints.get(key, endpoints["dynamic"])
        if name == "hier_reverse":
            p = t + v*r + u*(d-v*r)
        elif name.startswith("hier") and name != "hier_raw":
            p = t + u*(1-v)*d + v*r
        elif name.startswith("incr"):
            rho = np.asarray(job["rho"].get(key, job["rho"]["dynamic"]))
            p = t + (u-v*rho)*d + v*r
        else:
            p = t + u*d + v*r
        preds[name] = np.maximum(0., p)
    return preds


def evaluate(out, jobs, index):
    folder = out/"windows"
    folder.mkdir()
    scores, files = [], []
    for ds, h in TASKS:
        x, s, y, mask, idx, nets, scale, _ = ref.get_block(ds, h, DEFAULTS.folds)
        if not mask.all() or int(idx[0]) != 2400 or int(idx[-1])+h != 3000:
            raise RuntimeError("Incomplete test window grid")
        q = torch.arange(1, h+1).float()
        layer = LeadSpecCalibration()
        clean_cache = ref.candidates(x, q, layer, False)
        truth = (y*scale).astype("f")
        for seed, net in zip(SEEDS, nets):
            tag = ref.code(ds, h, seed)
            job = jobs[tag]
            models = {k: CalibratedLeadSpec.from_job(job, k, tqd=net) for k in MAIN}
            data = {"truth": truth, "indices": idx.numpy()}
            info = dict(dataset=ds, horizon=h, seed=seed)
            with np.load(index[tag], allow_pickle=False) as old:
                np.testing.assert_array_equal(truth, old["truth"])
                np.testing.assert_array_equal(idx.numpy(), old["indices"])
                for condition in ref.CONDITIONS:
                    clean = condition == "clean"
                    prefix = "" if clean else "block_"
                    xx, ss = (x, s) if clean else ref.six.missing(x, s, idx, "block", seed)
                    # Run the frozen TQD once for both methods so training-scale precision is preserved.
                    live, b = models["hier"](xx, ss, q, return_base=True)
                    np.testing.assert_array_equal(old[prefix+"TQD"], (b.numpy()*scale).astype("f"))
                    cache = clean_cache if clean else ref.candidates(xx, q, layer, False)
                    d, r = features(xx, ss, b, cache)
                    pred = predict_all(b.numpy(), d, r, job)
                    actual = {"hier": live, "incr": models["incr"].calibration(xx, ss, b, q)}
                    for k, v in actual.items():
                        np.testing.assert_allclose(pred[k], v.numpy(), rtol=1.e-10, atol=1.e-11)
                        pred[k] = v.numpy()
                    for name in NEW:
                        a = (pred[name]*scale).astype("f")
                        if not np.isfinite(a).all() or np.min(a) < 0.:
                            raise ValueError("Invalid prediction "+tag+" "+name)
                        data[prefix+name] = a
                        scores.append(dict(**info, condition=condition, variant=name,
                                           windows=len(x), targets=600,
                                           **ref.prior.vals(ref.prior.score(ds, truth, a))))
            target = folder/(tag+".npz")
            np.savez_compressed(target, **data)
            files.append(dict(**info, file=target.name, sha256=ref.sign(target),
                              tqd_sha256=ref.sign(ref.backbone.path_for((ds,h,seed))),
                              archive_sha256=ref.sign(index[tag])))
        print("test", ds, h, len(SEEDS), "paired seeds", flush=True)
    ref.prior.save(out/"per_seed_new.csv", scores)
    ref.prior.save(out/"manifest.csv", files)
    paths = ("plan.json", "fit.json", "per_seed_new.csv", "manifest.csv")
    ref.write_json(out/"evaluation.json", {n: ref.sign(out/n) for n in paths})


@torch.no_grad()
def run(config):
    torch.set_num_threads(1)
    out = Path(config.output_dir)
    stage = config.study_stage
    if stage == "plan":
        print(json.dumps(plan(), indent=2))
        return
    if stage == "full":
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Choose a new empty output folder to preserve prior runs.")
        index = reference_index()
        archived = ref.load_fit(ARCHIVE)["jobs"]
        out.mkdir(parents=True, exist_ok=True)
        ref.write_json(out/"plan.json", plan())
        jobs = {}
        for ds, h in TASKS:
            jobs.update(fit_task(ds, h, archived))
            print("fit", ds, h, len(SEEDS), "seeds, reused prefix predictions", flush=True)
        if set(jobs) != set(index):
            raise ValueError("Missing calibration fits")
        ref.write_json(out/"fit.json", dict(jobs=jobs, archive_fit=ref.sign(ARCHIVE/"fit.json"),
                                           plan=ref.sign(out/"plan.json")))
        evaluate(out, load(out, "fit")["jobs"], index)
    from exp.exp_calibration_report import verify, report
    verify(out)
    if stage != "verify":
        report(out)
