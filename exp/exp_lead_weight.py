"""Paired LeadSpec weight functions. Only new calibration coefficients are trained."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from configs.LeadSpecConfig import DEFAULTS, TASKS, SEEDS, HORIZONS
from configs.LeadWeightConfig import (ARCHIVE_KEYS, CALIBRATION, SCHEDULE, CANDIDATES, MODELS,
                                      ALL, OLD, NEW, PRIMARY, SHAPES, ablations)
from configs.SASCConfig import ARCHIVE
from exp import exp_leadspec as ref
from exp.exp_pgsc_folds import cache as fold_path
from exp.exp_sasc import reference_index
from exp.exp_calibration_study import load, average
from exp.exp_calibration_report import check_hash, save, read, KEY, ERR, METRICS, _aggregate, _metrics
from layers.LeadWeight import bases
from modules.LeadWeight import LeadWeight

SOURCES = ("configs/LeadWeightConfig.py","layers/LeadWeight.py","modules/LeadWeight.py",
           "exp/exp_lead_weight.py","exp/exp_calibration_schedule.py",
           "exp/exp_calibration_study.py","exp/exp_calibration_analysis.py",
           "exp/exp_sasc_report.py","exp/exp_calibration_report.py")
STUDY = "LeadSpec weight study"


def sources():
    return {**ref.fingerprint(),**{p:ref.sign(ref.ROOT/p) for p in SOURCES}}


def archives():
    index = reference_index()
    check_hash(CALIBRATION/"evaluation.json",load(CALIBRATION,"verified")["evaluation_sha256"])
    for file,digest in load(CALIBRATION,"evaluation").items():
        check_hash(CALIBRATION/file,digest)
    schedule = load(SCHEDULE,"verified")
    if schedule["status"]!="pass" or schedule["jobs"]!=len(index):
        raise ValueError("Missing matched linear control")
    for file,digest in schedule["files"].items():
        check_hash(SCHEDULE/file,digest)
    p = load(SCHEDULE,"plan")
    check_hash(CALIBRATION/"evaluation.json",p["original"])
    check_hash(ref.ROOT/"exp"/"exp_calibration_schedule.py",p["source"])
    for h in HORIZONS:
        np.testing.assert_array_equal(bases(h)["linear"],p["functions"][str(h)]["linear"])
    return index


def prior_hashes():
    return {str(f.relative_to(ref.ROOT)):ref.sign(f) for f in
            (ARCHIVE/"verified.json",ARCHIVE/"evaluation.json",ARCHIVE/"validation_per_seed.csv",
             CALIBRATION/"evaluation.json",SCHEDULE/"verified.json")}


def plan():
    return dict(study=STUDY,tasks=TASKS,seeds=SEEDS,settings=vars(DEFAULTS),folds=ref.FOLDS,
                split=[2100,300,600],conditions=ref.CONDITIONS,sources=sources(),inputs=prior_hashes(),
                candidates=CANDIDATES,old=OLD,new=MODELS,archive_keys=ARCHIVE_KEYS,
                ablations={k:ablations(k) for k in SHAPES},
                functions={str(h):{k:v.tolist() for k,v in bases(h).items()} for h in HORIZONS},
                interpretation="Two coefficient functions a + b*f. Each f has the 1/h mean and "
                "population standard deviation for its full horizon. Same dynamic DCT in every model.",
                selection="Before testing, maximize the worst of four equal-network validation gains "
                "relative to the stronger baseline separately per horizon and metric. Then mean gain, then name. "
                "One function across all networks, horizons and seeds. Also show all candidates.",
                primary="Both aggregate clean metrics strictly lower than both controls at H=5 and H=20. "
                "No test-time mixing across metrics, horizons, seeds or datasets.",
                uncertainty="3000 paired circular moving-block draws, 96 and 48. Align both H by target. "
                "Pointwise percentile intervals and simultaneous max absolute deviation bands across "
                "9 candidates x 2 controls x 2 H x 2 metrics. Also check individual networks, per-lead, "
                "nonaggregated windows and block-missing histories.")


def fit_readouts(z,y,t,valid,h):
    bank = bases(h)
    estimates = {}
    for name,(b,l,cols) in MODELS.items():
        matrix = np.stack((z[:,:,0],z[:,:,1],z[:,:,0]*bank[b],z[:,:,1]*bank[l]),axis=-1)
        fitted, = ref.six.fit_readouts(matrix[:,:,list(cols)],y,t,valid,True,(DEFAULTS.ridge,))
        coeff = np.zeros(4)
        coeff[list(cols)] = fitted
        estimates[name] = coeff.tolist()
    return estimates


def fit_task(ds,h,prior):
    folds = {s:[] for s in SEEDS}
    q = torch.arange(1,h+1).float()
    layer = ref.LeadSpecCalibration()
    for i,(start,end) in enumerate(ref.FOLDS):
        x,s,y,valid,idx,_,scale,checkpoints = ref.get_block(ds,h,i)
        if int(idx[0])!=start or int(idx[-1])+h!=end or end>2100:
            raise ValueError("Invalid rolling training interval")
        background = layer.smooth(x,q)
        for seed,ck in zip(SEEDS,checkpoints):
            tag = ref.code(ds,h,seed)
            old = prior[tag]["folds"][i]
            check_hash(fold_path((ds,h,seed),start),old["source_sha256"])
            if ck["scale"]!=scale:
                raise ValueError("Inconsistent normalization")
            t = ck["pred"].double()
            z = layer.features(x,s,t,background).numpy()
            w = fit_readouts(z,y,t.numpy(),valid,h)
            folds[seed].append(dict(source=old["source_sha256"],weights=w))
    return {ref.code(ds,h,s):dict(horizon=h,folds=r,weights=average(r,"weights"))
            for s,r in folds.items()}


def numpy_predict(t,z,bank,pair,coef):
    a,b,c,d = coef
    b1,b2 = pair
    return np.maximum(t+z[:,:,0]*(a+c*bank[b1])+z[:,:,1]*(b+d*bank[b2]),0.)


def validation(out,jobs):
    # The original inverse validation is available. The previous linear study saved test only.
    inv = read(ARCHIVE,"validation_per_seed")
    inv = inv[inv.variant=="LeadSpec"].copy()
    if len(inv)!=ref.JOBS or inv.duplicated(KEY).any():
        raise ValueError("Incomplete original validation")
    inv["variant"] = "inverse"
    inv["source"] = "archived"
    linear = load(SCHEDULE,"fit")
    points = []
    for ds,h in TASKS:
        data = ref.backbone.dataset(ds,h)
        x,s,y,mask = ref.block(data,2100,2400,data.factor)
        *_,agg = ref.six.alignment(mask,h,h)
        actual = agg((y*data.factor).astype("f")).astype("f")
        q = torch.arange(1,h+1).float()
        layer = ref.LeadSpecCalibration()
        end = layer.smooth(x,q)
        bank = bases(h)
        for seed in SEEDS:
            tag = ref.code(ds,h,seed)
            net = ref.backbone.newnet("TQD").eval().requires_grad_(False)
            net.load_state_dict(ref.backbone.load((ds,h,seed))["tqd"])
            t = net(x,s,q)[0].double()
            z = layer.features(x,s,t,end).numpy()
            for name in ("linear",*CANDIDATES):
                coef = (linear[tag]["weights"][ARCHIVE_KEYS[name]] if name=="linear"
                        else jobs[tag]["weights"][name])
                pred = numpy_predict(t.numpy(),z,bank,SHAPES[name],coef)
                p = agg((pred*data.factor).astype("f")).astype("f")
                points.append(dict(dataset=ds,horizon=h,seed=seed,variant=name,targets=len(actual),
                                   source="archived_coefficients" if name=="linear" else "new",
                                   **ref.prior.vals(ref.prior.metrics(actual,p))))
    frame = pd.concat([inv,pd.DataFrame(points)],ignore_index=True)
    save(out,"validation",frame)
    record = select(frame)
    ref.write_json(out/"selection.json",record)
    print("validation choice",record["selected"],"worst gain",record["worst_pct"],flush=True)


def select(frame):
    if len(frame)!=len(SHAPES)*ref.JOBS or frame.duplicated(KEY+["variant"]).any():
        raise ValueError("Incomplete validation grid")
    if frame.groupby(KEY).targets.nunique().max()!=1 or not np.isfinite(frame[ERR]).all().all():
        raise ValueError("Mismatched validation targets or invalid values")
    means = frame.groupby(["horizon","variant"])[ERR].mean()
    ranking = []
    for m in CANDIDATES:
        scores = {}
        for h in HORIZONS:
            baseline = means.loc[h].loc[list(PRIMARY)].min()
            gains = 100*(1-means.loc[h,m]/baseline)
            for metric in ERR:
                scores[str(h)+"_"+metric] = float(gains[metric])
        ranking.append(dict(name=m,gains=scores,worst_pct=min(scores.values()),
                            mean_pct=float(np.mean(list(scores.values())))))
    ranking.sort(key=lambda x:(-x["worst_pct"],-x["mean_pct"],x["name"]))
    return dict(selected=ranking[0]["name"],worst_pct=ranking[0]["worst_pct"],ranking=ranking)


def evaluate(out,index,jobs):
    folder = out/"windows"
    folder.mkdir()
    previous = read(CALIBRATION,"manifest").set_index(KEY)
    rows,manifest = [],[]
    # Fit and selection have both been committed before entry here.
    inputs = {k:ref.sign(out/k) for k in ("plan.json","fit.json","validation.csv","selection.json")}
    for ds,h in TASKS:
        bank = bases(h)
        q = torch.arange(1,h+1).float()
        x,s,y,mask,idx,nets,scale,_ = ref.get_block(ds,h,DEFAULTS.folds)
        truth = (y*scale).astype("f")
        if not mask.all() or int(idx[0])!=2400 or int(idx[-1])+h!=3000:
            raise ValueError("Unexpected test window grid")
        layer = ref.LeadSpecCalibration()
        clean_end = layer.smooth(x,q)
        for seed,net in zip(SEEDS,nets):
            tag = ref.code(ds,h,seed)
            job = jobs[tag]
            info = dict(dataset=ds,horizon=h,seed=seed)
            row = previous.loc[(ds,h,seed)]
            check_hash(ref.backbone.path_for((ds,h,seed)),row.tqd_sha256)
            check_hash(index[tag],row.archive_sha256)
            models = {m:LeadWeight.from_job(job,m,tqd=net) for m in CANDIDATES}
            keep = {"truth":truth,"indices":idx.numpy()}
            with np.load(index[tag],allow_pickle=False) as old:
                np.testing.assert_array_equal(idx.numpy(),old["indices"])
                np.testing.assert_array_equal(truth,old["truth"])
                for cond in ref.CONDITIONS:
                    prefix = "" if cond=="clean" else "block_"
                    xx,ss = (x,s) if not prefix else ref.six.missing(x,s,idx,cond,seed)
                    # Only the original shared backbone is evaluated for full-precision inputs.
                    t = net(xx,ss,q)[0].double()
                    np.testing.assert_array_equal(old[prefix+"TQD"],(t.numpy()*scale).astype("f"))
                    end = clean_end if not prefix else layer.smooth(xx,q)
                    z = layer.features(xx,ss,t,end).numpy()
                    for name in NEW:
                        pred = numpy_predict(t.numpy(),z,bank,MODELS[name][:2],job["weights"][name])
                        if name in models:
                            actual = models[name].calibration(xx,ss,t,q).numpy()
                            np.testing.assert_allclose(pred,actual,rtol=1.e-10,atol=1.e-11)
                            pred = actual
                        p = (pred*scale).astype("f")
                        if np.min(p)<0 or not np.isfinite(p).all():
                            raise ValueError("Invalid readout "+name)
                        keep[prefix+name] = p
                        rows.append(dict(**info,variant=name,condition=cond,windows=len(p),
                                         targets=600,source="new",**ref.prior.vals(ref.prior.score(ds,truth,p))))
            dest = folder/(tag+".npz")
            np.savez_compressed(dest,**keep)
            manifest.append(dict(**info,file=dest.name,sha256=ref.sign(dest),tqd=row.tqd_sha256,
                                 inverse=row.archive_sha256,linear=ref.sign(SCHEDULE/"windows"/dest.name)))
        print("evaluated",ds,h,len(SEEDS),"paired seeds",flush=True)
    save(out,"manifest",pd.DataFrame(manifest))
    save(out,"new_scores",pd.DataFrame(rows))
    all_scores = combine_scores(out)
    save(out,"per_seed",all_scores)
    for name in ("manifest.csv","new_scores.csv","per_seed.csv"):
        inputs[name] = ref.sign(out/name)
    ref.write_json(out/"evaluation.json",inputs)


def combine_scores(out):
    pieces = [read(out,"new_scores")]
    for path,keys in ((ARCHIVE,[k for k in OLD if k not in ("linear","reverse")]),(SCHEDULE,["linear","reverse"])):
        lookup = {ARCHIVE_KEYS[k]:k for k in keys}
        df = read(path,"per_seed")
        df = df[df.variant.isin(lookup)].copy()
        df["variant"] = df.variant.map(lookup)
        df["source"] = "schedule_archive" if path==SCHEDULE else "LeadSpec_archive"
        df["windows"],df["targets"] = 601-df.horizon,600
        pieces.append(df)
    scores = pd.concat(pieces,ignore_index=True)
    if (len(scores)!=ref.JOBS*len(ALL)*2 or scores.duplicated(KEY+["variant","condition"]).any() or
            set(scores.variant)!=set(ALL) or not np.isfinite(scores[METRICS]).all().all()):
        raise ValueError("Unpaired test results")
    return scores


def verify(out):
    index = archives()
    spec = load(out,"plan")
    recorded = spec["sources"].copy()
    current = sources()
    # The first run completed evaluation before the report entry point was connected.
    # Its archived runner must match the plan and all pre-verification code exactly.
    snapshot = out/"runner_at_fit.py.txt"
    if snapshot.exists():
        key = "exp/exp_lead_weight.py"
        check_hash(snapshot,recorded.pop(key))
        current.pop(key)
        recipe = lambda p: p.read_bytes().split(b"def verify(out):", 1)[0]
        if recipe(snapshot)!=recipe(Path(__file__)):
            raise ValueError("The fit or evaluation recipe changed")
    if spec["study"]!=STUDY or recorded!=current or spec["inputs"]!=prior_hashes():
        raise ValueError("Run inputs changed")
    for f,d in load(out,"evaluation").items():
        check_hash(out/f,d)
    if load(out,"selection")!=select(read(out,"validation")):
        raise ValueError("Validation selection differs")
    manifest = read(out,"manifest").set_index(KEY)
    jobs = load(out,"fit")["jobs"]
    if set(jobs)!=set(index) or not manifest.index.is_unique or len(manifest)!=len(jobs):
        raise ValueError("Incomplete jobs")
    scores = read(out,"per_seed")
    pd.testing.assert_frame_equal(scores,combine_scores(out),check_exact=True)
    table = scores.set_index(KEY+["condition","variant"])[METRICS].sort_index()
    error = 0.
    for (ds,h,seed),m in manifest.iterrows():
        tag = ref.code(ds,h,seed)
        job = jobs[tag]
        check_hash(out/"windows"/m.file,m.sha256)
        check_hash(index[tag],m.inverse)
        check_hash(SCHEDULE/"windows"/m.file,m.linear)
        check_hash(ref.backbone.path_for((ds,h,seed)),m.tqd)
        if len(job["folds"])!=3 or average(job["folds"],"weights")!=job["weights"]:
            raise ValueError("Invalid fold averages")
        for (cut,_),fold in zip(ref.FOLDS,job["folds"]):
            check_hash(fold_path((ds,h,seed),cut),fold["source"])
        for name,(_,_,cols) in MODELS.items():
            w = np.asarray(job["weights"][name])
            if not np.isfinite(w).all() or w.shape!=(4,) or np.any(np.delete(w,cols)!=0):
                raise ValueError("Invalid ablation weights")
        with np.load(out/"windows"/m.file) as a,np.load(index[tag]) as b,np.load(SCHEDULE/"windows"/m.file) as c:
            np.testing.assert_array_equal(a["truth"],b["truth"])
            np.testing.assert_array_equal(a["indices"],b["indices"])
            truth = _aggregate(b["truth"])
            for cond in ref.CONDITIONS:
                prefix = "" if cond=="clean" else "block_"
                expected = table.loc[(ds,h,seed,cond)].loc[list(ALL)].to_numpy(float)
                values = []
                for name in ALL:
                    src = a if name in NEW else c if name in ("linear","reverse") else b
                    p = src[prefix+ARCHIVE_KEYS.get(name,name)]
                    if p.shape!=(601-h,h) or not np.isfinite(p).all() or p.min()<0:
                        raise ValueError("Invalid windows")
                    values.append(_metrics(truth,_aggregate(p)))
                np.testing.assert_allclose(values,expected,atol=1.e-11,rtol=1.e-10)
                error = max(error,float(np.max(abs(np.asarray(values)-expected))))
    check = dict(status="pass",jobs=len(jobs),training_folds=3*len(jobs),
                 max_metric_difference=error,new_scores=len(NEW)*2*len(jobs),archive_scores=len(OLD)*2*len(jobs),
                 evaluation=ref.sign(out/"evaluation.json"))
    if (out/"verified.json").exists() and load(out,"verified")!=check:
        raise ValueError("Verification changed")
    ref.write_json(out/"verified.json",check)
    print("checked",check,flush=True)


@torch.no_grad()
def run(config):
    torch.set_num_threads(1)
    stage,out = config.study_stage,Path(config.output_dir)
    if stage=="plan":
        print(json.dumps(plan(),indent=2))
        return
    if stage=="full":
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Choose an empty destination. Historical studies are read-only.")
        index = archives()
        out.mkdir(exist_ok=True,parents=True)
        ref.write_json(out/"plan.json",plan())
        prior = load(CALIBRATION,"fit")["jobs"]
        jobs = {}
        for ds,h in TASKS:
            jobs.update(fit_task(ds,h,prior))
            print("fit",ds,h,len(SEEDS),"seeds",flush=True)
        if set(jobs)!=set(index):
            raise ValueError("Missing fitted calibration")
        ref.write_json(out/"fit.json",dict(jobs=jobs))
        jobs = load(out,"fit")["jobs"]
        validation(out,jobs)
        evaluate(out,index,jobs)
    verify(out)
    if stage!="verify":
        from exp.exp_lead_weight_report import report
        report(out)
