"""Validate completeness before reducing paired full-census scores."""
import json
from collections import defaultdict

import numpy as np
from exp.exp_full_single import files
from exp.exp_lasc_full import OUT, save_csv
from exp.exp_lasc_leads import signature
from exp.exp_lasc_supplement import ROOT, SEEDS, H
from exp import exp_lasc_single_gate as single
from exp.exp_lasc_gate import rows as read_csv

NAMES = ("base", "fusion", "initial", "single_gate")
METRICS = ("NMAE", "NRMSE", "COS", "aggregate_NMAE", "aggregate_NRMSE", "aggregate_COS",
           "last_NMAE", "last_NRMSE")
RANGES = {"all":H, "previous":(5, 20), **{str(h):(h,) for h in H}}


def load_cases(jobs):
    raw, audit, lead, validation = [], [], [], []
    stamp = single.stamp()
    obs = set()
    for task, cohort in jobs:
        src, gate_path, case = files(task, cohort)
        obj = json.loads(case.read_text(encoding="utf8"))
        assert obj["source"] == stamp and tuple(obj["task"]) == task and task not in obs
        assert obj["cohort"] == cohort
        obs.add(task)
        assert signature(src) == obj["tqd"] and signature(gate_path) == obj["gate_sha"]
        assert signature(case.with_suffix(".npz")) == obj["predictions_sha"]
        assert obj["gate_epoch"] == min(obj["trace"], key=lambda v:v[-1])[0]
        meta = dict(ds=task[0], col=task[1], seed=task[-1], cohort=cohort)
        assert len(obj["scores"]) == len(H)*len(NAMES)
        assert {(r["h"],r["model"]) for r in obj["scores"]} == {(h,m) for h in H for m in NAMES}
        assert {r["lead"] for r in obj["by_lead"]} == set(range(1,21))
        for row in obj["scores"]:
            assert np.isfinite([row[m] for m in METRICS]).all() and row["cells"] > 0
            raw.append(dict(**meta, **row))
        lead.extend(dict(**meta, **r) for r in obj["by_lead"])
        for ep, e, r, score in obj["trace"]:
            validation.append(dict(**meta, epoch=ep, NMAE=e, NRMSE=r, objective=score,
                                   selected=int(ep == obj["gate_epoch"])))
        audit.append(dict(**meta, tqd_path=src.relative_to(ROOT).as_posix(), backend=obj["backend"],
                          tqd_sha256=obj["tqd"], tqd_best=obj["tqd_epoch"], trained_epochs=obj["epochs"],
                          gate_path=gate_path.relative_to(ROOT).as_posix(), gate_sha256=obj["gate_sha"],
                          gate_best=obj["gate_epoch"], w_T=obj["projection"][0], w_F=obj["projection"][1],
                          phase=json.dumps(obj["phase"]), predictions_sha256=obj["predictions_sha"]))
    return raw, audit, lead, validation


def bootstrap(keys):
    """Resample paths within each network, keeping every paired seed and lead together."""
    rng = np.random.default_rng(2026)
    ids = np.asarray([k[0] for k in keys])
    counts = np.zeros((10000, len(keys)), dtype=np.int16)
    for ds in np.unique(ids):
        idx = np.flatnonzero(ids == ds)
        for start in range(0, 10000, 500):
            sample = rng.choice(idx, size=(500,len(idx)), replace=True)
            np.add.at(counts[start:start+500], (np.arange(500)[:,None], sample), 1)
    assert (counts.sum(1) == len(keys)).all()
    return counts.astype(float)/len(keys)


def collect(raw):
    groups = defaultdict(list)
    for row in raw:
        groups[(row["ds"],row["col"],row["cohort"])].append(row)
    keys = sorted(groups)
    cube = np.full((len(keys),len(SEEDS),len(H),len(NAMES),len(METRICS)),np.nan)
    for p,k in enumerate(keys):
        assert len(groups[k]) == len(SEEDS)*len(H)*len(NAMES)
        for r in groups[k]:
            cube[p, SEEDS.index(r["seed"]), H.index(r["h"]), NAMES.index(r["model"])] = [r[m] for m in METRICS]
    assert np.isfinite(cube).all()
    return keys, cube


def lookup(keys, cube, low):
    ds = np.array([k[0] for k in keys])
    cohort = np.array([k[2] for k in keys])
    sets = dict(all=np.ones(len(keys),bool), abilene=ds=="abilene", geant=ds=="geant")
    if not low:
        sets.update(matched40=cohort=="matched40", outside40=cohort!="matched40",
                    remaining=cohort=="remaining", main2=cohort=="main2")
    summary, paired, seeds, paths = [], [], [], []
    for group, mask in sets.items():
        ids = np.flatnonzero(mask)
        weights = bootstrap([keys[k] for k in ids]) if group != "main2" else None
        region = cube[mask]
        for label, hs in RANGES.items():
            subset = region[:,:,[H.index(h) for h in hs]]
            matrix = subset.mean(axis=(1,2))
            means = matrix.mean(0)
            meta = dict(group=group, horizons=label, paths=len(ids), cases=len(ids)*len(SEEDS)*len(hs))
            for i,name in enumerate(NAMES):
                g = 100*(1-means[i,:2]/means[0,:2])
                summary.append(dict(**meta, model=name, **dict(zip(METRICS,means[i])),
                                    NMAE_gain_pct=g[0], NRMSE_gain_pct=g[1]))
                if group == "all":
                    for k,seed in enumerate(SEEDS):
                        value = subset[:,k,:,i,:2].mean((0,1))
                        seeds.append(dict(horizons=label, seed=seed, model=name, NMAE=value[0],NRMSE=value[1]))
                if name == "single_gate":
                    continue
                diff = matrix[:,i,:2]-matrix[:,-1,:2]
                both = int((diff>0).all(1).sum())
                if weights is not None:
                    ci = np.quantile(weights @ diff,[.025,.975],axis=0)
                for j,m in enumerate(METRICS[:2]):
                    paired.append(dict(**meta, reference=name, candidate="single_gate", metric=m,
                                       gain=diff[:,j].mean(), relative_pct=100*diff[:,j].mean()/means[i,j],
                                       ci_low=ci[0,j] if weights is not None else "",
                                       ci_high=ci[1,j] if weights is not None else "",
                                       wins=int((diff[:,j]>0).sum()), both_better=both))
            if group == "all":
                for row,key in zip(matrix,keys):
                    gain = 100*(1-row[-1,:2]/row[0,:2])
                    paths.append(dict(ds=key[0],col=key[1],cohort=key[2],horizons=label,
                                      T_NMAE=row[0,0],T_NRMSE=row[0,1],NMAE=row[-1,0],NRMSE=row[-1,1],
                                      NMAE_gain_pct=gain[0],NRMSE_gain_pct=gain[1]))
            if label == "all":
                print(group,len(ids),"base",means[0,:2],"single",means[-1,:2],
                      "gain %",np.round(100*(1-means[-1,:2]/means[0,:2]),4),flush=True)
    return summary,paired,seeds,paths


def report(jobs, prefix):
    raw,audit,leads,validation = load_cases(jobs)
    keys,cube = collect(raw)
    summary,paired,seeds,paths = lookup(keys,cube,bool(prefix))
    if not prefix:
        previous = [r for r in summary if r["group"] == "matched40" and r["horizons"] == "previous"]
        ref = {r["model"]:[float(r[k]) for k in METRICS[:2]] for r in read_csv(single.OUT/"summary.csv")
               if r["cohort"] == r["ds"] == r["h"] == "all"}
        for r in previous:
            np.testing.assert_allclose([r[k] for k in METRICS[:2]],ref[r["model"]],rtol=0.,atol=1.e-10)
    by_lead = []
    for ds in ("all","abilene","geant"):
        for h in range(1,21):
            sub = [r for r in leads if ds in ("all",r["ds"]) and r["lead"]==h]
            means = np.mean([[r[k] for k in ("gate","T_NMAE","T_NRMSE","NMAE","NRMSE")] for r in sub],0)
            by_lead.append(dict(ds=ds, lead=h, gate=means[0], T_NMAE=means[1], T_NRMSE=means[2],
                                NMAE=means[3], NRMSE=means[4]))
    for name, values in (("scores",raw), ("manifest",audit), ("validation",validation),
                         ("by_lead",by_lead), ("summary",summary), ("paired",paired),
                         ("per_seed",seeds), ("per_path",paths)):
        save_csv(prefix+name, values)
    print("Verified",len(keys),"paths",len(audit),"path/seed pairs",len(raw),"score rows")
