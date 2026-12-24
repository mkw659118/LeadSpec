"""Audits, paired comparisons and time-dependent uncertainty for the calibration study."""
from itertools import product

import numpy as np
import pandas as pd

from exp.exp_calibration_study import (
    ARCHIVE, CORE, MAIN, NEW, OLD, SEEDS, TASKS, SRC, average, fold_path, load,
    ref, reference_index)
from exp.exp_sasc_report import KEY, METRICS, _aggregate, _metrics, _summaries, read, save

ERR = METRICS[:2]
GRID = [(ds, h, s) for (ds, h), s in product(TASKS, SEEDS)]
ALL = (*OLD, *NEW)


def check_hash(path, digest):
    if ref.sign(path) != digest:
        raise ValueError("Changed input or artifact: "+str(path))


def verify(out):
    index = reference_index()
    plan, fit = load(out, "plan"), load(out, "fit")
    if tuple(plan["new"]) != NEW or tuple(plan["reused"]) != OLD or set(fit["jobs"]) != set(index):
        raise ValueError("Unexpected calibration grid")
    for k in SRC:
        check_hash(ref.ROOT/k, plan["sources"][k])
    check_hash(ARCHIVE/"fit.json", fit["archive_fit"])
    check_hash(out/"plan.json", fit["plan"])
    for k, digest in load(out, "evaluation").items():
        check_hash(out/k, digest)
    scores = read(out,"per_seed_new").set_index(KEY+["condition","variant"]).sort_index()
    manifest = read(out,"manifest").set_index(KEY).sort_index()
    if (not manifest.index.is_unique or set(manifest.index) != set(GRID) or
            not scores.index.is_unique or len(scores) != len(GRID)*len(NEW)*len(ref.CONDITIONS)):
        raise ValueError("Incomplete or duplicated records")
    delta, projection = 0., 0.
    for ds,h,s in GRID:
        tag = ref.code(ds,h,s)
        job = fit["jobs"][tag]
        m = manifest.loc[ds,h,s]
        check_hash(ref.backbone.path_for((ds,h,s)), m.tqd_sha256)
        check_hash(index[tag], m.archive_sha256)
        if len(job["folds"]) != len(ref.FOLDS):
            raise ValueError("Expected every training fold")
        for (start, _), f in zip(ref.FOLDS, job["folds"]):
            check_hash(fold_path((ds,h,s), start), f["source_sha256"])
            projection = max(projection, f["projection_max_error"])
        for k in ("weights", "rho"):
            if average(job["folds"], k) != job[k]:
                raise ValueError("Invalid averaging rule")
        path = out/"windows"/m.file
        check_hash(path, m.sha256)
        with np.load(path, allow_pickle=False) as data, np.load(index[tag], allow_pickle=False) as old:
            np.testing.assert_array_equal(data["indices"], np.arange(2400,3001-h))
            np.testing.assert_array_equal(data["indices"], old["indices"])
            np.testing.assert_array_equal(data["truth"], old["truth"])
            truth = _aggregate(data["truth"])
            for condition, variant in product(ref.CONDITIONS, NEW):
                a = data[("" if condition=="clean" else "block_")+variant]
                if a.shape != (601-h,h) or not np.isfinite(a).all() or a.min()<0:
                    raise ValueError("Invalid saved predictions")
                score = _metrics(truth, _aggregate(a))
                saved = scores.loc[(ds,h,s,condition,variant), METRICS].to_numpy(float)
                delta = max(delta, float(abs(score-saved).max()))
                np.testing.assert_allclose(score,saved,rtol=1.e-10,atol=1.e-11)
    record = dict(status="pass", jobs=len(GRID), training_folds=len(GRID)*len(ref.FOLDS),
                  scores=len(scores), archive_scores_sha256=ref.sign(ARCHIVE/"per_seed.csv"),
                  max_score_delta=delta, max_projection_identity_error=projection,
                  evaluation_sha256=ref.sign(out/"evaluation.json"))
    if (out/"verified.json").exists() and load(out,"verified") != record:
        raise ValueError("A previous audit differs")
    ref.write_json(out/"verified.json", record)
    print("verified", record, flush=True)


def comparisons(data):
    for (h,condition),group in data.groupby(["horizon","condition"]):
        for ds,part in [*group.groupby("dataset"),("mean",group)]:
            by = {k: rows.set_index(KEY).sort_index()[ERR] for k,rows in part.groupby("variant")}
            for m in MAIN:
                current = by[m]
                for name,other in by.items():
                    if m == name:
                        continue
                    wins = current < other
                    drop = 100*(1-current.mean()/other.mean())
                    yield dict(dataset=ds,horizon=h,condition=condition,model=m,control=name,
                               core=name in CORE[m],pairs=len(current),
                               NMAE_pct=drop.NMAE,NRMSE_pct=drop.NRMSE,
                               NMAE_wins=int(wins.NMAE.sum()),NRMSE_wins=int(wins.NRMSE.sum()),
                               both=int(wins.all(axis=1).sum()))


def report(out):
    prev = read(ARCHIVE, "per_seed")
    prev = prev[prev.variant.isin(OLD)].copy()
    prev["source"] = "archive"
    new = read(out, "per_seed_new")
    new["source"] = "new"
    all_scores = pd.concat([prev,new],ignore_index=True)
    expected = len(GRID)*len(ref.CONDITIONS)*len(ALL)
    if len(all_scores) != expected or all_scores.duplicated(KEY+["condition","variant"]).any():
        raise ValueError("Bad comparison grid")
    save(out, "per_seed", all_scores)
    save(out, "summary", pd.DataFrame(_summaries(all_scores)))
    save(out, "comparison", pd.DataFrame(comparisons(all_scores)))
    print("paired summary",len(prev),"reused,",len(new),"new scores",flush=True)
    from exp.exp_calibration_analysis import analyze
    analyze(out)
