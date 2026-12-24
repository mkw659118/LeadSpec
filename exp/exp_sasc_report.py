"""Independent window scorer and paired tables for SASC."""
import json
from itertools import product

import numpy as np
import pandas as pd

from configs.SASCConfig import ARCHIVE, NAME
from exp.exp_leadspec_collect import read, save
from exp.exp_leadspec import code, sign, write_json

KEY = ["dataset", "horizon", "seed"]
METRICS = ["NMAE", "NRMSE", "COS"]
BASELINES = ["TQD", "fixed_band", "LeadSpec"]


def _load(out, name):
    return json.loads((out / (name+".json")).read_text(encoding="utf8"))


def _aggregate(a):
    n, h = a.shape
    total = np.zeros(n + h - 1)
    count = np.zeros_like(total)
    for j in range(h):
        total[j:j+n] += a[:, j]
        count[j:j+n] += 1
    return (total/count).astype("f")


def _metrics(y, p):
    y, p = y.astype(float).ravel(), p.astype(float).ravel()
    z, w = y-y.mean(), p-p.mean()
    norm = lambda a: np.sqrt(np.sum(a*a))
    return np.array([np.abs(y-p).sum() / (np.abs(y).sum()+1e-8),
                     norm(y-p) / (norm(y)+1e-8),
                     (z*w).sum() / (norm(z)*norm(w)+1e-8)])


def verify(out):
    from exp.exp_sasc import reference_index, select_c
    plan, fit = _load(out, "plan"), _load(out, "fit")
    if plan["model"] != NAME or plan["config"] != fit["config"]:
        raise ValueError("Expected an SASC result directory")
    index = reference_index()
    keys = [(ds, h, seed) for (ds,h), seed in product(plan["tasks"], plan["seeds"])]
    variants = plan["variants"]
    full = len(variants) > 1
    tags = {code(*k) for k in keys}
    if set(fit["jobs"]) != tags or len(keys) != plan["jobs"]:
        raise ValueError("Incomplete calibration")
    from configs.SASCConfig import PROJECT_ROOT
    if any(sign(PROJECT_ROOT / f) != sig for f, sig in fit["sources"].items()):
        raise ValueError("SASC source changed since the study")
    scores = read(out, "per_seed").set_index(KEY + ["condition", "variant"])[METRICS]
    if not scores.index.is_unique or len(scores) != len(keys)*(len(variants)+int(full)):
        raise ValueError("Unpaired or missing test metrics")
    if full:
        validation = read(out, "validation_per_seed")
        val_keys = set(validation[KEY+["variant"]].itertuples(index=False, name=None))
        if val_keys != {(*key, k) for key in keys for k in variants} or len(val_keys)!=len(validation):
            raise ValueError("Incomplete validation")
        choices = select_c(validation.to_dict("records"))
        if json.loads(json.dumps(choices)) != _load(out, "selection"):
            raise ValueError("Selection mismatch")
    errs, hashes = [], {}
    for ds,h,seed in keys:
        tag = code(ds,h,seed)
        file = out / "windows" / (tag+".npz")
        hashes[tag] = sign(file)
        with np.load(file, allow_pickle=False) as z, np.load(index[tag], allow_pickle=False) as old:
            for key in ("truth", "indices"):
                np.testing.assert_array_equal(z[key], old[key])
            np.testing.assert_array_equal(z["indices"], np.arange(2400, 3001-h))
            truth = _aggregate(z["truth"])
            for label in [*variants, *(["block_SASC"] if full else [])]:
                is_block = label == "block_SASC"
                v = NAME if is_block else label
                pred = z[label]
                if pred.shape != (601-h,h) or not np.isfinite(pred).all() or pred.min()<0:
                    raise ValueError("Invalid predictions: " + tag + " / " + label)
                expected = scores.loc[(ds,h,seed,"block" if is_block else "clean",v)].values
                errs.extend(np.abs(_metrics(truth, _aggregate(pred))-expected))
    if not np.isfinite(errs).all() or max(errs)>1e-11:
        raise ValueError("Independent rescoring failed")
    status = dict(status="pass", jobs=len(keys), predictions=len(scores), metric_checks=len(errs),
                  max_error=float(max(errs)), archived_scores=sign(ARCHIVE/"per_seed.csv"),
                  new_scores=sign(out/"per_seed.csv"), fit=sign(out/"fit.json"), windows=hashes)
    prior = out / "verified.json"
    if prior.exists() and _load(out,"verified") != status:
        raise ValueError("Evidence changed since verification")
    write_json(prior, status)
    print("verification", len(keys), "jobs", len(errs), "scores, max difference", max(errs))
    return status


def _summaries(data):
    for (h, condition), df in data.groupby(["horizon", "condition"]):
        groups = list(df.groupby("dataset"))
        if len(groups)>1:
            groups.append(("mean", df))
        for ds, subset in groups:
            # Equal seed counts per network. Standard deviation is within-network
            # or across equal-weight, seed-matched network means.
            for label, rows in subset.groupby("variant", sort=False):
                m = rows.groupby("seed")[METRICS].mean()
                yield dict(dataset=ds, horizon=h, condition=condition, variant=label,
                           **m.mean().to_dict(), **m.std().add_suffix("_std").to_dict())


def _paired(data):
    for (h, condition), group in data.groupby(["horizon","condition"]):
        groups = list(group.groupby("dataset"))
        if len(groups)>1:
            groups.append(("mean",group))
        for ds, subset in groups:
            by_name = {label:f.set_index(KEY).sort_index()[METRICS]
                       for label,f in subset.groupby("variant")}
            current = by_name[NAME]
            joint = np.ones(len(current), dtype=bool)
            for label in BASELINES:
                base = by_name[label]
                if not current.index.equals(base.index) or not base.index.is_unique:
                    raise ValueError("Unpaired " + str((h,ds,label)))
                better = ((base-current)*[1,1,-1]).values>0
                both = better[:,:2].all(1)
                joint &= both
                drop = 100*(1-current.mean()/base.mean())
                yield dict(dataset=ds, horizon=h, condition=condition, reference=label,
                           NMAE_drop_pct=drop.NMAE, NRMSE_drop_pct=drop.NRMSE,
                           COS_gain=current.COS.mean()-base.COS.mean(), pairs=len(current),
                           NMAE_wins=better[:,0].sum(), NRMSE_wins=better[:,1].sum(),
                           both_wins=both.sum(), all_ref_wins=np.nan)
            yield dict(dataset=ds,horizon=h,condition=condition,reference="all_three",
                       pairs=len(current),all_ref_wins=int(joint.sum()))


def _selected(out, tab):
    """Compare validation-selected SASC to archived defaults. Match c in a separate table."""
    from exp.exp_sasc import C_NAMES
    chosen = _load(out, "selection")
    clean = tab[tab.condition == "clean"]
    old = read(ARCHIVE, "per_seed")
    old = old[old.condition == "clean"]
    selected, comparisons = [], []
    for h0, spec in chosen.items():
        h = int(h0)
        label = C_NAMES[spec["c"]]
        part = clean[(clean.horizon == h) & clean.variant.isin([*BASELINES, label])].copy()
        part.loc[part.variant == label, "variant"] = NAME
        selected.append(part)
        for c, name in C_NAMES.items():
            reference = "LeadSpec" if name == NAME else name
            a = clean[(clean.horizon == h) & (clean.variant == name)].set_index(KEY).sort_index()[METRICS]
            b = old[(old.horizon == h) & (old.variant == reference)].set_index(KEY).sort_index()[METRICS]
            if not a.index.equals(b.index) or not a.index.is_unique:
                raise ValueError("Inconsistent matched-c grid")
            diff = 100*(1-a.mean()/b.mean())
            wins = (a.iloc[:,:2]<b.iloc[:,:2]).all(axis=1)
            comparisons.append(dict(horizon=h, c=c, SASC_selected=(name==label), pairs=len(a),
                                    both_wins=int(wins.sum()), NMAE_drop_pct=diff.NMAE,
                                    NRMSE_drop_pct=diff.NRMSE, **a.mean().add_prefix("SASC_").to_dict(),
                                    **b.mean().add_prefix("LeadSpec_").to_dict()))
    rows = pd.concat(selected, ignore_index=True)
    main = pd.DataFrame(_summaries(rows))
    paired = pd.DataFrame(_paired(rows))
    for df in (main, paired):
        df["SASC_c"] = df.horizon.map({int(k):d["c"] for k,d in chosen.items()})
    save(out, "selected_main", main)
    save(out, "selected_paired", paired)
    save(out, "matched_c", pd.DataFrame(comparisons))


def report(out):
    plan = _load(out,"plan")
    fresh = read(out,"per_seed")
    refs = read(ARCHIVE,"per_seed")
    refs = refs[refs.variant.isin(BASELINES)].merge(
        fresh[KEY+["condition"]].drop_duplicates(), on=KEY+["condition"], validate="many_to_one")
    tab = pd.concat([refs,fresh],ignore_index=True)
    summary = pd.DataFrame(_summaries(tab))
    paired = pd.DataFrame(_paired(tab))
    main = summary[(summary.condition=="clean") & summary.variant.isin(BASELINES+[NAME])]
    save(out,"summary",summary)
    save(out,"main",main)
    save(out,"paired",paired)

    # Additional non-aggregated scores use stored predictions only.
    raw = []
    for (ds,h),sd in product(plan["tasks"],plan["seeds"]):
        path = "windows/"+code(ds,h,sd)+".npz"
        with np.load(out/path) as new, np.load(ARCHIVE/path) as old:
            for key in BASELINES+[NAME]:
                arr = new[key] if key==NAME else old[key]
                raw.append(dict(dataset=ds,horizon=h,seed=sd,condition="direct",variant=key,
                                **dict(zip(METRICS,_metrics(new["truth"],arr)))))
    save(out,"direct",pd.DataFrame(raw))
    save(out,"direct_summary",pd.DataFrame(_summaries(pd.DataFrame(raw))))
    if (out/"selection.json").exists():
        val = read(out,"validation_per_seed").assign(condition="validation")
        save(out,"validation_summary",pd.DataFrame(_summaries(val)))
        _selected(out, tab)
    print(main[["dataset","horizon","variant",*METRICS]].round(6).to_string(index=False))
    print(paired[(paired.condition=="clean") & (paired.dataset=="mean")].round(5).to_string(index=False))
