"""Verify raw windows and report per-seed, per-network and equal-weight averages."""
from itertools import product

import numpy as np
import pandas as pd

from configs.LeadSpecConfig import DEFAULTS, SEEDS, TASKS, HORIZONS
from configs.SASCConfig import ARCHIVE, STUDY_DIR as SASC_DIR, C_GRID
from exp import exp_leadspec as ref
from exp.exp_sasc_report import _aggregate, _metrics, _summaries, read, save, KEY, METRICS
from exp.exp_spectral_study import (KINDS, GRID, key, select, checked_archive, load,
                                    source_hashes, test_labels)

REFERENCES = ("TQD", "fixed_band", "LeadSpec", "SASC")
# Only these rounded validation-selected fixed-response means survived the earlier sweep.
# Source: results/sasc_full/README_zh.md section 3. Never manufacture seed-level scores.
OLD_FIXED = {5: (1, .433169, .527360, .704416), 20: (16, .547291, .648305, .473533)}


def verify(out):
    plan = load(out, "plan")
    if plan["model"] != "spectral-study" or tuple(plan["filters"]) != KINDS:
        raise ValueError("Wrong study directory")
    index = checked_archive()
    fit = load(out, "fit")
    if fit["sources"] != source_hashes() or set(fit["jobs"]) != set(index):
        raise ValueError("Calibration sources or jobs changed")
    selection = select(read(out, "validation_per_seed").to_dict("records"))
    if selection != load(out, "selection"):
        raise ValueError("Validation choices do not match")
    scores = read(out, "per_seed").set_index(KEY + ["condition", "variant"])[METRICS]
    if not scores.index.is_unique:
        raise ValueError("Duplicated output")
    errors, hashes, ck, expected = [], {}, {}, set()
    for (ds, h), seed in product(TASKS, SEEDS):
        tag = ref.code(ds, h, seed)
        result = fit["jobs"][tag]
        if len(result["folds"]) != DEFAULTS.folds or set(result["weights"]) != set(GRID):
            raise ValueError("Incomplete fit")
        for k, w in result["weights"].items():
            if len(w) != 4:
                raise ValueError("Invalid coefficients")
            np.testing.assert_array_equal(w, np.mean([f[k] for f in result["folds"]], axis=0))
        path = out/"windows"/(tag+".npz")
        hashes[tag] = ref.sign(path)
        ck[tag] = ref.sign(out/"checkpoints"/(tag+".pt"))
        with np.load(path, allow_pickle=False) as pred, np.load(index[tag], allow_pickle=False) as old:
            for name in ("truth", "indices"):
                np.testing.assert_array_equal(pred[name], old[name])
            np.testing.assert_array_equal(pred["indices"], np.arange(2400, 3001-h))
            truth = _aggregate(pred["truth"])
            for k in test_labels(selection, h):
                for cond, prefix in (("clean", ""), ("block", "block_")):
                    item = (ds, h, seed, cond, k)
                    expected.add(item)
                    p = pred[prefix+k]
                    if p.shape != (601-h, h) or not np.isfinite(p).all() or p.min() < 0:
                        raise ValueError("Invalid window predictions")
                    errors.extend(abs(_metrics(truth, _aggregate(p))-scores.loc[item].values))
    if set(scores.index) != expected or not np.isfinite(errors).all() or max(errors) > 1e-11:
        raise ValueError("Independent rescoring failed")
    status = dict(status="pass", jobs=len(hashes), predictions=len(scores), metric_checks=len(errors),
                  max_error=float(max(errors)), windows=hashes, checkpoints=ck,
                  references={p.name: ref.sign(p/"per_seed.csv") for p in (ARCHIVE, SASC_DIR)},
                  files={f: ref.sign(out/f) for f in ("fit.json", "plan.json", "selection.json",
                                                     "per_seed.csv", "validation_per_seed.csv")})
    if (out/"verified.json").exists():
        if status != load(out, "verified"):
            raise ValueError("Evidence changed since verification")
    else:
        ref.write_json(out/"verified.json", status)
    print("Verified", len(hashes), "jobs,", len(errors), "metrics. Max error", max(errors))
    return status


def archived_c(folder, variant, h):
    df = read(folder, "validation_per_seed")
    scores = {}
    for c in C_GRID:
        label = variant if c == DEFAULTS.c else f"c{c:g}"
        part = df[(df.variant == label) & (df.horizon == h)]
        if len(part) != 2*len(SEEDS) or part.duplicated(KEY).any():
            raise ValueError("Incomplete control validation")
        scores[c] = part.NRMSE.mean()
    return min(scores, key=scores.get)


def paired(rows, controls):
    for (h, cond), df in rows.groupby(["horizon", "condition"]):
        for ds, group in [*df.groupby("dataset"), ("mean", df)]:
            values = {k: g.set_index(KEY).sort_index()[METRICS[:2]]
                      for k, g in group.groupby("variant")}
            for kind in KINDS:
                current = values[kind]
                wins = {}
                info = dict(dataset=ds, horizon=h, condition=cond, variant=kind, pairs=len(current))
                for name in controls:
                    base = values[name]
                    if not current.index.equals(base.index) or not base.index.is_unique:
                        raise ValueError("Unpaired control " + name)
                    lower = current < base
                    wins[name] = lower.all(axis=1)
                    gains = 100 * (1-current.mean()/base.mean())
                    yield dict(**info, reference=name, both=int(wins[name].sum()),
                               nmae_wins=int(lower.NMAE.sum()), nrmse_wins=int(lower.NRMSE.sum()),
                               nmae_drop_pct=gains.NMAE, nrmse_drop_pct=gains.NRMSE)
                if "fixed_band" in controls:
                    for names, label in ((REFERENCES[:3], "all_three"), (REFERENCES, "all_four")):
                        total = np.logical_and.reduce([wins[n] for n in names])
                        yield dict(**info, reference=label, both=int(total.sum()))


def report(out):
    selection = load(out, "selection")
    alt, lead, sasc = [read(p, "per_seed") for p in (out, ARCHIVE, SASC_DIR)]
    old = {"TQD": lead, "fixed_band": lead, "LeadSpec": lead, "SASC": sasc}
    tuned = {(k, h): archived_c(p, k, h) for k, p in (("LeadSpec", ARCHIVE), ("SASC", SASC_DIR))
             for h in HORIZONS}
    totals, pairs, long_rows = [], [], []
    for protocol in ("default", "selected_vs_default", "selected"):
        selected = protocol == "selected"
        controls = [k for k in REFERENCES if k != "fixed_band" or not selected]
        subsets = []
        for h in HORIZONS:
            for kind in [*controls, *KINDS]:
                if kind in KINDS:
                    source = alt
                    c = DEFAULTS.c if protocol == "default" else selection["c"][str(h)][kind]
                    k = key(kind, c)
                else:
                    source = old[kind]
                    c = tuned.get((kind, h), DEFAULTS.c) if selected else DEFAULTS.c
                    k = kind if c == DEFAULTS.c else f"c{c:g}"
                    if kind == "TQD":
                        c = np.nan
                subset = source[(source.horizon == h) & (source.variant == k)]
                if selected:
                    subset = subset[subset.condition == "clean"]
                if len(subset) != 2*len(SEEDS)*(1 if selected else 2):
                    raise ValueError("Incomplete results for " + kind)
                subsets.append(subset.assign(variant=kind, c=c))
        data = pd.concat(subsets, ignore_index=True)
        long_rows.append(data.assign(protocol=protocol))
        stats = pd.DataFrame(_summaries(data))
        stats = stats.merge(data[["horizon", "variant", "c"]].drop_duplicates(),
                            on=["horizon", "variant"], validate="many_to_one")
        if selected:
            extra = [dict(dataset="mean", horizon=h, condition="clean", variant="fixed_band",
                          c=c, NMAE=a, NRMSE=b, COS=d) for h, (c,a,b,d) in OLD_FIXED.items()]
            stats = pd.concat([stats, pd.DataFrame(extra)], ignore_index=True)
        totals.append(stats.assign(protocol=protocol))
        pairs.append(pd.DataFrame(paired(data, controls)).assign(protocol=protocol))
    summary = pd.concat(totals, ignore_index=True)
    save(out, "summary", summary)
    save(out, "paired", pd.concat(pairs, ignore_index=True))
    save(out, "comparison_per_seed", pd.concat(long_rows, ignore_index=True))
    main = summary[(summary.dataset == "mean") & (summary.condition == "clean")
                   & (summary.protocol != "selected_vs_default")]
    save(out, "main", main)
    print(main[["protocol", "horizon", "variant", "c", "NMAE", "NRMSE"]].to_string(index=False))
