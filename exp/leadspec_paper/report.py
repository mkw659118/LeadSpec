"""Publish only complete panels. Metrics stay unrounded through both means and gains."""
from __future__ import annotations

import numpy as np
import pandas as pd

from configs import LeadSpecBackbonesConfig as cfg
from .common import describe_job, logging, save_csv, save_json
from .runner import FILES, jobs, logpath, suites

MET = list(cfg.METRICS)
KEYS = {
    "main": ["model", "variant"], "transfer": ["model", "variant"],
    "later": ["period", "variant", "targets", "zero_targets"],
    "weekly": ["period", "week", "variant", "targets", "zero_targets"],
    "ablation": ["variant"], "weights": ["variant"], "curves": ["lead"],
    "validation": ["c", "ridge"], "sensitivity": ["axis", "value"],
    "subsets": ["M", "folds"], "diagnostic": ["variant"], "fixed_lead": ["variant", "lead"],
    "order": ["mode", "arm", "order_id"]
}


def store(path, frame):
    if frame.isnull().values.any():
        raise ValueError(f"Null entries in {path}")
    save_csv(path, frame.to_dict("records"))


def read_jobs(args, stage, key):
    paths = [args.root/"jobs"/describe_job(*j)/"scores"/(key+".csv") for j in jobs(args) if stage in suites(j)]
    return pd.concat([pd.read_csv(p, float_precision="round_trip") for p in paths], ignore_index=True)


def average(df, key, seeds):
    fields = ["horizon", *KEYS[key]]
    metrics = {"diagnostic": ["A", "C", *MET], "curves": ["level", "local"],
               "validation": ["objective", *MET]}.get(key, MET)
    expected = {"abilene"} if key in ("later", "weekly") else set(cfg.DATASETS)
    if set(df.dataset) != expected or set(df.seed) != set(seeds) or set(df.horizon) != set(cfg.HORIZONS):
        raise ValueError(f"Incomplete domain: {key}")
    if key not in ("later", "weekly", "fixed_lead") and "targets" in df and set(df.targets) != {600}:
        raise ValueError(f"Invalid target coverage: {key}")
    if not np.isfinite(df[metrics].values).all() or df.duplicated(["dataset", "seed", *fields]).any():
        raise ValueError(f"Non-finite or duplicate observations: {key}")
    grouped = df.groupby(["dataset", *fields], sort=False)
    if not (grouped.size() == len(seeds)).all():
        raise ValueError(f"Missing seed(s): {key}")
    networks = grouped[metrics].mean().reset_index()
    across = networks.groupby(fields, sort=False)
    if not (across.size() == len(expected)).all():
        raise ValueError(f"Network pairing error: {key}")
    return networks, across[metrics].mean().reset_index()


def gains(frame, group, reference):
    out = frame.copy()
    for m in MET[:2]:
        refs = frame[reference].set_index(group)[m].to_dict()
        def key(r):
            return tuple(r[k] for k in group) if len(group) > 1 else r[group[0]]
        out[m+"_gain_pct"] = [100.*(1.-r[m]/refs[key(r)]) for r in frame.to_dict("records")]
    return out


def permutation_report(args, mean, natural):
    meta = pd.read_csv(args.root/"orders.csv")
    full = mean.merge(meta, on=["horizon", "order_id"], how="left", validate="many_to_one")
    store(args.root/"tables"/"permutations.csv", full)
    rows = []
    for seq in ("reverse", "shift", "shuffle", "keep_first"):
        for (h, mode, arm), panel in full[full[seq] == 1].groupby(["horizon", "mode", "arm"]):
            row = dict(horizon=h, mode=mode, arm=arm, order=seq, count=len(panel))
            for m in MET:
                row[m] = panel[m].mean()
                row[m+"_std"] = panel[m].std(ddof=0)
            rows.append(row)
    for r in natural[natural.variant == "LeadSpec"].to_dict("records"):
        row = dict(horizon=r["horizon"], mode="natural", arm="both", order="original", count=1)
        for m in MET:
            row[m], row[m+"_std"] = r[m], 0.
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap(args, avg, sweep, main):
    base = main[main.variant == "TQD"]
    rng = np.random.default_rng(20261224)
    n = len(args.seeds)
    pick = rng.integers(0, n, size=(10000, n))
    rows = []
    for r in avg.to_dict("records"):
        h, axis, value = r["horizon"], r["axis"], r["value"]
        ref = base[base.horizon == h]
        cand = sweep[(sweep.horizon == h) & (sweep.axis == axis) & (sweep.value == value)]
        for m in MET[:2]:
            def mean_by_seed(df):
                return df.groupby("seed")[m].mean().reindex(args.seeds).to_numpy()
            b, y = mean_by_seed(ref), mean_by_seed(cand)
            d = 100.*(1.-y[pick].mean(axis=1)/b[pick].mean(axis=1))
            r[m+"_gain_pct"] = 100.*(1.-r[m]/b.mean())
            r[m+"_lo95"], r[m+"_hi95"] = np.quantile(d, [.025, .975])
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(args):
    tables = args.root/"tables"
    by_condition, by_seed = {}, {}
    for stage in ("main", "transfer", "later", "ablation", "weights", "validation",
                  "sensitivity", "order", "diagnostic"):
        if not any(stage in suites(job) for job in jobs(args)):
            continue
        with logging(logpath(args, stage)):
            for key in FILES[stage]:
                frame = read_jobs(args, stage, key)
                net, mean = average(frame, key, args.seeds)
                store(tables/(key+"_per_seed.csv"), frame)
                store(tables/(key+"_by_network.csv"), net)
                if key in ("main", "transfer", "sensitivity"):
                    by_seed[key] = frame
                if key == "transfer":
                    mean = gains(mean, ["model", "horizon"], mean.variant == mean.model)
                    right = frame[(frame.model == frame.variant) | (frame.variant == "LeadSpec")]
                    left = by_seed["main"]
                    cols = ["model", "variant", "dataset", "seed", "horizon"]
                    merged = right.merge(left, on=cols, suffixes=("_III", "_II"), validate="one_to_one")
                    if len(merged) != len(right):
                        raise RuntimeError("Table II / III missing paired rows")
                    diffs = {}
                    for m in MET:
                        diffs[m] = float((merged[m+"_III"]-merged[m+"_II"]).abs().max())
                        if diffs[m] != 0:
                            raise RuntimeError(f"Table II / III mismatch: {m}")
                    save_json(tables/"table_II_III_check.json", dict(rows=len(right), max_abs_diff=diffs))
                    print("Table II/III matching rows:", len(right), "max absolute discrepancies:", diffs)
                elif key == "weights":
                    mean = gains(mean, ["horizon"], mean.variant == "constant")
                elif key == "order":
                    mean = permutation_report(args, mean, by_condition["ablation"])
                elif key == "sensitivity":
                    mean = bootstrap(args, mean, frame, by_seed["main"])
                elif key == "validation":
                    rank = mean.groupby(["c", "ridge"], as_index=False)["objective"].mean().sort_values("objective")
                    store(tables/"validation_ranking.csv", rank)
                    print("Best validation grid setting:", rank.iloc[0].to_dict(),
                          "| fixed main run remains c=2, lambda=0.0003")
                by_condition[key] = mean
                store(tables/(key+".csv"), mean)
                print(f"\n{args.profile} | {key} | {len(frame)} seed rows | {tables/(key+'.csv')}")
                if key not in ("weekly", "fixed_lead", "curves"):
                    print(mean.to_string(index=False, float_format=lambda v: f"{v:.9g}"))
    if "TQD" in args.models:
        for k in ("ablation", "weights", "diagnostic"):
            for h in cfg.HORIZONS:
                def selected(key):
                    z = by_condition[key]
                    return z.loc[(z.variant == "LeadSpec") & (z.horizon == h), MET].to_numpy()
                np.testing.assert_allclose(selected(k), selected("main"), atol=1.e-12, rtol=0.)
        print("LeadSpec consistency checks passed across main, ablation, weights and diagnostics.")
