"""Aggregate within task, then compare paired seeds and equal-weight network means."""
import json
import pandas as pd
import numpy as np

from exp import exp_leadspec as study
from exp.exp_pgsc6_collect import meanstd

K = list(study.KEYS)
REF = study.prior.OUT
BASE = study.BASE
LABEL = study.LABEL
SIX = study.six.LABEL
SWEEPS = {
    "response_c": sorted([*study.RESPONSE_GRID.items(), (LABEL, study.DEFAULTS.c)], key=lambda p: p[1]),
    "ridge": sorted([*study.RIDGE_GRID.items(), (LABEL, study.DEFAULTS.ridge)], key=lambda p: p[1]),
    "blocks": [("last1", 1), ("last2", 2), (LABEL, study.DEFAULTS.folds)],
}


def save(folder, name, df):
    df.to_csv(folder / (name+".csv"), index=False, encoding="utf-8-sig")


def read(folder, name):
    return pd.read_csv(folder / (name+".csv"), float_precision="round_trip")


def paired(df, keys):
    out = []
    for tag, part in df.groupby(keys, sort=False):
        stats = {v: g.sort_values("seed")[K].values for v, g in part.groupby("variant", sort=False)}
        p = stats[LABEL]
        for m, ref in stats.items():
            if m == LABEL:
                continue
            if p.shape != ref.shape or p.shape != (len(study.SEEDS), len(K)):
                raise ValueError("Unpaired variants")
            win = (ref-p)*[1, 1, -1] > 0.
            rel = (1-p.mean(0)[:2]/ref.mean(0)[:2])*100
            out.append(dict(**dict(zip(keys, tag)), model=LABEL, reference=m, NMAE_drop_pct=rel[0],
                            NRMSE_drop_pct=rel[1], COS_gain=(p-ref).mean(0)[2],
                            NMAE_wins=win[:, 0].sum(), NRMSE_wins=win[:, 1].sum(), COS_wins=win[:, 2].sum(),
                            error_wins=win[:, :2].all(1).sum(), all_wins=win.all(1).sum()))
    return pd.DataFrame(out)


def sweep(summary):
    out = []
    for field, options in SWEEPS.items():
        for key, value in options:
            for name in (LABEL, SIX):
                tag = name if key == LABEL else key if name == LABEL else "6_"+key
                group = summary[summary.variant == tag].copy()
                group["model"], group["parameter"], group["value"] = name, field, value
                group["default"] = key == LABEL
                out.append(group)
    return pd.concat(out, ignore_index=True)


def archive_table(folder, clean):
    # Only LeadSpec and the eleven published baselines enter the main ranking.
    hist = pd.read_csv(REF/"baselines.csv")
    out = []
    for ds, h in study.TASKS:
        z = hist[(hist.dataset == ds) & (hist.horizon == h) & hist.panel.isin(["V", "VI"])]
        assert len(z) == 11 and not z.model.str.contains("datp", case=False).any()
        sel = clean.loc[(clean.dataset == ds) & (clean.horizon == h) & (clean.variant == LABEL)].iloc[0]
        a = dict(panel=z.panel.iloc[0], dataset=ds, horizon=h, model=LABEL,
                 **{k: sel[k] for k in K}, source="measured, 10 seeds")
        table = pd.concat([pd.DataFrame([a]), z], ignore_index=True)
        for k in K:
            shown = table[k].map(lambda x: float("%.4f" % x))
            table[k+"_rank"] = shown.rank(method="dense", ascending=k != "COS").astype(int)
        out.append(table)
    save(folder, "main_tables", pd.concat(out, ignore_index=True))


def collect(folder):
    evidence = json.loads((folder / "evaluation.json").read_text(encoding="utf8"))
    assert study.sign(folder / "fit.json") == evidence["fit"]
    for path, digest in evidence["files"].items():
        assert study.sign(folder / path) == digest
    df = read(folder, "per_seed")
    assert len(df) == 44 * study.JOBS and set(df.seed) == set(study.SEEDS)
    keys = ["dataset", "horizon", "condition"]
    all_summary = meanstd(df, keys+["variant"], K)
    clean = all_summary[all_summary.condition == "clean"]
    # Check reused variants at full precision, not at the rounded table precision.
    check = df[df.variant.isin(["TQD", SIX]) | df.variant.str.startswith("6_")].copy()
    check.variant = check.variant.str.replace("^6_", "", regex=True)
    prior = pd.read_csv(REF/"per_seed.csv", float_precision="round_trip")
    joined = check.merge(prior, on=keys+["seed", "variant"], validate="1:1", suffixes=("", "_old"))
    assert len(joined) == len(check) == 18 * study.JOBS
    np.testing.assert_allclose(joined[K].values, joined[[m+"_old" for m in K]].values, rtol=0, atol=1.e-13)
    save(folder, "summary", all_summary)
    save(folder, "prediction", clean[clean.variant.isin(BASE)])
    save(folder, "paired", paired(df, keys))
    save(folder, "ablation", all_summary[all_summary.variant.isin(
        ["TQD", SIX, "6_no_phase", "6_no_energy", *study.CONTROL])])
    save(folder, "sensitivity", sweep(clean))
    archive_table(folder, clean)
    for stem in ("direct", "lead"):
        dims = ["dataset", "horizon"]+(["lead"] if stem == "lead" else [])
        part = read(folder, stem)
        save(folder, stem+"_summary", meanstd(part, dims+["variant"], K))
        save(folder, stem+"_paired", paired(part, dims))
    aggregate = []
    for name, raw in (("main", df[df.condition == "clean"]), ("block", df[df.condition == "block"]), ("direct", read(folder, "direct"))):
        group = raw.groupby(["horizon", "variant", "seed"], sort=False)
        assert (group.dataset.nunique() == 2).all()
        a = group[K].mean().reset_index()
        a["score"] = name
        aggregate.append(a)
    joint = pd.concat(aggregate, ignore_index=True)
    average = meanstd(joint, ["score", "horizon", "variant"], K)
    save(folder, "network_mean", average)
    save(folder, "network_paired", paired(joint, ["score", "horizon"]))
    save(folder, "network_sensitivity", sweep(average[average.score == "main"]))
    print(f"{study.JOBS} jobs, {len(check)} archived comparisons matched. {LABEL} network metrics")
    print(average[average.variant == LABEL].round(7).to_string(index=False))
