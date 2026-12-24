"""Aggregation, main-table export and independent scoring of saved windows."""
import numpy as np
import pandas as pd
from exp import exp_leadspec_arc as a

MET = list(a.KEYS)


def save(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def summarize(df, by):
    groups = df.groupby(by, sort=False)[MET]
    return groups.mean().join(groups.std().add_suffix("_std")).reset_index()


def collect(out):
    raw = pd.read_csv(out / "per_seed.csv", float_precision="round_trip")
    by = ["condition", "horizon", "variant"]
    per_task = summarize(raw, ["dataset"] + by)
    per_seed = raw.groupby(by + ["seed"], sort=False)[MET].mean().reset_index()
    net = summarize(per_seed, by)
    save(per_task, out / "summary.csv")
    save(per_seed, out / "network_per_seed.csv")
    save(net, out / "network_mean.csv")
    save(net[net.variant.isin(a.ABLATIONS) & (net.condition != "validation")], out / "ablation.csv")
    sensitivity = []
    for parameter, options in a.SELECTION.items():
        for key, value in options:
            r = net[(net.variant == key) & (net.condition != "block")].copy()
            r["parameter"], r["value"], r["default"] = parameter, value, key == a.NAME
            sensitivity.append(r)
    sweep = pd.concat(sensitivity, ignore_index=True)
    assert len(sweep) == 52
    save(sweep, out / "sensitivity.csv")
    reference = pd.read_csv(a.OLD / "main_tables.csv", float_precision="round_trip")
    ranks = []
    for ds, h in a.TASKS:
        z = reference[(reference.dataset == ds) & (reference.horizon == h)].copy()
        assert len(z) == 12 and (z.model == a.JOINT).sum() == 1
        result = per_task.query("dataset==@ds and horizon==@h and condition=='clean'")
        top = result[result.variant == a.NAME].iloc[0]
        match = z.model == a.JOINT
        z.loc[match,"source"] = "ARC, 10 seeds, archived errors + reconstructed COS"
        for metric in MET:
            z.loc[match, metric] = top[metric]
            v = z[metric].map(lambda x: float("%.4f" % x))
            z[metric + "_rank"] = v.rank(method="dense", ascending=metric != "COS").astype(int)
        ranks.append(z)
    save(pd.concat(ranks, ignore_index=True), out / "main_tables.csv")
    for name, columns in (("lead", ["horizon", "lead", "variant"]), ("direct", ["horizon", "variant"])):
        grid = pd.read_csv(out / (name + ".csv"))
        means = grid.groupby(columns + ["seed"],sort=False)[MET].mean().reset_index()
        save(summarize(means, columns), out / (name + "_summary.csv"))
    pairs = []
    for (split,h), group in per_seed.groupby(["condition","horizon"]):
        p = group[group.variant==a.NAME].sort_values("seed")[MET].values
        for name,r in group.groupby("variant"):
            if name==a.NAME:
                continue
            b = r.sort_values("seed")[MET].values
            assert b.shape == p.shape == (10,3)
            gains = 100*(1-p.mean(0)[:2]/b.mean(0)[:2])
            wins = (p<b)[:,:2]
            pairs.append(dict(condition=split,horizon=h,control=name,NMAE_gain=gains[0],NRMSE_gain=gains[1],
                              COS_diff=p[:,2].mean()-b[:,2].mean(),NMAE_wins=wins[:,0].sum(),
                              NRMSE_wins=wins[:,1].sum(),both_wins=wins.all(1).sum()))
    a.write(out / "paired.csv", pairs)
    print(net[(net.variant==a.NAME) & (net.condition=="clean")].to_string(index=False))


def independent(truth, pred):
    """Sum along overlapping diagonals independently of the training helper."""
    def merge(x):
        n, h = x.shape
        count = np.zeros(n+h-1)
        total = np.zeros_like(count)
        for j in range(h):
            total[j:j+n] += x[:,j]
            count[j:j+n] += 1
        return (total/count).astype("f").astype("d")
    y, p = merge(truth), merge(pred)
    err = p-y
    u, v = y-y.mean(), p-p.mean()
    return [np.abs(err).sum()/(abs(y).sum()+1e-8), np.linalg.norm(err)/(np.linalg.norm(y)+1e-8),
            np.sum(u*v)/(np.linalg.norm(u)*np.linalg.norm(v)+1e-8)]


def verify(out, ctx):
    rows = a.table(out / "per_seed.csv")
    parts = {(r["dataset"],int(r["horizon"]),int(r["seed"]),r["condition"],r["variant"]):r for r in rows}
    expected = len(a.TASKS)*len(a.SEEDS)*(2*len(a.ABLATIONS)+2*len(a.SWEEP)+1)
    if len(parts)!=len(rows) or len(rows)!=expected:
        raise ValueError("Missing or duplicate results")
    diffs = []
    weights = a.read(out / "fit.json")["jobs"]
    for ds, h in a.TASKS:
        for s in a.SEEDS:
            tag = (ds,h,s)
            name = a.old.code(*tag)
            np.testing.assert_allclose(weights[name]["weights"][a.NAME], ctx["reference"][tag],rtol=0,atol=1e-14)
            with a.load_grid(*tag,ctx) as src, np.load(out / "windows" / (name + ".npz"),allow_pickle=False) as new:
                np.testing.assert_array_equal(src["truth"],new["truth"])
                np.testing.assert_array_equal(new["indices"],np.arange(2400,3001-h))
                for split, pre in [("clean",""),("block","block_")]:
                    for k in a.ABLATIONS + (a.SWEEP if split=="clean" else ()):
                        pred = (src if k in a.REUSE else new)[pre+k]
                        ref = parts[tag+(split,k)]
                        diff = np.abs(np.array(independent(new["truth"],pred))-[float(ref[v]) for v in MET])
                        diffs.append(float(diff.max()))
            for k in (a.NAME,*a.SWEEP):
                r = parts[tag+("validation", k)]
                assert int(r["targets"]) == (272 if ds=="abilene" else 300)
                assert np.isfinite([float(r[v]) for v in MET]).all()
    assert max(diffs) < 2e-6
    assert len(a.table(out / "sensitivity.csv"))==52 and len(a.table(out / "main_tables.csv"))==48
    proof = dict(status="pass", model=a.NAME, jobs=len(weights), seed_rows=len(parts),
                 replayed_metrics=len(diffs)*3, max_error=max(diffs),
                 reuse_errors=sum(r["source"]=="prior_errors_new_COS" for r in rows),
                 old_rows=sum(r["source"]=="verified_archive" for r in rows),
                 raw_manifest=a.digest(out / "evaluation.json"),
                 summary={p.name:a.digest(p) for p in sorted(out.glob("*.csv"))})
    dest = out / "verified.json"
    if dest.exists() and a.read(dest) != proof:
        raise ValueError("Verified outputs have changed")
    if not dest.exists():
        a.old.write_json(dest, proof)
    print("Verified",len(parts),"score rows, maximum error",max(diffs))

