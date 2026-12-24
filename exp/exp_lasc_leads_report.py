"""Tables for the paired single-head LASC filter study. Reads completed trials only."""
import csv
from collections import defaultdict

import numpy as np

from exp.exp_lasc_leads import FIXED, HOLD, LENGTHS, MAIN, OUT, Q
from exp.exp_lasc_supplement import SEEDS

NAMES = ("NMAE", "NRMSE")
OURS = "spectral6"


def write(stem, rows):
    with (OUT / (stem + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(values):
    return dict(zip(NAMES, values))


def group(records, *names):
    buckets = defaultdict(list)
    for r in records:
        buckets[tuple(r[name] for name in names)].append(r)
    return buckets


def choose(records, case):
    # The selector only receives validation scores. No held-out lead enters its criterion.
    validation = []
    for r in records:
        loss = (r if case == "all" else r["held"][case])["validation"]
        validation.append(dict(ds=r["ds"], col=r["col"],
                               losses=np.stack([np.asarray(loss[k]).reshape(-1, 2).mean(0) for k in FIXED])))
    choices, log = {}, []
    for fields in ((), ("ds",), ("ds", "col")):
        for key, batch in group(validation, *fields).items():
            avg = np.mean([r["losses"] for r in batch], 0)
            winner = FIXED[np.argmin(avg[:, 0])]
            choices[key] = winner
            meta = {"ds": "all", "col": "all", **dict(zip(fields, key))}
            for tag, point in zip(FIXED, avg):
                log.append(dict(case=case, **meta, model=tag, selected=int(tag == winner), **score(point)))
    return choices, log


def add_controls(raw, md, chosen):
    # Aliases, not extra fits. An OD-specific choice uses all its validation seeds.
    return dict(**raw, fixed_global=raw[chosen[()]], fixed_network=raw[chosen[md["ds"],]],
                fixed_path=raw[chosen[md["ds"], md["col"]]])


def boot_indices(paths):
    # Sample entire paths within each network. Seeds and horizons stay together.
    rng = np.random.default_rng(2026)
    ids = np.array([p[0] for p in paths])
    pieces = []
    for ds in np.unique(ids):
        group_ids = np.flatnonzero(ids == ds)
        pieces.append(rng.choice(group_ids, size=(10000, len(group_ids)), replace=True))
    return np.concatenate(pieces, axis=1)


def average_by_path(rows):
    return {key: np.mean([r["scores"] for r in batch], axis=0)
            for key, batch in group(rows, "ds", "col").items()}


def analyze_set(case, ds, h, rows, names, averages, comparisons, path_scores):
    meta = dict(case=case, ds=ds, horizon=h)
    path = average_by_path(rows)
    keys = sorted(path)
    values = np.stack([path[key] for key in keys])
    assert all(np.isfinite(values.ravel()))
    avg = values.mean(0)
    idx = boot_indices(keys)
    own = values[:, names.index(OURS)]
    for k, name in enumerate(names):
        averages.append(dict(**meta, model=name, path_count=len(keys), paired_rows=len(rows), **score(avg[k])))
        if ds == "all":
            for j, (source, col) in enumerate(keys):
                path_scores.append(dict(case=case, ds=source, col=col, horizon=h, model=name,
                                        **score(values[j, k])))
        if name == OURS:
            continue
        diff = values[:, k] - own
        bounds = np.quantile(diff[idx].mean(1), [.025, .975], axis=0)
        for j, metric in enumerate(NAMES):
            comparisons.append(dict(**meta, reference=name, metric=metric,
                                    reference_mean=avg[k, j], lasc_mean=own[:, j].mean(),
                                    gain=diff[:, j].mean(), relative_pct=100*diff[:, j].mean()/avg[k, j],
                                    paths_better=int((diff[:, j] > 0.).sum()), paths=len(keys),
                                    ci_low=bounds[0, j], ci_high=bounds[1, j]))


def summarize(records):
    keys = {(r["ds"], r["col"], r["seed"]) for r in records}
    assert len(records) == len(keys) == 100
    assert all({r["seed"] for r in items} == set(SEEDS)
               for items in group(records, "ds", "col").values())
    validation, raw, curves, fits, averages, comparisons, path_scores, held_raw = ([] for _ in range(8))
    valid_labels = []
    for r in records:
        md = {k: r[k] for k in ("ds", "col", "seed")}
        for case, name, cells, beta in r["fits"]:
            fits.append(dict(**md, case=case, model=name, cells=cells,
                             **{"b" + str(i+1): c for i, c in enumerate(beta)}))
    for case in ("all", *HOLD):
        chosen, log = choose(records, case)
        validation.extend(log)
        print("Validation winners", case, chosen[()], chosen["abilene",], chosen["geant",], flush=True)
        entries, lead_entries = [], []
        for r in records:
            md = {k: r[k] for k in ("ds", "col", "seed")}
            state = r if case == "all" else r["held"][case]
            if case == "all":
                order = Q
                for j, h in enumerate(LENGTHS):
                    columns = add_controls({k: state["main"][k][j] for k in MAIN}, md, chosen)
                    for k, value in columns.items():
                        source = ("archive" if k in ("base", "time6", OURS)
                                  else "selection" if k.startswith("fixed_") else "new")
                        raw.append(dict(**md, horizon=h, model=k, source=source, **score(value)))
                    entries.append(dict(**md, h=h, scores=np.array(list(columns.values()))))
            else:
                order = state["unseen"]
                assert set(HOLD[case]).isdisjoint(order) and set(order) | set(HOLD[case]) == set(Q)
            lead_items = add_controls(state["leads"], md, chosen)
            lead_values = np.array(list(lead_items.values()))
            if case != "all":
                columns = dict(zip(lead_items, lead_values.mean(axis=1)))
                entries.append(dict(**md, h="held", scores=lead_values.mean(axis=1)))
                for tag, v in columns.items():
                    held_raw.append(dict(case=case, **md, model=tag, n_leads=len(order),
                                         targets_per_lead=r["test_targets"], **score(v)))
            lead_entries.append(dict(**md, scores=lead_values))
        names = list(columns)
        lead_names = list(lead_items)
        valid_labels.append(dict(case=case, train=" ".join(map(str, Q if case == "all" else HOLD[case])),
                                 eval=" ".join(map(str, order)), global_choice=chosen[()],
                                 abilene_choice=chosen["abilene",], geant_choice=chosen["geant",]))
        for ds in ("all", "abilene", "geant"):
            cohort = [r for r in entries if ds in ("all", r["ds"])]
            for h in (("all", *LENGTHS) if case == "all" else ("held",)):
                subset = [r for r in cohort if h in ("all", r["h"])]
                analyze_set(case, ds, h, subset, names, averages, comparisons, path_scores)
            per_path = average_by_path([r for r in lead_entries if ds in ("all", r["ds"])])
            paths = sorted(per_path)
            means = np.stack([per_path[p] for p in paths])
            idx = boot_indices(paths)
            g = means[:, lead_names.index("fixed_global")] - means[:, lead_names.index(OURS)]
            ci = np.quantile(g[idx].mean(1), [.025, .975], axis=0)
            avg = means.mean(0)
            for j, h in enumerate(order):
                for m, metric in enumerate(NAMES):
                    curves.append(dict(case=case, ds=ds, lead=int(h), metric=metric,
                                       **dict(zip(lead_names, avg[:, j, m])),
                                       gain_vs_global_fixed=g[:, j, m].mean(),
                                       paths_better=int((g[:, j, m] > 0.).sum()), paths=len(paths),
                                       ci_low=ci[0, j, m], ci_high=ci[1, j, m]))
    assert len(fits) == 2500 and len(raw) == 3200
    for key, rows in (("validation", validation), ("protocol", valid_labels), ("coefficients", fits),
                      ("prefix_scores", raw), ("heldout_scores", held_raw), ("summary", averages),
                      ("paired_gain", comparisons), ("per_path", path_scores), ("by_lead", curves)):
        write(key, rows)
    write("coverage", [{k: r[k] for k in ("ds", "col", "seed", "val_targets", "test_targets")}
                       for r in records])
    for r in comparisons:
        if r["ds"] == "all" and r["horizon"] in ("all", "held") and r["reference"] == "fixed_global":
            print(r, flush=True)
