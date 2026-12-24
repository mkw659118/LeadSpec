"""Compact experimental result tables and validation of the paired designs."""
import csv
import math
import statistics as stats
from collections import defaultdict
from exp.exp_lasc_supplement import OUT, CK, MAIN, SEEDS, H
from exp.exp_lasc_measure import write


def read_file(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def groups(rows, keys):
    answer = defaultdict(list)
    for row in rows:
        answer[tuple(row[k] for k in keys.split())].append(row)
    return answer


def summarize():
    got = []

    def get_avg(rs, k):
        return stats.mean(float(row[k]) for row in rs)

    def add(name, records, keys):
        for values, rs in groups(records, keys).items():
            cells = groups(rs, "ds seed h")
            expected = len(rs) // len(cells)
            assert all(len(c) == expected for c in cells.values()), (name, values)
            got.append(dict(experiment=name, split=rs[0].get("part", "test"),
                            setting=" ".join(k + "=" + val for k, val in zip(keys.split(),
                                                                             values) if k not in ("part", "model")),
                            model=rs[0]["model"], combinations=len(rs),
                            **{k: get_avg(rs, k) for k in ("NMAE", "NRMSE", "COS", "window", "wrmse", "last", "lrmse")}))

    def pairs(source, key):
        table = groups(source, key)
        reduced = []
        for values, rs in table.items():
            models = groups(rs, "model")
            b, f = models[("base",)], models[("full",)]
            idx = lambda r: (r["ds"], r["col"], r["seed"], r["h"], r["targets"])
            assert sorted(map(idx, b)) == sorted(map(idx, f))
            pre, post = get_avg(b, "NMAE"), get_avg(f, "NMAE")
            wins = sum(float(z["NMAE"]) > float(o["NMAE"])
                       for z, o in zip(sorted(b, key=idx), sorted(f, key=idx)))
            reduced.append(dict(zip(key.split(), values), pairs=len(b), wins=wins, base=pre, full=post,
                                relative_gain_pct=100 * (1 - post / pre), base_RMSE=get_avg(b, "NRMSE"), full_RMSE=get_avg(f, "NRMSE"),
                                window_base=get_avg(b, "window"), window_full=get_avg(f, "window")))
        return reduced
    assert len(list(CK.glob("*.pt"))) == 280
    assert len(read_file("training")) == 230 and len(read_file("aux_train")) == 50
    raw = read_file("interventions")
    assert len(raw) == 3360
    add("interventions", raw, "part model")
    for name, expected in (("full", .502728805832), ("base", .510236086861)):
        value = get_avg([r for r in raw if r["model"] == name and r["part"] == "test"], "NMAE")
        assert abs(value - expected) < 1e-6
    for tag, cells in groups(read_file("paired"), "experiment").items():
        axis = {"path": "ds", "backbone": "net", "length": "L", "few": "pct"}[tag[0]]
        add(tag[0], cells, "part " + axis + " model")
        if tag[0] == "path":
            add("all_paths", cells, "part model")
            flow = pairs([c for c in cells if c["part"] == "test"], "ds col")
            assert len(flow) == 20 and all(r["pairs"] == 20 for r in flow)
            write("per_OD", flow)
        if tag[0] == "backbone":
            ext = pairs([c for c in cells if c["part"] == "test"], "net")
            assert len(ext) == 3 and all(r["pairs"] == 40 for r in ext)
            write("per_backbone", ext)
    add("missing", read_file("missing"), "level model")
    add("rolling", read_file("rolling"), "part mode model")
    assert all(math.isfinite(r[k]) for r in got for k in ("NMAE", "NRMSE", "COS", "window", "last"))
    write("summary", got)
    extra = []
    for name, by in (("unseen", "net"), ("interpolated", ""), ("extrapolation", "h"),
                     ("subsample", "stride"), ("scenes", "cat")):
        for key, ls in groups(read_file(name), by).items():
            extra.append(dict(experiment=name, group=" ".join(key), records=len(ls),
                              **{k: get_avg(ls, k) for k in ("base", "full", "gain", "baseRMSE", "fullRMSE")}))
    write("conditional_summary", extra)
    assert len(read_file("latency")) == 16 and len(read_file("weight_strata")) == 400
    assert len(read_file("permutation")) == 1000 and len(read_file("missing")) == 3200
    assert len(read_file("deadlines")) == 138
    print("Verified 280 fitted checkpoints and paired test coverage.")
