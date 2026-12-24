"""Frozen-TQD development and prospective path replication for single-head LASC."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from exp.exp_lead_paths import OUT as WORK, models, model_path
from exp.exp_lasc_leads import Q, LENGTHS, fit, corrected, prefix, eval_split, signature, OUT as PRIOR
from exp.exp_lasc_measure import split
from exp.exp_lasc_simple import design, DEST as SIMPLE
from exp.exp_lasc_supplement import newnet, stream
from layers.LeadSpectrum import LeadSpectrum, FAMILIES, CANDIDATES

OUT = WORK / "verified"
FIX = (1, 5, 10, 20)
ALL = ["base", "time6", "time4"] + [name + suffix for name in FAMILIES
                                     for suffix in [""] + ["_f"+str(c) for c in FIX]]
LOCK = OUT / "locked.json"


def write(name, rows):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(path, obj):
    raw = json.dumps(obj, allow_nan=False, indent=1)
    if path.exists():
        if path.read_text(encoding="utf8") != raw:
            raise ValueError(f"Existing results differ: {path}")
        return
    tmp = path.with_suffix(".partial")
    tmp.write_text(raw, encoding="utf8")
    tmp.replace(path)


def archive():
    coefs = {}
    with (SIMPLE / "coefficients.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["model"] in ("time6", "spectral6"):
                key = r["ds"], int(r["col"]), int(r["seed"])
                coefs.setdefault(key, {})[{"time6":"time6", "spectral6":"lasc6"}[r["model"]]] = json.loads(r["coefficients"])
    assert len(coefs) == 100
    return coefs


def phi(a, layer, name):
    if name in ("time6", "time4"):
        vec = design(a["x"], a["b"], spectral=False)
        return vec if name == "time6" else vec[:, :, [0,1,4,5]]
    kind, _, fixed = name.partition("_f")
    return layer.features(kind, None if fixed == "" else int(fixed))


def evaluate(a, layer, tag, beta):
    if len(a["b"]) not in (300,600):
        raise ValueError("Prefix evaluation needs all origins, including the final four partial windows")
    pred = a["b"] if tag == "base" else corrected(a, phi(a, layer, tag), np.asarray(beta))
    return [prefix(a, pred, h) for h in LENGTHS]


def file_for(task, stage):
    return OUT / stage / (model_path(task, False).stem + ".json")


def read_all(jobs, stage):
    rows = [json.loads(file_for(t, stage).read_text(encoding="utf8")) for t in jobs]
    assert len(rows) == len({tuple(r["task"]) for r in rows}) == 100
    assert all(tuple(r["task"]) == t for r, t in zip(rows,jobs))
    return rows


def fixed_names(name):
    return [name+"_f"+str(c) for c in FIX]


def select(rows):
    """Rank new filters by equal relative weight on both error metrics, using validation only."""
    means = {k:np.mean([r["val"][k] for r in rows],axis=(0,1)) for k in ALL}
    balance = {k:float(np.mean(v/means["base"])) for k,v in means.items()}
    best = min(CANDIDATES, key=balance.get)
    best_mae = min(CANDIDATES, key=lambda k:means[k][0])
    fixed = {k:min(fixed_names(k), key=lambda f:means[f][0]) for k in FAMILIES}
    network = {}
    for ds in ("abilene","geant"):
        sub = [r for r in rows if r["task"][0] == ds]
        network[ds] = {k:min(fixed_names(k),key=lambda t:np.mean([np.array(r["val"][t])[:,0] for r in sub]))
                       for k in FAMILIES}
    info = dict(primary=best, nmae_only=best_mae, matched_fixed=fixed, network_fixed=network,
                objective="mean of macro NMAE / base NMAE and macro NRMSE / base NRMSE",
                controls="fixed query minimizing validation NMAE in original development cohort",
                eligible=list(CANDIDATES), leads=Q.tolist(), horizons=list(LENGTHS))
    tab = [dict(model=k, NMAE=means[k][0], NRMSE=means[k][1], balanced=balance[k],
                chosen=int(k==best), best_mae=int(k==best_mae), matched=int(k in fixed.values())) for k in ALL]
    return info,tab


def confirmation_list(lock):
    # One preselected primary, the NMAE-only alternative and the 2 x 2 analysis.
    full = set(("lasc6", "split4", lock["primary"], lock["nmae_only"]))
    # Also evaluate dynamic alternatives without reselecting on these paths.
    return [k for k in ALL if "_f" not in k or k.partition("_f")[0] in full]


@torch.no_grad()
def run(stage, data, i, n):
    OUT.mkdir(exist_ok=True, parents=True)
    old = models(data, False)
    if stage == "lead-lock":
        vals = read_all(old, "lead-dev")
        info, tab = select(vals)
        info["dev_sources"] = sorted(set(r["source"] for r in vals))
        save(LOCK,info)
        write("validation",tab)
        print(info)
        return
    if stage == "lead-report":
        from exp.exp_lead_results import export
        return export(read_all(old, "lead-eval"),read_all(models(data,True), "lead-confirm"),
                      json.loads(LOCK.read_text(encoding="utf8")))
    new = stage == "lead-confirm"
    dev = stage == "lead-dev"
    jobs = models(data,new)
    assert len(set(jobs)) == 100
    source = signature(Path(__file__).parents[1]/"layers"/"LeadSpectrum.py") + signature(__file__)
    if not dev:
        lock = json.loads(LOCK.read_text(encoding="utf8"))
        assert lock["dev_sources"] == [source]
    names = confirmation_list(lock) if new else ALL
    legacy = archive() if dev else {}
    (OUT/stage).mkdir(exist_ok=True)
    for pos,task in enumerate(jobs[i::n],1):
        path = file_for(task,stage)
        src = model_path(task,new)
        ck = signature(src)
        if path.is_file():
            stored = json.loads(path.read_text(encoding="utf8"))
            if stored["checkpoint"] != ck or stored["source"] != source:
                raise RuntimeError(f"Source changed, inspect {path}")
            continue
        ds, col, length, pct, name, seed = task
        w = stream(ds,col,length,pct)
        pack = torch.load(src, map_location="cpu",weights_only=True)
        assert tuple(pack["task"]) == task
        net = newnet(name).eval()
        net.load_state_dict(pack["state"])
        rec = dict(task=task, source=source, checkpoint=ck)
        if not new:
            prev = json.loads((PRIOR/"cache"/(src.stem+".json")).read_text(encoding="utf8"))
            assert ck == prev["fingerprint"][-1]
        # The initial development cache is used only for previously fitted coefficients.
        # Its truncated-window scores never enter validation selection or reporting.
        fit_cache = WORK / "lead-dev" / (src.stem + ".json")
        if dev and fit_cache.exists():
            record = json.loads(fit_cache.read_text(encoding="utf8"))
            assert tuple(record["task"]) == task and record["checkpoint"] == ck
            assert record["source"].startswith(signature(Path(__file__).parents[1]/"layers"/"LeadSpectrum.py"))
            beta = record["coef"]
            assert set(beta) == set(names) - {"base"}
            rec["coef"] = beta
        elif dev or new:
            tr = split(w,net,"train")
            layer = LeadSpectrum(tr["x"],tr["b"])
            beta = {} if new else dict(legacy[ds,col,seed])
            if dev:
                for case, tag, _, coeff in prev["fits"]:
                    if case=="all" and tag.startswith("fixed"):
                        beta["lasc6_f"+tag[5:]] = coeff
                assert len(beta) == 6
            for tag in names:
                if tag != "base" and tag not in beta:
                    coef,_ = fit(tr,phi(tr,layer,tag),Q)
                    beta[tag] = coef.tolist()
            rec["coef"] = beta
        else:
            stored = json.loads(file_for(task,"lead-dev").read_text(encoding="utf8"))
            assert stored["source"] == source and stored["checkpoint"]==ck
            beta = stored["coef"]
        part = "val" if dev else "test"
        a = eval_split(w,net,part)
        layer = LeadSpectrum(a["x"],a["b"])
        rec[part]={}
        aliases = {"lasc6":"spectral6","base":"base","time6":"time6",
                   **{"lasc6_f"+str(c):"fixed"+str(c) for c in FIX}}
        for tag in names:
            if not new and tag in aliases and aliases[tag] in prev["validation" if dev else "main"]:
                out = prev["validation" if dev else "main"][aliases[tag]]
                if tag == "lasc6_f20":
                    np.testing.assert_allclose(evaluate(a,layer,tag,beta[tag]),out,atol=1.e-11,rtol=0.)
            else:
                out = evaluate(a,layer,tag,beta.get(tag))
            assert np.isfinite(out).all()
            rec[part][tag] = out
        save(path,rec)
        if pos % 5 == 0:
            print(stage,i,pos,flush=True)
