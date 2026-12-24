"""Read-only replay of the paper models with new post-hoc calibrations, no TQD training.
Run from the repository root: python -B -m exp.exp_leadspec_reliability
"""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from configs.LeadSpecConfig import TASKS, SEEDS, HORIZONS, DEFAULTS
from configs.SASCConfig import ARCHIVE, C_GRID
from exp import exp_leadspec as ref
from exp.exp_sasc import reference_index
from exp.exp_sasc_report import _aggregate, _metrics, _summaries, KEY, METRICS, read, save
from layers.LeadSpecReliability import ReliabilityCalibration

OUT = ref.ROOT / "results/leadspec_reliability"
P = (.003, .01, .03, .1, .3)
METHODS = ("LeadSpec", "joint", "mean", "local", "level", "fixed")
GRID = [(m, c, r) for m in METHODS for c in (C_GRID if m in METHODS[:2] else [4.]) for r in P]


def label(m, c, r):
    return f"{m}_c{c:g}_r{r:g}"


def archived(m, c, r):
    if m == "fixed" and r == .03:
        return "fixed_band"
    if m != "LeadSpec":
        return None
    if r == .03:
        return "LeadSpec" if c == 4 else f"c{c:g}"
    if c == 4:
        return next(k for k,v in ref.RIDGE_GRID.items() if r == v)
    return None


def cache(x, q):
    result = {}
    for c in C_GRID:
        model = ReliabilityCalibration(c=c)
        slow = model.smooth(x, q)
        g = model.confidence(x, q, slow)
        result["LeadSpec",c] = (slow, 1.)
        result["joint",c] = (slow,g.unsqueeze(-1))
        if c == 4:
            one = torch.ones_like(g)
            result["local",c] = (slow,torch.stack([one,g],-1))
            result["level",c] = (slow,torch.stack([g,one],-1))
            result["fixed",c] = (model.smooth(x,q,True),1.)
    return result


def with_mean(features, average):
    features["mean",4.] = (features["joint",4.][0],average)
    return features


def design(inputs, x, s, b, q):
    end, gain = inputs
    z = ReliabilityCalibration.features(x,s,b,end) * gain
    return torch.cat((z,z/q[:,None]), -1).numpy()


def fit(ds, h, archive):
    q = torch.arange(1,h+1).float()
    folds = {seed:[] for seed in SEEDS}
    means = []
    for i,(begin,end) in enumerate(ref.FOLDS):
        x,s,y,mask,idx,_,scale,ck = ref.get_block(ds,h,i)
        if int(idx[0]) != begin or int(idx[-1])+h != end or end > 2100:
            raise ValueError("Calibration split mismatch")
        prepared = cache(x,q)
        mean = prepared["joint",4.][1].mean(0,keepdim=True)
        means.append(mean)
        with_mean(prepared,mean)
        for seed,state in zip(SEEDS,ck):
            if state["scale"] != scale:
                raise ValueError("Fold scale mismatch")
            prior = archive[ref.code(ds,h,seed)]["estimates"][i]
            b = state["pred"].double()
            coef = {}
            for (m,c), inp in prepared.items():
                penalties = [r for r in P if not archived(m,c,r)]
                if penalties:
                    A = design(inp,x,s,b,q)
                    fit_values = ref.six.fit_readouts(A,y,b.numpy(),mask,True,penalties)
                    coef.update({label(m,c,r):w.tolist() for r,w in zip(penalties,fit_values)})
                for r in P:
                    k = archived(m,c,r)
                    if k:
                        coef[label(m,c,r)] = prior[k]
            folds[seed].append(coef)
    jobs = {}
    for seed,parts in folds.items():
        weights = {k:np.mean([p[k] for p in parts],axis=0).tolist() for k in parts[0]}
        if set(weights) != {label(*t) for t in GRID}:
            raise ValueError("Grid incomplete")
        tag = ref.code(ds,h,seed)
        for triplet in GRID:
            old = archived(*triplet)
            if old:
                np.testing.assert_array_equal(weights[label(*triplet)],archive[tag]["weights"][old])
        jobs[tag] = dict(weights=weights,folds=parts)
    return jobs,torch.stack(means).mean(0)


def apply(A,b,w,scale):
    p = (np.maximum(0,b.numpy()+A @ np.asarray(w))*scale).astype("f")
    if not np.isfinite(p).all():
        raise ValueError("Invalid output")
    return p


def validate(ds,h,jobs,mean,previous):
    data = ref.backbone.dataset(ds,h)
    x,s,y,mask = ref.block(data,2100,2400,data.factor)
    *_, avg = ref.six.alignment(mask,h,h)
    truth = avg((y*data.factor).astype("f")).astype("f")
    q = torch.arange(1,h+1).float()
    prep = with_mean(cache(x,q),mean)
    for seed in SEEDS:
        net = ref.backbone.newnet("TQD").eval().requires_grad_(False)
        net.load_state_dict(ref.backbone.load((ds,h,seed))["tqd"])
        b = net(x,s,q)[0].double()
        weights = jobs[ref.code(ds,h,seed)]["weights"]
        for (m,c),inp in prep.items():
            A = design(inp,x,s,b,q)
            for r in P:
                k = label(m,c,r)
                old = archived(m,c,r)
                if old and m=="LeadSpec":
                    stats = previous.loc[(ds,h,seed,old),METRICS].to_dict()
                else:
                    pred = apply(A,b,weights[k],data.factor)
                    stats = ref.prior.vals(ref.prior.metrics(truth,avg(pred).astype("f")))
                yield dict(dataset=ds,horizon=h,seed=seed,variant=k,method=m,c=c,ridge=r,**stats)


def select(rows):
    if rows.duplicated(KEY+["variant"]).any() or len(rows)!=len(GRID)*len(SEEDS)*len(TASKS):
        raise ValueError("Validation coverage mismatch")
    scores = rows.groupby(["horizon","variant"])[["NRMSE","NMAE"]].mean()
    if not np.isfinite(scores.values).all():
        raise ValueError("Invalid validation scores")
    choices = {}
    for h in HORIZONS:
        choices[str(h)] = {}
        for protocol in ("default","ridge","grid"):
            selected = {}
            for method in (METHODS[:2] if protocol=="grid" else METHODS):
                cand = [t for t in GRID if t[0]==method and (protocol=="grid" or t[1]==4)
                        and (protocol!="default" or t[2]==.03)]
                best = min(cand,key=lambda t:scores.loc[(h,label(*t))].tolist())
                selected[method] = list(best)
            choices[str(h)][protocol] = selected
    return choices


def test(ds,h,jobs,mean,choice,index,out):
    q = torch.arange(1,h+1).float()
    x,s,y,mask,idx,nets,scale,_ = ref.get_block(ds,h,3)
    if not mask.all() or len(y)!=601-h:
        raise ValueError("Test coverage mismatch")
    truth = (y*scale).astype("f")
    prep = with_mean(cache(x,q),mean)
    requests = {tuple(t) for choices in choice.values() for t in choices.values()}
    for seed,net in zip(SEEDS,nets):
        tag = ref.code(ds,h,seed)
        b = net(x,s,q)[0].double()
        saved = dict(indices=idx.numpy(),truth=truth)
        w = jobs[tag]["weights"]
        with np.load(index[tag],allow_pickle=False) as old:
            for key in saved:
                np.testing.assert_array_equal(saved[key],old[key])
            np.testing.assert_array_equal((b.numpy()*scale).astype("f"),old["TQD"])
            pred = {"TQD":old["TQD"]}
            for m,c,r in sorted(requests):
                k = label(m,c,r)
                original = archived(m,c,r)
                if original:
                    pred[k] = old[original]
                    continue
                A = design(prep[m,c],x,s,b,q)
                p = apply(A,b,w[k],scale)
                if m in ("joint","LeadSpec"):
                    layer = (ReliabilityCalibration if m=="joint" else ref.LeadSpecCalibration)(c=c)
                    layer.coef.copy_(torch.as_tensor(w[k],dtype=torch.double).reshape(2,2))
                    live = (layer(x,s,b,q).numpy()*scale).astype("f")
                    np.testing.assert_array_equal(p,live)
                pred[k] = saved[k] = p
            for protocol,methods in choice.items():
                for m,(k,c,r) in {**methods,"TQD":("TQD",None,None)}.items():
                    p = pred[label(k,c,r) if m!="TQD" else "TQD"]
                    agg = ref.prior.score(ds,truth,p)
                    np.testing.assert_allclose(agg,_metrics(_aggregate(truth),_aggregate(p)),rtol=0,atol=1e-11)
                    for cond,stats in (("aggregated",agg),("direct",_metrics(truth,p)),
                                       ("lead1",_metrics(truth[:,0],p[:,0])),
                                       ("remaining",_metrics(truth[:,1:],p[:,1:]))):
                        yield dict(dataset=ds,horizon=h,seed=seed,protocol=protocol,variant=m,c=c,ridge=r,
                                   condition=cond,**ref.prior.vals(stats))
        np.savez_compressed(out/"windows"/(tag+".npz"),**saved)


def report(out):
    df = read(out,"scores")
    summary, paired = [], []
    for protocol,tab in df.groupby("protocol"):
        params = tab[["horizon","variant","c","ridge"]].drop_duplicates()
        rows = pd.DataFrame(_summaries(tab)).merge(params,on=["horizon","variant"],validate="many_to_one")
        summary.append(rows.assign(protocol=protocol))
        for (h,cond),block in tab.groupby(["horizon","condition"]):
            for ds,sub in [*block.groupby("dataset"),("mean",block)]:
                groups = {name:a.set_index(KEY).sort_index()[METRICS[:2]] for name,a in sub.groupby("variant")}
                default = df[(df.protocol=="default") & (df.horizon==h) & (df.condition==cond)
                             & (df.variant=="LeadSpec")]
                if ds!="mean":
                    default = default[default.dataset==ds]
                groups["original"] = default.set_index(KEY).sort_index()[METRICS[:2]]
                for name in ("joint","LeadSpec"):
                    scores = groups[name]
                    for refname,values in groups.items():
                        if name==refname:
                            continue
                        if not scores.index.equals(values.index) or len(scores)!=(20 if ds=="mean" else 10):
                            raise ValueError("Unpaired scores")
                        lower = scores < values
                        paired.append(dict(protocol=protocol,horizon=h,condition=cond,dataset=ds,variant=name,
                                           reference=refname,pairs=len(values),both=int(lower.all(axis=1).sum()),
                                           **(100*(1-scores.mean()/values.mean())).add_suffix("_drop_pct").to_dict()))
    table = pd.concat(summary,ignore_index=True)
    save(out,"summary",table)
    save(out,"paired",pd.DataFrame(paired))
    main = table.query("dataset=='mean' and condition=='aggregated'")
    save(out,"main",main)
    print(main[["horizon","protocol","variant","c","ridge","NMAE","NRMSE"]].to_string(index=False))


@torch.no_grad()
def run(out):
    torch.set_num_threads(1)
    if out.exists() or ARCHIVE.resolve() in out.parents:
        raise FileExistsError("New output directory required")
    index = reference_index()
    archive = json.loads((ARCHIVE/"fit.json").read_text())["jobs"]
    previous = read(ARCHIVE,"validation_per_seed").set_index(KEY+["variant"])
    (out/"windows").mkdir(parents=True)
    ref.write_json(out/"plan.json",dict(tasks=TASKS,seeds=SEEDS,folds=ref.FOLDS,grid=GRID,
            default=vars(DEFAULTS),primary="joint vs LeadSpec at c=4, ridge=.03",
            secondary="c=4 ridge sweep for all. Additional equal 5x5 grid for joint and LeadSpec.",
            selection="Per H, minimize validation NRMSE across all paired datasets and seeds. Tie break NMAE.",
            sources={f:ref.sign(ref.ROOT/f) for f in ("layers/LeadSpecReliability.py","exp/exp_leadspec_reliability.py")}))
    jobs, means, val, scores = {}, {}, [], []
    for ds,h in TASKS:
        fit_jobs,mean = fit(ds,h,archive)
        jobs.update(fit_jobs)
        means[ds,h] = mean
        val.extend(validate(ds,h,jobs,mean,previous))
        print("Validated",ds,h,len(SEEDS),flush=True)
    ref.write_json(out/"fit.json",dict(jobs=jobs,means={f"{ds}_H{h}":v.tolist() for (ds,h),v in means.items()}))
    save(out,"validation",pd.DataFrame(val))
    choices = select(read(out,"validation"))
    ref.write_json(out/"selection.json",choices)
    print("Frozen validation choices",choices,flush=True)
    for ds,h in TASKS:
        scores.extend(test(ds,h,jobs,means[ds,h],choices[str(h)],index,out))
    save(out,"scores",pd.DataFrame(scores))
    report(out)
    assert reference_index()==index
    ref.write_json(out/"verified.json",dict(jobs=len(jobs),rows=len(scores),matched_tqd=True,
            files={p.name:ref.sign(p) for p in out.iterdir() if p.is_file()},
            windows={p.name:ref.sign(p) for p in (out/"windows").glob("*.npz")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out.resolve())
