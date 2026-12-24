"""Follow-up: lock both controls to the validation choice of unmodified LeadSpec.
Reuse all previously estimated coefficients. Fit only missing matched ablations.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from exp import exp_leadspec as ref
from exp.exp_leadspec_reliability import OUT, archived, apply, design, label, select
from exp.exp_sasc import reference_index
from exp.exp_sasc_report import _aggregate, _metrics, _summaries, KEY, METRICS, read, save
from layers.LeadSpecLevel import LevelCalibration


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def inputs(x,q,c):
    layer = LevelCalibration(c=c)
    end = layer.smooth(x,q)
    g = layer.confidence(x,q,end)
    return {"level":(end,torch.stack([g,torch.ones_like(g)],dim=-1)),
            "fixed":(layer.smooth(x,q,True),1.)}


def fit_missing(ds,h,c,r,prior):
    q = torch.arange(1,h+1).float()
    tasks = {s:ref.code(ds,h,s) for s in ref.SEEDS}
    missing = [m for m in ("level","fixed") if label(m,c,r) not in prior[tasks[ref.SEEDS[0]]]["weights"]]
    result = {tag:{m:prior[tag]["weights"][label(m,c,r)] for m in ("LeadSpec","level","fixed")
                   if m not in missing} for tag in tasks.values()}
    if missing:
        parts = {tag:{m:[] for m in missing} for tag in tasks.values()}
        for i,(begin,end) in enumerate(ref.FOLDS):
            x,s,y,mask,idx,_,scale,ck = ref.get_block(ds,h,i)
            if int(idx[0])!=begin or int(idx[-1])+h!=end or end>2100:
                raise ValueError("Fold mismatch")
            prep = inputs(x,q,c)
            for seed,state in zip(ref.SEEDS,ck):
                if state["scale"]!=scale:
                    raise ValueError("Normalization mismatch")
                b = state["pred"].double()
                for m in missing:
                    A = design(prep[m],x,s,b,q)
                    w, = ref.six.fit_readouts(A,y,b.numpy(),mask,True,(r,))
                    parts[tasks[seed]][m].append(w)
        for tag in parts:
            for m in missing:
                result[tag][m] = np.mean(parts[tag][m],axis=0).tolist()
    return result


@torch.no_grad()
def run(folder=OUT):
    torch.set_num_threads(1)
    folder = Path(folder)
    out = folder/"matched"
    if out.exists():
        raise FileExistsError("Matched results already exist")
    index = reference_index()
    verified = load(folder/"verified.json")
    for k,digest in verified["files"].items():
        if ref.sign(folder/k)!=digest:
            raise ValueError("Source result changed: "+k)
    prior = load(folder/"fit.json")["jobs"]
    selected = select(read(folder,"validation"))
    if selected!=load(folder/"selection.json"):
        raise ValueError("Selection mismatch")
    choices = {h:v["grid"]["LeadSpec"][1:] for h,v in selected.items()}
    (out/"windows").mkdir(parents=True)
    ref.write_json(out/"matched.json",dict(parameters=choices,source="Original LeadSpec validation grid",
                  sources={f:ref.sign(ref.ROOT/f) for f in ("layers/LeadSpecLevel.py","exp/exp_leadspec_matched.py")}))
    records,jobs = [],{}
    for ds,h in ref.TASKS:
        c,r = choices[str(h)]
        jobs.update(fit_missing(ds,h,c,r,prior))
        x,s,y,mask,idx,nets,scale,_ = ref.get_block(ds,h,3)
        q = torch.arange(1,h+1).float()
        prep = inputs(x,q,c)
        truth = (y*scale).astype("f")
        for seed,net in zip(ref.SEEDS,nets):
            tag = ref.code(ds,h,seed)
            w = jobs[tag]
            b = net(x,s,q)[0].double()
            path = folder/"windows"/(tag+".npz")
            if ref.sign(path)!=verified["windows"][path.name]:
                raise ValueError("Changed window archive")
            with np.load(index[tag]) as old, np.load(path) as prev:
                np.testing.assert_array_equal(truth,old["truth"])
                np.testing.assert_array_equal(idx.numpy(),old["indices"])
                np.testing.assert_array_equal((b.numpy()*scale).astype("f"),old["TQD"])
                key = archived("LeadSpec",c,r)
                pred = dict(TQD=old["TQD"],original=old["LeadSpec"],
                            LeadSpec=old[key] if key else prev[label("LeadSpec",c,r)])
                extra = {}
                for m in ("level","fixed"):
                    name = label(m,c,r)
                    if name in prev.files:
                        pred[m] = prev[name]
                    else:
                        pred[m] = extra[m] = apply(design(prep[m],x,s,b,q),b,w[m],scale)
                layer = LevelCalibration(c=c)
                layer.coef.copy_(torch.as_tensor(w["level"],dtype=torch.double).view(2,2))
                np.testing.assert_array_equal(pred["level"],(layer(x,s,b,q).numpy()*scale).astype("f"))
                if extra:
                    np.savez_compressed(out/"windows"/(tag+".npz"),truth=truth,indices=idx.numpy(),**extra)
                for name,p in pred.items():
                    stat = _metrics(_aggregate(truth),_aggregate(p))
                    np.testing.assert_allclose(stat,ref.prior.score(ds,truth,p),rtol=0,atol=1e-11)
                    for cond,values in (("aggregated",stat),("direct",_metrics(truth,p)),
                                        ("lead1",_metrics(truth[:,0],p[:,0]))):
                        records.append(dict(dataset=ds,horizon=h,seed=seed,condition=cond,variant=name,
                                            **ref.prior.vals(values)))
    ref.write_json(out/"weights.json",jobs)
    df = pd.DataFrame(records)
    save(out,"per_seed",df)
    summary = pd.DataFrame(_summaries(df))
    save(out,"summary",summary)
    comparisons = []
    for (h,cond),group in df.groupby(["horizon","condition"]):
        for ds,rows in [*group.groupby("dataset"),("mean",group)]:
            scores = {k:g.set_index(KEY).sort_index()[METRICS[:2]] for k,g in rows.groupby("variant")}
            for m in ("LeadSpec","level"):
                for name,base in scores.items():
                    if name==m:
                        continue
                    cur = scores[m]
                    if not base.index.equals(cur.index) or len(cur)!=(20 if ds=="mean" else 10):
                        raise ValueError("Unpaired output")
                    both = (cur<base).all(axis=1)
                    comparisons.append(dict(horizon=h,condition=cond,dataset=ds,variant=m,reference=name,
                                            pairs=len(cur),both=int(both.sum()),
                                            **(100*(1-cur.mean()/base.mean())).add_suffix("_drop_pct").to_dict()))
    save(out,"paired",pd.DataFrame(comparisons))
    ref.write_json(out/"verified.json",dict(checked_jobs=len(jobs),checked_metrics=len(jobs)*5*3,
                   digests={str(p.relative_to(out)):ref.sign(p) for p in out.rglob("*") if p.is_file()}))
    print(summary.query("dataset=='mean'")[["horizon","condition","variant","NMAE","NRMSE"]].to_string(index=False))


if __name__ == "__main__":
    run()
