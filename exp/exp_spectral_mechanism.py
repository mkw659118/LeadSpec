"""Secondary ablation. Do not rerun the five original filters or the original baselines."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from configs.LeadSpecConfig import DEFAULTS, TASKS, HORIZONS, SEEDS
from configs.SASCConfig import ARCHIVE, C_GRID
from exp import exp_leadspec as ref
from exp.exp_sasc_report import KEY, METRICS, _aggregate, _metrics, read, save
from exp.exp_spectral_report import verify
from exp.exp_spectral_study import key, load, checked_archive
from layers.EndpointResponse import EndpointResponse, LAWS

GRID = {key(law, c): (law, c) for law, c in product(LAWS, C_GRID)}


def filters(x, q, keys):
    return {k: EndpointResponse(*GRID[k]).smooth(x, q) for k in keys}


def design(x, seen, base, endpoint, q):
    z = EndpointResponse.features(x, seen, base, endpoint)
    return torch.cat((z, z/q[:, None]), dim=2).numpy()


def calibrate(ds, h):
    folds = {s: [] for s in SEEDS}
    q = torch.arange(1, h+1).float()
    for i, (a, b) in enumerate(ref.FOLDS):
        x, seen, y, valid, idx, _, scale, saved = ref.get_block(ds, h, i)
        if int(idx[0]) != a or int(idx[-1])+h != b or b > 2100:
            raise ValueError("Invalid forward fold")
        endpoints = filters(x, q, GRID)
        for s, ck in zip(SEEDS, saved):
            if ck["scale"] != scale:
                raise ValueError("Wrong normalization")
            base = ck["pred"].double()
            fold = {}
            for name, end in endpoints.items():
                z = design(x, seen, base, end, q)
                w, = ref.six.fit_readouts(z, y, base.numpy(), valid, True, (DEFAULTS.ridge,))
                fold[name] = w.tolist()
            folds[s].append(fold)
    return {ref.code(ds,h,s): dict(folds=f, weights={
        k: np.mean([u[k] for u in f], axis=0).tolist() for k in GRID}) for s,f in folds.items()}


def validation_rows(ds, h, jobs):
    data = ref.backbone.dataset(ds,h)
    x, seen, y, mask = ref.block(data,2100,2400,data.factor)
    *_, avg = ref.six.alignment(mask,h,h)
    truth = avg((y*data.factor).astype("f")).astype("f")
    q = torch.arange(1,h+1).float()
    ends = filters(x,q,GRID)
    for s in SEEDS:
        net = ref.backbone.newnet("TQD").eval().requires_grad_(False)
        net.load_state_dict(ref.backbone.load((ds,h,s))["tqd"])
        base = net(x,seen,q)[0].double()
        for name, end in ends.items():
            w = jobs[ref.code(ds,h,s)]["weights"][name]
            p = np.maximum(0.,base.numpy()+design(x,seen,base,end,q) @ w)
            a = avg((p*data.factor).astype("f")).astype("f")
            yield dict(dataset=ds,horizon=h,seed=s,variant=name,**ref.prior.vals(ref.prior.metrics(truth,a)))


def choose(rows, previous):
    tab = pd.DataFrame(rows)
    if len(tab) != len(TASKS)*len(SEEDS)*len(GRID) or tab.duplicated(KEY+["variant"]).any():
        raise ValueError("Incomplete validation")
    means = tab.groupby(["horizon","variant"])[["NRMSE","NMAE"]].mean()
    pooled = {k: np.mean([means.loc[(h,key(k,4))].values for h in HORIZONS],axis=0).tolist()
              for k in LAWS if k != "fixed_loo"}
    winner = min(pooled, key=pooled.get)
    picks, labels = {}, {}
    for h in HORIZONS:
        choices = {k:min(C_GRID, key=lambda c: means.loc[(h,key(k,c))].tolist())
                   for k in ("fixed_loo",winner)}
        choices["leave_last"] = previous["c"][str(h)]["leave_last"]
        picks[str(h)] = choices
        labels[str(h)] = sorted({key(k,c) for k in ("fixed_loo", winner) for c in (4, choices[k])}
                                | {key("fixed_loo", choices["leave_last"])})
    return dict(extension=winner, validation_NRMSE_NMAE=pooled, c=picks, test=labels)


def evaluate(ds, h, jobs, selection, archive, dest):
    names = selection["test"][str(h)]
    x, seen, y, mask, idx, nets, scale, _ = ref.get_block(ds,h,DEFAULTS.folds)
    truth = (y*scale).astype("f")
    q = torch.arange(1,h+1).float()
    for seed, net in zip(SEEDS, nets):
        tag = ref.code(ds,h,seed)
        with np.load(archive[tag], allow_pickle=False) as old:
            np.testing.assert_array_equal(truth, old["truth"])
            np.testing.assert_array_equal(idx.numpy(), old["indices"])
            base = net(x,seen,q)[0].double()
            np.testing.assert_array_equal((base.numpy()*scale).astype("f"), old["TQD"])
        keep = dict(truth=truth,indices=idx.numpy())
        for name in names:
            layer = EndpointResponse(*GRID[name])
            w = jobs[tag]["weights"][name]
            layer.coef.copy_(torch.tensor(w, dtype=torch.float64).reshape(2,2))
            p = (layer(x,seen,base,q).numpy()*scale).astype("f")
            if not np.isfinite(p).all() or p.min() < 0:
                raise ValueError("Invalid output")
            keep[name] = p
            yield dict(dataset=ds,horizon=h,seed=seed,variant=name,
                       **ref.prior.vals(ref.prior.score(ds, truth, p)))
        np.savez_compressed(dest/"windows"/(tag+".npz"),**keep)


def verify_and_summarize(out, dest):
    selection = load(dest,"selection")
    if selection != choose(read(dest,"validation_per_seed").to_dict("records"), load(out,"selection")):
        raise ValueError("Selection mismatch")
    prior = read(out,"per_seed").query("condition == 'clean'")
    old = read(ARCHIVE,"per_seed").query("condition == 'clean'")
    new = read(dest,"per_seed")
    scores = new.set_index(KEY+["variant"])[METRICS]
    errors, hashes = [], {}
    for (ds,h),s in product(TASKS,SEEDS):
        tag = ref.code(ds,h,s)
        f = dest/"windows"/(tag+".npz")
        hashes[tag] = ref.sign(f)
        with np.load(f,allow_pickle=False) as z, np.load(out/"windows"/(tag+".npz"),allow_pickle=False) as prev:
            for k in ("truth","indices"):
                np.testing.assert_array_equal(z[k], prev[k])
            for k in selection["test"][str(h)]:
                errors.extend(abs(_metrics(_aggregate(z["truth"]), _aggregate(z[k]))-scores.loc[(ds,h,s,k)].values))
    if len(errors)!=len(new)*3 or not np.isfinite(errors).all() or max(errors)>1e-11:
        raise ValueError("Independent score mismatch")
    status = dict(status="pass", jobs=len(hashes), scores=len(errors), max_error=float(max(errors)),
                  windows=hashes, sources={name:ref.sign(ref.ROOT/name) for name in
                    ("exp/exp_spectral_mechanism.py","layers/EndpointResponse.py")},
                  files={f:ref.sign(dest/f) for f in ("fit.json","per_seed.csv","validation_per_seed.csv",
                                                       "selection.json","plan.json")})
    if (dest/"verified.json").exists():
        if status != load(dest,"verified"):
            raise ValueError("Mechanism study has changed")
    else:
        ref.write_json(dest/"verified.json",status)
    tables, pairs = [], []
    for h in HORIZONS:
        choice = selection["c"][str(h)]
        for strategy in ("default","selected"):
            c = {k:(4 if strategy=="default" else v) for k,v in choice.items()}
            specs = {k:(prior if k=="leave_last" else new, key(k,v)) for k,v in c.items()}
            specs["fixed_same_c"] = (new,key("fixed_loo",c["leave_last"]))
            specs["LeadSpec"] = (old,"LeadSpec" if c["leave_last"]==4 else f"c{c['leave_last']:g}")
            for name in ("TQD","fixed_band"):
                specs[name] = (old,name)
            group = {k:df[(df.horizon==h)&(df.variant==v)].set_index(KEY).sort_index()[METRICS]
                     for k,(df,v) in specs.items()}
            for ds in ("abilene","geant","mean"):
                block = {k:(f if ds=="mean" else f.xs(ds,level="dataset")) for k,f in group.items()}
                meta = dict(protocol=strategy,horizon=h,dataset=ds)
                for name, obs in block.items():
                    tables.append(dict(**meta,variant=name,source=specs[name][1],**obs.mean().to_dict()))
                for k in ("leave_last",selection["extension"]):
                    for label, control in block.items():
                        if k==label:
                            continue
                        cur = block[k]
                        if not cur.index.equals(control.index) or len(cur)!=(20 if ds=="mean" else 10):
                            raise ValueError("Unpaired scores")
                        w = (cur[METRICS[:2]] < control[METRICS[:2]]).all(axis=1)
                        pairs.append(dict(**meta,variant=k,reference=label,pairs=len(cur),both=int(w.sum()),
                                          **(100*(1-cur.mean()[:2]/control.mean()[:2])).add_suffix("_drop_pct").to_dict()))
    table = pd.DataFrame(tables)
    save(dest,"summary",table)
    save(dest,"paired",pd.DataFrame(pairs))
    print("Mechanism scores verified",len(errors),max(errors))
    print(table[table.dataset=="mean"].to_string(index=False))


@torch.no_grad()
def run(folder):
    torch.set_num_threads(1)
    out = Path(folder).resolve()
    dest = out/"mechanism"
    verify(out)
    if (dest/"verified.json").exists():
        return verify_and_summarize(out,dest)
    if dest.exists():
        raise FileExistsError("Incomplete results. Existing files protected.")
    index = checked_archive()
    (dest/"windows").mkdir(parents=True)
    ref.write_json(dest/"plan.json",dict(laws=LAWS, c_grid=C_GRID, parent=ref.sign(out/"verified.json"),
                   purpose="Post-hoc matched fixed ablation plus exploratory damping",
                   selection="Test fixed_loo and one new law minimizing pooled c=4 validation NRMSE. "
                             "Tune each c by validation for each H. Also match leave_last c in fixed_loo."))
    jobs, val, scores = {}, [], []
    for ds,h in TASKS:
        jobs.update(calibrate(ds,h))
        val.extend(validation_rows(ds,h,jobs))
        print("Mechanism validated",ds,h,flush=True)
    ref.write_json(dest/"fit.json",jobs)
    ref.prior.save(dest/"validation_per_seed.csv",val)
    selection = choose(val,load(out,"selection"))
    ref.write_json(dest/"selection.json",selection)
    print("Locked on validation",selection,flush=True)
    for ds,h in TASKS:
        scores.extend(evaluate(ds,h,jobs,selection,index,dest))
    ref.prior.save(dest/"per_seed.csv",scores)
    verify_and_summarize(out,dest)
