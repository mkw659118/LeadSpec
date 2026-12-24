"""Reload study models and score direct windows, matched controls and block outages."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from configs.LeadSpecConfig import TASKS, SEEDS
from configs.SASCConfig import ARCHIVE, STUDY_DIR as SASC_DIR
from exp import exp_leadspec as ref
from exp.exp_sasc_report import _aggregate, _metrics, _summaries, KEY, METRICS, save
from exp.exp_spectral_study import load, key
from exp.exp_spectral_report import verify, OLD_FIXED, archived_c
from modules.EndpointResponse import EndpointForecast
from modules.SpectralAlternatives import SpectralAlternative


def rows(ds, h, seed, protocol, condition, truth, arrays):
    if condition != "direct":
        truth = _aggregate(truth)
    for name, arr in arrays.items():
        p = _aggregate(arr) if condition != "direct" else arr
        metrics = _metrics(truth,p)
        if not np.isfinite(metrics).all():
            raise ValueError("Invalid scores")
        yield dict(dataset=ds,horizon=h,seed=seed,protocol=protocol,condition=condition,
                   variant=name,**dict(zip(METRICS,metrics)))


@torch.no_grad()
def run(folder):
    torch.set_num_threads(1)
    out = Path(folder).resolve()
    sub = out/"mechanism"
    verify(out)
    sub_info = load(sub,"verified")
    for name, digest in sub_info["files"].items():
        if ref.sign(sub/name) != digest:
            raise ValueError("Changed mechanism file: "+name)
    for name, digest in sub_info["sources"].items():
        if ref.sign(ref.ROOT/name) != digest:
            raise ValueError("Changed mechanism source: "+name)
    chosen, jobs = load(sub,"selection"), load(sub,"fit")
    law = chosen["extension"]
    records, checks = [], 0
    for ds,h in TASKS:
        opt = chosen["c"][str(h)]
        lead_c, sasc_c = archived_c(ARCHIVE,"LeadSpec",h), archived_c(SASC_DIR,"SASC",h)
        x, seen, _, _, origins, _, scale, _ = ref.get_block(ds,h,3)
        q = torch.arange(1,h+1).float()
        for seed in SEEDS:
            tag = ref.code(ds,h,seed)
            path = Path("windows")/(tag+".npz")
            if (ref.sign(sub/path) != sub_info["windows"][tag]
                    or ref.sign(SASC_DIR/path) != load(SASC_DIR,"verified")["windows"][tag]):
                raise ValueError("Unverified predictions")
            ck = torch.load(out/"checkpoints"/(tag+".pt"),map_location="cpu",weights_only=True)
            if (ck["dataset"],ck["horizon"],ck["seed"],ck["scale"]) != (ds,h,seed,scale):
                raise ValueError("Checkpoint mismatch")
            xx, ss = ref.six.missing(x,seen,origins,"block",seed)
            with np.load(ARCHIVE/path) as old, np.load(SASC_DIR/path) as prev, \
                    np.load(out/path) as phase1, np.load(sub/path) as phase2:
                truth = old["truth"]
                for refset in (prev,phase1,phase2):
                    np.testing.assert_array_equal(truth,refset["truth"])
                for label, weights in ck["weights"].items():
                    k,c = label.rsplit("_c",1)
                    model = SpectralAlternative.from_checkpoint(ck,k,float(c))
                    np.testing.assert_array_equal((model(x,seen,q).numpy()*scale).astype("f"),phase1[label])
                    checks += 1
                block = {k:old["block_"+k] for k in ("TQD","LeadSpec","fixed_band")}
                block.update(SASC=prev["block_SASC"],leave_last=phase1["block_leave_last_c4"])
                for label in chosen["test"][str(h)]:
                    k,c = label.rsplit("_c",1)
                    model = EndpointForecast.from_study(ck,jobs[tag],k,float(c))
                    np.testing.assert_array_equal((model(x,seen,q).numpy()*scale).astype("f"),phase2[label])
                    checks += 1
                    if float(c)==4:
                        pred, base = model(xx,ss,q,return_base=True)
                        np.testing.assert_array_equal((base.numpy()*scale).astype("f"),old["block_TQD"])
                        block[k] = (pred.numpy()*scale).astype("f")
                        test = ref.prior.score(ds,truth,block[k])
                        np.testing.assert_allclose(test,_metrics(_aggregate(truth),_aggregate(block[k])),
                                                   rtol=0,atol=1e-11)
                records.extend(rows(ds,h,seed,"default","block",truth,block))
                for protocol in ("default","selected"):
                    tuned = protocol=="selected"
                    names = {"TQD":old["TQD"],
                             "LeadSpec":old[f"c{lead_c:g}" if tuned and lead_c!=4 else "LeadSpec"],
                             "SASC":prev[f"c{sasc_c:g}" if tuned and sasc_c!=4 else "SASC"]}
                    if not tuned:
                        names["fixed_band"] = old["fixed_band"]
                    for k in ("leave_last","fixed_loo",law):
                        source = phase1 if k=="leave_last" else phase2
                        names[k] = source[key(k,opt[k] if tuned else 4)]
                    for cond in ("clean","direct"):
                        records.extend(rows(ds,h,seed,protocol,cond,truth,names))
    raw = pd.DataFrame(records)
    save(out,"diagnostics_per_seed",raw)
    summary, wins = [], []
    for protocol, group in raw.groupby("protocol"):
        summary.append(pd.DataFrame(_summaries(group)).assign(protocol=protocol))
        for (h,cond), part in group.groupby(["horizon","condition"]):
            by_variant = {k:g.set_index(KEY).sort_index()[METRICS[:2]] for k,g in part.groupby("variant")}
            new = by_variant[law]
            for refs in (["TQD","LeadSpec","fixed_loo"],["TQD","LeadSpec","fixed_band"],
                         ["TQD","LeadSpec","fixed_loo","SASC"],["TQD","LeadSpec","fixed_band","SASC"]):
                if not set(refs).issubset(by_variant):
                    continue
                both = np.logical_and.reduce([(new<by_variant[name]).all(axis=1) for name in refs])
                wins.append(dict(horizon=h,protocol=protocol,condition=cond,variant=law,
                                 controls=" + ".join(refs),both=int(both.sum()),pairs=len(both)))
    rounded = [dict(dataset="mean",horizon=h,condition="clean",protocol="selected",variant="fixed_band",
                    NMAE=a,NRMSE=b,COS=d) for h,(_,a,b,d) in OLD_FIXED.items()]
    full = pd.concat(summary+[pd.DataFrame(rounded)],ignore_index=True)
    save(out,"diagnostics",full)
    save(out,"joint_wins",pd.DataFrame(wins))
    table = full.query("condition=='clean' and dataset=='mean'")
    save(out,"comparison",table)
    status = dict(replayed_predictions=checks, checkpoint_files=len(jobs), scores=len(raw),
                  files={f:ref.sign(out/(f+".csv")) for f in
                         ("comparison","diagnostics","diagnostics_per_seed","joint_wins")})
    ref.write_json(out/"diagnostics.json",status)
    print("Matched stored predictions",checks)
    print(table[["protocol","horizon","variant","NMAE","NRMSE","COS"]].to_string(index=False))
