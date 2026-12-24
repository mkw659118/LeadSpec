"""Summarize the two cohorts separately. The selection file is never rewritten here."""
from collections import defaultdict

import numpy as np

from exp.exp_lead_search import write, fixed_names, LENGTHS
from exp.exp_lasc_leads_report import boot_indices
from layers.LeadSpectrum import FAMILIES, CANDIDATES

METRICS = ("NMAE","NRMSE")


def augment(item,lock):
    scores = dict(item["test"])
    ds = item["task"][0]
    for k in FAMILIES:
        if set(fixed_names(k)).issubset(scores):
            scores[k+"_fixed"] = scores[lock["matched_fixed"][k]]
            scores[k+"_network"] = scores[lock["network_fixed"][ds][k]]
    return scores


def tidy(rows, lock, cohort):
    out = []
    for item in rows:
        ds,col,_,_,_,seed = item["task"]
        for name,vals in augment(item,lock).items():
            for h,(e,r) in zip(LENGTHS,vals):
                out.append(dict(cohort=cohort,ds=ds,col=col,seed=seed,h=h,model=name,NMAE=e,NRMSE=r))
    return out


def path_scores(subset):
    groups = defaultdict(list)
    for row in subset:
        groups[row["ds"],row["col"],row["model"]].append((row["NMAE"],row["NRMSE"]))
    keys = sorted({k[:2] for k in groups})
    names = sorted({k[2] for k in groups})
    assert len({len(v) for v in groups.values()})==1
    return keys,{k:np.stack([np.mean(groups[(*p,k)],0) for p in keys]) for k in names}


def intervals(meta, old, new, samples, ref, cand):
    diff = old - new
    # Bootstrap the paired mean, not individual forecast cells, seeds or lengths.
    lo,hi = np.quantile(np.einsum("ij,jk->ik",samples,diff),[.025,.975],axis=0)
    for j,label in enumerate(METRICS):
        yield dict(**meta,candidate=cand,reference=ref,metric=label,candidate_value=new[:,j].mean(),
                   reference_value=old[:,j].mean(),gain=diff[:,j].mean(),
                   relative_pct=100*diff[:,j].mean()/old[:,j].mean() if ref!="gain_without_d" else "",
                   better=int((diff[:,j]>0).sum()),n=len(diff),ci_low=lo[j],ci_high=hi[j])


def export(dev,new,lock):
    from exp.exp_lead_controls import merge_and_curve
    merge_and_curve(dev,new)
    raw,averages,paths,paired,interactions = [],[],[],[],[]
    shortlist=list(dict.fromkeys((lock["primary"],lock["nmae_only"])))
    for cohort,records in (("original",dev),("extra",new)):
        scores=tidy(records,lock,cohort)
        raw.extend(scores)
        for ds in ("all","abilene","geant"):
            for h in ("all",*LENGTHS):
                rows=[r for r in scores if ds in ("all",r["ds"]) and h in ("all",r["h"])]
                keys,v=path_scores(rows)
                meta=dict(cohort=cohort,ds=ds,h=h)
                assert len(keys)==(20 if ds=="all" else 10)
                idx=boot_indices(keys)
                weights=np.stack([(idx==j).mean(1) for j in range(len(keys))],1)
                for tag,m in v.items():
                    averages.append(dict(**meta,model=tag,NMAE=m[:,0].mean(),NRMSE=m[:,1].mean()))
                    if ds=="all":
                        for (net,col),a in zip(keys,m):
                            paths.append(dict(cohort=cohort,ds=net,col=col,h=h,model=tag,NMAE=a[0],NRMSE=a[1]))
                for tag in (*FAMILIES,"time4","time6"):
                    refs=list(dict.fromkeys(("base","lasc6","lasc6_fixed","lasc6_network","time6",
                                              tag+"_fixed",tag+"_network")))
                    if tag in shortlist:
                        refs+=fixed_names(tag)
                    for ref in refs:
                        if ref not in v or ref==tag:
                            continue
                        paired.extend(intervals(meta,v[ref],v[tag],weights,ref,tag))
                # Same fixed frequency constant in both branches of the factorial comparison.
                for c in (1,5,10,20):
                    w=v["lasc6_f"+str(c)]-v["lasc6"]
                    u=v["split4_f"+str(c)]-v["split4"]
                    for entry in intervals(meta,u,w,weights,"gain_without_d","gain_with_d"):
                        interactions.append(dict(**meta,fixed=c,metric=entry["metric"],
                              with_d=entry["candidate_value"],without_d=entry["reference_value"],
                              change_when_removed=entry["gain"],ci_low=entry["ci_low"],ci_high=entry["ci_high"]))
                if ds==h=="all":
                    for tag in ("base","lasc6","lasc6_fixed","split4","split4_fixed",*CANDIDATES):
                        print(cohort,tag,np.round(v[tag].mean(0),9))
    write("scores",raw)
    write("summary",averages)
    write("per_path",paths)
    write("paired",paired)
    write("interaction",interactions)
