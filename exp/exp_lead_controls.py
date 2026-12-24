"""Complete fixed controls in replication; evaluate lead curves at shared target times."""
import json
from pathlib import Path
import numpy as np
import torch

from exp.exp_lasc_leads import Q, eval_split, per_lead, fit, signature, corrected
from exp.exp_lasc_supplement import stream, newnet
from exp.exp_lasc_measure import split
from exp.exp_lead_paths import models, model_path
from exp.exp_lead_search import ALL, OUT, save, file_for, LOCK, evaluate, phi, write
from layers.LeadSpectrum import LeadSpectrum


def read_trial(task,stage):
    return json.loads(file_for(task,stage).read_text(encoding="utf8"))


@torch.no_grad()
def complete(data, i, n):
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    (OUT/"lead-match").mkdir(exist_ok=True)
    for new in (True,False):
        for j, task in enumerate(models(data,new)[i::n],1):
            p = file_for(task, "lead-match")
            if p.exists():
                continue
            ds,col,length,pct,name,seed = task
            checkpoint = model_path(task,new)
            cached = read_trial(task, "lead-confirm" if new else "lead-eval")
            assert signature(checkpoint)==cached["checkpoint"] and cached["source"] in lock["dev_sources"]
            coefs = cached["coef"] if new else read_trial(task,"lead-dev")["coef"]
            state = torch.load(checkpoint, map_location="cpu",weights_only=True)
            assert tuple(state["task"])==task
            net = newnet(name).eval()
            net.load_state_dict(state["state"])
            w = stream(ds,col,length,pct)
            remaining = sorted(set(ALL)-set(cached["test"]))
            assert len(remaining)==(32 if new else 0)
            if remaining:
                tr=split(w,net,"train")
                train_layer=LeadSpectrum(tr["x"],tr["b"])
            te=eval_split(w,net,"test")
            layer=LeadSpectrum(te["x"],te["b"])
            extra,beta={},{}
            for tag in remaining:
                z,_=fit(tr, phi(tr,train_layer,tag),Q)
                beta[tag]=z.tolist()
                extra[tag]=evaluate(te,layer,tag,z)
            lead={}
            primary=lock["primary"]
            for tag in ("base","lasc6",lock["matched_fixed"]["lasc6"],primary,lock["matched_fixed"][primary]):
                pred = (te["b"] if tag=="base" else
                        corrected(te,phi(te,layer,tag),np.asarray(coefs[tag])))
                lead[tag]=per_lead(te,pred,Q).tolist()
            save(p,dict(task=task,checkpoint=cached["checkpoint"],coef=beta,test=extra,leads=lead,
                        targets=len(te["indices"]),source=signature(Path(__file__))))
            if j%10==0:
                print("extra" if new else "original",i,j,flush=True)


def merge_and_curve(dev,extra):
    records=[]
    for cohort,batch in (("original",dev),("extra",extra)):
        for item in batch:
            t=tuple(item["task"])
            add=read_trial(t,"lead-match")
            assert t==tuple(add["task"]) and item["checkpoint"]==add["checkpoint"]
            assert not (set(item["test"]) & set(add["test"]))
            item["test"].update(add["test"])
            assert set(item["test"])==set(ALL)
            for model,lead in add["leads"].items():
                for h,(mae,rmse) in enumerate(lead,1):
                    records.append(dict(cohort=cohort,ds=t[0],col=t[1],seed=t[-1],model=model,
                                        lead=h,targets=add["targets"],NMAE=mae,NRMSE=rmse))
    write("lead_detail",records)
    final=[]
    for cohort in ("original","extra"):
        for name in sorted({r["model"] for r in records}):
            for ds in ("all","abilene","geant"):
                rec=[r for r in records if r["cohort"]==cohort and r["model"]==name and ds in ("all",r["ds"])]
                for h in Q:
                    a=np.mean([(r["NMAE"],r["NRMSE"]) for r in rec if r["lead"]==h],axis=0)
                    final.append(dict(cohort=cohort,ds=ds,model=name,lead=h,NMAE=a[0],NRMSE=a[1]))
    write("by_lead",final)
