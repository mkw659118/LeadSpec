"""Train the exact project baselines once per time split and keep their held-out forecasts."""
from pathlib import Path
import json
import os
import random
import time
from uuid import uuid4

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from exp.exp_leadspec_backbone_data import (alignment, digest, evaluate, scale_at,
                                           training, windows, test_grid)
from modules.LeadSpecBackbones import forecast, make_backbone


def atomic(path, writer):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name("."+path.name+"."+uuid4().hex+".tmp")
    try:
        with tmp.open("wb") as f:
            writer(f)
        os.replace(tmp,path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_json(path,obj):
    data = json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2).encode("utf8")
    atomic(path,lambda f:f.write(data))


def save_arrays(path,**arrays):
    atomic(path,lambda f:np.savez_compressed(f,**arrays))


def folder(out,job):
    name,ds,h,seed=job
    return Path(out)/"jobs"/name/("%s_H%d_seed%d"%(ds,h,seed))


@torch.no_grad()
def predict(model,x,h,device):
    model.eval()
    return torch.cat([forecast(model,b.to(device),h).cpu() for b in x.split(64)]).numpy()


def train_split(job,stop,cut,end,device,smoke):
    # Training labels in [96,stop), model selection in [stop,cut),
    # predictions in [cut,end). Statistics and gradients never cross stop.
    name,ds,h,seed=job
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    opts=cfg.TRAIN
    scale=scale_at(ds,stop)
    xb,yb,mask=[a.to(device) for a in training(ds,h,stop,scale)]
    xv,_,yv,mv=windows(ds,h,stop,cut,scale)
    *_,avg=alignment(mv,h,h)
    target=avg(yv)
    model=make_backbone(name,h).to(device)
    optim=torch.optim.Adam(model.parameters(),lr=opts["lr"],weight_decay=opts["weight_decay"])
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim,patience=opts["lr_patience"],factor=opts["lr_decay"])
    best=float("inf")
    at=0
    history=[]
    started=time.monotonic()
    for ep in range(1,2 if smoke else opts["epochs"]+1):
        model.train()
        order=torch.randperm(len(xb)).to(device)
        for i,indices in enumerate(order.split(opts["batch_size"])):
            if smoke and i>=2:
                break
            optim.zero_grad(set_to_none=True)
            pred=forecast(model,xb[indices],h)
            valid=mask[indices]
            loss=((pred-yb[indices]).abs()*valid).sum()/valid.sum().clamp_min(1.)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),opts["grad_clip"],error_if_nonfinite=True)
            optim.step()
        val=predict(model,xv,h,device)
        rmse=float(np.mean(np.square(avg(val)-target))**.5)
        if not np.isfinite(rmse):
            raise ValueError("Nonfinite validation loss")
        history.append(rmse)
        sched.step(rmse)
        if rmse<best:
            best,at=rmse,ep
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if ep-at>=opts["patience"]:
            break
        if not smoke and ep%20==0:
            print("   %s %s H%d seed%d cut=%d epoch=%d best=%d val=%.7g" %
                  (*job,cut,ep,at,best),flush=True)
    model.load_state_dict(state)
    # Re-read only the histories in this new interval, after restoring the best epoch.
    x=windows(ds,h,cut,end,scale)[0]
    result=predict(model,x,h,device)
    if not np.isfinite(result).all() or np.any(result<0):
        raise ValueError("Nonfinite or negative predictions")
    info=dict(job=list(job),stop=stop,cut=cut,end=end,scale=scale,best_epoch=at,epochs=len(history),
              validation_rmse=best,seconds=time.monotonic()-started,device=str(device),
              parameters=sum(p.numel() for p in model.parameters()),torch=str(torch.__version__))
    return result,info,state,history


def get_split(job,path,stop,cut,end,device,smoke,signature):
    """One atomic commit per completed fold. Restart at the first unfinished fold."""
    split=path/("split_%d"%cut)
    note=split/"meta.json"
    arr=split/"pred.npz"
    weights=split/"best.pt"
    if note.exists():
        info=json.loads(note.read_text(encoding="utf8"))
        if (info["signature"]!=signature or info["job"]!=list(job) or
            (info["stop"],info["cut"],info["end"])!=(stop,cut,end)
            or info["pred_hash"]!=digest(arr) or info["model_hash"]!=digest(weights)):
            raise ValueError("Inconsistent split cache: "+str(split))
        with np.load(arr,allow_pickle=False) as f:
            return f["pred"]
    print("  fitting %s %s H%d seed%d | train [0,%d) val [%d,%d) predict [%d,%d)" %
          (*job,stop,stop,cut,cut,end),flush=True)
    pred,info,state,trace=train_split(job,stop,cut,end,device,smoke)
    atomic(weights,lambda f:torch.save(dict(state=state,**info),f))
    save_arrays(arr,pred=pred,validation_rmse=np.array(trace))
    info.update(signature=signature,pred_hash=digest(arr),model_hash=digest(weights))
    write_json(note,info)
    return pred


def check_job(out,job,signature,deep=False):
    path=folder(out,job)
    row=json.loads((path/"complete.json").read_text(encoding="utf8"))
    if row["signature"]!=signature or row["job"]!=list(job):
        raise ValueError("Incorrect run identity: "+str(path))
    for key in ("windows","aligned"):
        if row[key]!=digest(path/(key+".npz")):
            raise ValueError("Corrupt result: "+str(path))
    if deep:
        name,ds,h,seed=job
        with np.load(path/"windows.npz",allow_pickle=False) as f:
            if name=="TQD":
                source=cfg.INPUT/("%s_H%d_seed%d.npz"%(ds,h,seed))
                with np.load(source,allow_pickle=False) as original:
                    for k in original.files:
                        np.testing.assert_array_equal(f[k],original[k])
            else:
                # Check that the paired comparison uses identical predictions and splits.
                periods=list(cfg.FOLDS) if name in cfg.TRANSFER else []
                for cut,end in periods+[cfg.SPLITS[1:]]:
                    split=path/("split_%d"%cut)
                    meta=json.loads((split/"meta.json").read_text(encoding="utf8"))
                    stop=cfg.SPLITS[0] if cut==cfg.SPLITS[1] else cut-cfg.VALID_LENGTH
                    if (meta["signature"]!=signature or meta["job"]!=list(job) or
                        (meta["stop"],meta["cut"],meta["end"])!=(stop,cut,end) or
                        meta["scale"]!=scale_at(ds,stop) or meta["pred_hash"]!=digest(split/"pred.npz")):
                        raise ValueError("Invalid chronology or split provenance")
                    with np.load(split/"pred.npz",allow_pickle=False) as part:
                        if cut==cfg.SPLITS[1]:
                            np.testing.assert_array_equal(f["base"],(part["pred"]*meta["scale"]).astype("f"))
                        else:
                            np.testing.assert_array_equal(f["oof_%d"%cut],part["pred"])
                        if np.min(part["validation_rmse"])!=meta["validation_rmse"]:
                            raise ValueError("Wrong validation choice")
            metrics,aligned=evaluate(ds,h,name,f)
        with np.load(path/"aligned.npz",allow_pickle=False) as f:
            for key,values in aligned.items():
                np.testing.assert_allclose(f[key],values,rtol=1.e-7,atol=1.e-10)
        for mode,values in metrics.items():
            for key,x in values.items():
                np.testing.assert_allclose(x,row["metrics"][mode][key],rtol=1.e-8,atol=1.e-10)
    return row


def run_job(out,job,device,smoke,signature):
    torch.set_num_threads(1)
    path=folder(out,job)
    done=path/"complete.json"
    if done.exists():
        check_job(out,job,signature)
        return "reused"
    name,ds,h,seed=job
    if name=="TQD":
        with np.load(cfg.INPUT/("%s_H%d_seed%d.npz"%(ds,h,seed)),allow_pickle=False) as f:
            bundle={k:f[k] for k in f.files}
    else:
        bundle={}
        for cut,end in (cfg.FOLDS if name in cfg.TRANSFER else ()):
            bundle["oof_%d"%cut]=get_split(job,path,cut-cfg.VALID_LENGTH,cut,end,
                                           device,smoke,signature)
        p=get_split(job,path,*cfg.SPLITS,device,smoke,signature)
        scale,_,_,truth,_=test_grid(ds,h)
        bundle.update(truth=truth,base=(p*scale).astype("f"))
    scores,aligned=evaluate(ds,h,name,bundle)
    save_arrays(path/"windows.npz",**bundle)
    save_arrays(path/"aligned.npz",**aligned)
    write_json(done,dict(job=list(job),signature=signature,metrics=scores,
                         windows=digest(path/"windows.npz"),aligned=digest(path/"aligned.npz")))
    return "replayed" if name=="TQD" else "trained"
