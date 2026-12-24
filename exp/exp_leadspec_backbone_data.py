"""Common causal windows, paired fitting and clean rolling-target scoring."""
import hashlib
import json
from types import SimpleNamespace
from functools import lru_cache

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from exp.exp_selective_lasc import _history, alignment
from modules.LeadSpecBackbones import correct, fit_block


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check_inputs():
    files = json.loads((cfg.INPUT/"manifest.json").read_text(encoding="utf8"))["files"]
    expected = {"%s_H%d_seed%d.npz"%(d,h,s) for d in cfg.DATASETS
                for h in cfg.HORIZONS for s in cfg.SEEDS}
    expected.update(ds+".csv" for ds in cfg.DATASETS)
    if set(files) != expected:
        raise ValueError("Incomplete replay package")
    for name, signature in files.items():
        if digest(cfg.INPUT/name) != signature:
            raise ValueError("Replay mismatch: "+name)
    for ds in cfg.DATASETS:
        if files[ds+".csv"] != cfg.DATA_HASH[ds]:
            raise ValueError("Incorrect data for "+ds)
    return digest(cfg.INPUT/"manifest.json")


@lru_cache(maxsize=2)
def series(ds):
    values = np.loadtxt(cfg.INPUT/(ds+".csv"),delimiter=",").reshape(-1,1)
    seen = np.isfinite(values) & (values>0)
    if len(values)!=cfg.SPLITS[-1] or not seen[cfg.SPLITS[1]-1:].all():
        raise ValueError("Unexpected clean test coverage")
    return values,seen


def scale_at(ds, stop):
    values,seen = series(ds)
    return float(values[:stop][seen[:stop]].mean())


def windows(ds, h, start, end, scale):
    values,seen = series(ds)
    w = SimpleNamespace(values=values[:end],observed=seen[:end],history=cfg.HISTORY,
                        horizon=h,statistics=SimpleNamespace(scale=[scale]))
    x, flags, y, valid = _history(w,start,end,h)
    if len(x)!=end-start-h+1 or not valid.any():
        raise ValueError("Bad origin grid")
    return torch.from_numpy(x),torch.from_numpy(flags),y,valid


def training(ds,h,stop,scale):
    # Identical to the TQD objective: each observed label is eligible for training.
    # The stricter consecutive-valid mask is used only for scoring and readout fits.
    x,_,_,_ = windows(ds,h,cfg.HISTORY,stop,scale)
    values,seen = series(ds)
    idx = np.arange(cfg.HISTORY,stop-h+1)[:,None]+np.arange(h)
    m = seen[idx,0]
    y = np.where(m,values[idx,0]/scale,0.)
    return x,torch.tensor(y,dtype=torch.float32),torch.tensor(m,dtype=torch.float32)


def calibration(ds,h,preds):
    weights = []
    for start,end in cfg.FOLDS:
        scale = scale_at(ds,start-cfg.VALID_LENGTH)
        x,flags,y,valid = windows(ds,h,start,end,scale)
        p = np.asarray(preds["oof_%d"%start])
        if p.shape!=y.shape or not np.isfinite(p).all() or (p<0).any():
            raise ValueError("Invalid held-out predictions")
        weights.append(fit_block(x,flags,y,valid,torch.from_numpy(p)))
    return np.stack(weights)


def test_grid(ds,h):
    scale = scale_at(ds,cfg.SPLITS[0])
    x,flags,y,valid = windows(ds,h,*cfg.SPLITS[1:],scale)
    if not valid.all():
        raise ValueError("Expected complete test targets")
    return scale,x,flags,(y*scale).astype("f"),valid


def apply_readout(ds,h,raw,coef):
    scale,x,flags,truth,_ = test_grid(ds,h)
    base = torch.from_numpy(raw.astype("d")/scale)
    if base.shape!=truth.shape:
        raise ValueError("Mismatched time grid")
    return (correct(x,flags,base,coef)*scale).astype("f")


def score(truth, pred, valid):
    if pred.shape!=truth.shape or valid.shape!=truth.shape or not valid.any():
        raise ValueError("Inconsistent forecast grids")
    if not np.isfinite(pred).all() or np.any(pred<0) or not np.isfinite(truth[valid]).all():
        raise ValueError("Invalid forecast or observation")
    # The archived main table averages origins in double precision and stores float32.
    h = truth.shape[1]
    *_,used,avg = alignment(valid,h,h)
    y,p = (avg(z).astype("f").astype("d") for z in (truth,pred))
    u,v = y-y.mean(), p-p.mean()
    metrics = (np.abs(y-p).sum()/(np.abs(y).sum()+1.e-8),
               np.linalg.norm(y-p)/(np.linalg.norm(y)+1.e-8),
               u.dot(v)/(np.linalg.norm(u)*np.linalg.norm(v)+1.e-8))
    if not np.isfinite(metrics).all():
        raise ValueError("Nonfinite metric")
    return dict(zip(cfg.METRICS,metrics)), np.flatnonzero(used), y, p


def evaluate(ds,h,name,preds):
    """Rescore saved predictions, also reconstructing the four-parameter correction."""
    _,_,_,truth,valid = test_grid(ds,h)
    np.testing.assert_array_equal(truth,preds["truth"])
    raw = preds["base"]
    a,idx,y,p = score(truth,raw,valid)
    if not np.array_equal(idx,np.arange(cfg.SPLITS[2]-cfg.SPLITS[1])):
        raise ValueError("Every test time must be counted exactly once")
    aligned = dict(target=idx+cfg.SPLITS[1],truth=y,base=p)
    metrics = {"base":a}
    if name in cfg.CALIBRATED:
        folds = calibration(ds,h,preds)
        coef = folds.mean(0)
        pred = apply_readout(ds,h,raw,coef)
        b,_,_,adjusted = score(truth,pred,valid)
        metrics["calibrated"] = b
        aligned.update(calibrated=adjusted,coef=coef,fold_coef=folds)
        if name=="TQD":
            np.testing.assert_allclose(coef,preds["coef"],rtol=1.e-8,atol=1.e-9)
            mat = [[a[k] for k in cfg.METRICS],[b[k] for k in cfg.METRICS]]
            np.testing.assert_allclose(mat,preds["metrics"],atol=5.e-8,rtol=0)
    return metrics,aligned
