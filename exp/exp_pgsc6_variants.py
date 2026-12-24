"""Controlled refits of the PGSC-6 readout on fixed forward-only TQD scores."""
import math
import numpy as np
import torch

from exp.exp_selective_lasc import alignment
from layers.PGSCCompact import PGSCCompact

LABEL = "PGSC-6"
COLUMNS = {"no_level": [1,2,4,5],"no_anchor":[0,2,3,5],"no_energy":[0,1,3,4],"no_inverse":[0,1,2]}
RIDGE = {"r003":.003,"r01":.01,"r10":.1,"r30":.3}
BANDS = {LABEL:4,"no_phase":4,"fixed_band":4,"c1":1,"c2":2,"c8":8,"c16":16}
CONTROL = [LABEL,"TQD","no_phase","fixed_band",*COLUMNS]
SENSITIVITY = ["c1","c2","c8","c16",*RIDGE,"last1","last2"]
ALL = CONTROL+SENSITIVITY


def fit_readouts(features,truth,base,valid,overlap,penalties=(.03,)):
    """Robust gain regression as in exp_pgsc_main.fit_gain.
    The aggregate on non-overlapping windows reduces to a flattened series.
    """
    n,h = valid.shape
    e = np.where(valid,truth-base,0.)
    if overlap:
        *_,avg = alignment(valid,h,h)
        ea = avg(e)
        Z = np.vstack([np.stack([avg(a) for a in features.transpose(2,0,1)],1),features[valid]])
        y = np.concatenate([ea,e[valid]])
    else:
        ea = y = e[valid]
        Z = features[valid]
    def weight(cost):
        first = .5/max(cost(ea).sum(),1.e-10)
        second = np.broadcast_to(.5/(h*cost(e).sum(0).clip(1.e-10)),(n,h))[valid]
        if overlap:
            return np.r_[np.full_like(ea,first),second]
        return first+second
    wa,ws = weight(np.abs),weight(np.square)
    eye = np.eye(Z.shape[1])
    result = []
    for lam in penalties:
        beta = np.zeros(Z.shape[1])
        for _ in range(10):
            err = y-Z@beta
            w = .5*wa/np.sqrt(err**2+.04**2)+.5*ws
            g = Z.T*w
            beta = np.linalg.solve(g@Z+lam*eye,g@y)
        result.append(beta)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite coefficient")
    return result


def model_for(phase,period,L):
    model = PGSCCompact(period,history=L).eval()
    model.season.coef.copy_(phase)
    model.season.fitted.fill_(True)
    return model


@torch.no_grad()
def bands(model,x,s,indices,h,all_variants=True):
    """Cache temporal-independent spectral statistics by dataset and fold.
    A fixed filter is the mean of the H smoothing responses at each frequency.
    """
    q = torch.arange(1,h+1,dtype=torch.float64)
    settings = BANDS if all_variants else {LABEL:4}
    out = {k:[] for k in settings}
    for lo in range(0,len(x),256):
        sl = slice(lo,lo+256)
        xx,ss,i = x[sl].double(),s[sl],indices[sl]
        valid = (ss[:,-1:]>0)&((ss>0).sum(1,keepdim=True)>=2)
        past = model.season._basis(i[:,None]+model.j-len(model.j))@model.season.coef
        future = model.season._basis(i[:,None]+q-1)@model.season.coef
        for use_phase in ([True,False] if all_variants else [True]):
            r = xx.log1p()-(past if use_phase else 0.)
            mu = r.mean(1,keepdim=True)
            spectrum = (r-mu)@model.basis
            end = spectrum*model.basis[-1]
            power = spectrum.square()
            for k,c in settings.items():
                if (k=="no_phase")==use_phase:
                    continue
                g = (1+torch.outer(model.omega,c*q).square()).reciprocal()
                if k=="fixed_band":
                    g = g.mean(1,keepdim=True).expand_as(g)
                slow = (mu+end@g+(future if use_phase else 0.)).expm1().clamp_min(0.)
                rms = ((power@(1-g))/len(model.j)).clamp_min(0.).sqrt()
                u = torch.stack([slow,xx[:,-1:]-slow,rms],2)
                out[k].append(u.masked_fill(~valid.unsqueeze(2),0.).numpy())
    return {k:np.concatenate(v) for k,v in out.items()}


def design(cached,base,s,k):
    u = cached.get(k,cached[LABEL]).copy()
    ok = (s[:,-1:].numpy()>0)&((s.numpy()>0).sum(1,keepdims=True)>=2)
    u[:,:,0] -= base*ok
    z = np.concatenate([u,u/np.arange(1,u.shape[1]+1)[None,:,None]],axis=2)
    if k in COLUMNS:
        z = z[:,:,COLUMNS[k]]
    return z


def fit(cached,base,s,y,mask,overlap):
    coefs = {}
    for name in [*BANDS,*COLUMNS]:
        z = design(cached,base,s,name)
        penalties = (.03,*RIDGE.values()) if name==LABEL else (.03,)
        values = fit_readouts(z,y,base,mask,overlap,penalties)
        coefs[name] = values[0]
        if name==LABEL:
            coefs.update(dict(zip(RIDGE,values[1:])))
    return coefs


def combine(folds):
    if len(folds)!=3:
        raise ValueError("Expected three calibration blocks")
    result = {k:np.mean([d[k] for d in folds],0) for k in folds[0]}
    for j in (1,2):
        result["last%d"%j] = np.mean([d[LABEL] for d in folds[-j:]],0)
    return result


@torch.no_grad()
def infer(model,coefs,net,x,s,indices,h,cached,all_variants=True):
    q = torch.arange(1,h+1).float()
    base = net(x,s,q)[0].double()
    model.coef.copy_(torch.from_numpy(coefs[LABEL].reshape(2,3)))
    pred = model(x,s,base,indices,q)
    a = {"TQD":base.numpy(),LABEL:pred.numpy()}
    for k in coefs:
        if not all_variants and k not in CONTROL:
            continue
        z = design(cached,base.numpy(),s,k)
        candidate = np.maximum(0,base.numpy()+z@coefs[k])
        if k==LABEL:
            np.testing.assert_allclose(candidate,pred.numpy(),rtol=1.e-10,atol=1.e-11)
        else:
            a[k] = candidate
    return a


def missing(x,s,indices,kind,seed):
    """Corrupt history only. Mask at the original clock for random missingness."""
    rng = np.random.default_rng(seed)
    n,L = x.shape
    observed = s.numpy().astype(bool).copy()
    if kind=="random":
        # Same physical timestamp is either absent or present in all windows.
        start = int(indices.min())-L
        by_time = rng.random(int(indices.max())-start)<.05
        holes = by_time[indices.numpy()[:,None]-np.arange(L,0,-1)-start]
    elif kind=="block":
        size = round(.2*L)
        offset = rng.integers(0,L-size+1,size=(n,1))
        holes = (np.arange(L)>=offset)&(np.arange(L)<offset+size)
    else:
        raise ValueError(kind)
    observed &= ~holes
    idx = np.maximum.accumulate(np.where(observed,np.arange(L),-1),axis=1)
    filled = np.where(idx>=0,np.take_along_axis(x.numpy(),idx.clip(0),1),0)
    return torch.from_numpy(filled),torch.from_numpy(observed.astype("f"))
