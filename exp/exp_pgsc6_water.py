"""PGSC-6 full study. Train independent TQDs in a vectorised seed dimension.
Identical temporal equation, seed-specific dropout, shuffles, Adam, LR and checkpoints.
The held-out water grid is the existing DS_base.gen_test_data grid.
"""
from pathlib import Path
import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from layers.TemporalQueryDecoder import TemporalQueryDecoder, _time_inputs
from exp.exp_datp_main import ROOT, SEEDS, signature

OUT = ROOT/"results/pgsc6_full"
WATER = {"almaden":4001, "coyote":4005, "lexington":4007}
L = 360
TEST = 236665
END = TEST+8760
TRAIN = TEST-8760
CUTS = [round(TRAIN*k/21) for k in (9,13,17,21)]
# Each record is (last training index exclusive, validation end, scoring end).
SPLITS = [(a-8760,a,b) for a,b in zip(CUTS,CUTS[1:])] + [(TRAIN,TEST,END)]
TASKS = [(ds,h,k) for h in (8,72) for ds in WATER for k in (3,0,1,2)]
B = 32


def source(ds):
    return ROOT/"datasets/water"/("reservoir_stor_%s_sof24.tsv"%WATER[ds])


def read_water(ds):
    # Fixed UTC time grid including the exclusive end point. Check all timestamps.
    import pandas as pd
    df = pd.read_csv(source(ds),sep="\t",index_col=0).sort_index()
    times = pd.date_range("1991-07-01 23:30:00","2019-07-01 00:30:00",freq="h")
    a = df.loc["1991-07-01 23:30:00":"2019-07-01 00:30:00"]
    if len(a)!=END+1 or not (pd.DatetimeIndex(a.index)==times).all():
        raise ValueError("Water timestamp mismatch")
    v = a.values[:,0].astype("d")
    if not np.isfinite(v).all() or v.min()<0:
        raise ValueError("Invalid water observation")
    return v


def grid(start,end,h,test=False):
    if test:  # exact endpoint convention of the historical water predictions
        return start+h*np.arange((end-start-h)//h)
    return np.arange(start,end-h+1,h)


def windows(v,i,h,factor):
    x = torch.tensor(v[i[:,None]-np.arange(L,0,-1)]/factor,dtype=torch.float32)
    y = v[i[:,None]+np.arange(h)]/factor
    return x,torch.ones_like(x),y


def inputs(v,i,h,factor,device):
    pieces = []
    for j in range(0,len(i),1024):
        x,s,y = windows(v,i[j:j+1024],h,factor)
        a,b = _time_inputs(x,s,1.)
        pieces.append(torch.cat([a,b,torch.from_numpy(y).float()],1))
    return torch.cat(pieces).to(device)


def params():
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = TemporalQueryDecoder(256)
        nets.append(torch.nn.utils.parameters_to_vector(net.parameters()).detach())
    return torch.stack(nets)


def decode(flat):
    net = TemporalQueryDecoder(256)
    torch.nn.utils.vector_to_parameters(flat.detach().clone(),net.parameters())
    return net.requires_grad_(False).eval()


class Batch:
    def __init__(self,h,device):
        self.device = device
        self.p = params().to(device).requires_grad_()
        self.n = len(self.p)
        self.m = torch.zeros_like(self.p)
        self.v = torch.zeros_like(self.p)
        self.lr = self.p.new_full((self.n,1),.0005)
        self.step = torch.zeros((),device=device)
        self.h = h
        q = torch.arange(1,h+1,dtype=torch.float32)
        knots = torch.tensor([1.,3.,8.,20.]).log()
        self.basis = (-.5*((q.log()[:,None]-knots)/.60).square()).softmax(1).to(device)
        self.prior = torch.stack((2.6-q/5,1-q/12,.1*q-1,-.8+q/14,-1+q/15),1).to(device)

    def forward(self,data,train=False):
        # Per-seed matrix products. No communication between seed rows.
        w,b,u,c = self.p.split((34*256,256,256*24,24),dim=1)
        ctx = F.silu(torch.bmm(data[:,:,:34],w.view(-1,256,34).transpose(1,2))+b[:,None])
        parts = torch.bmm(F.dropout(ctx,.3,train),u.view(-1,24,256).transpose(1,2))+c[:,None]
        logits = self.basis@parts.reshape(-1,4,6)
        levels = data[:,:,34:39].reshape(-1,1,5)
        base = ((logits[:,:,:5]+self.prior).softmax(-1)*levels).sum(-1)+.25*logits[:,:,5]
        return base.relu().view(self.n,-1,self.h)

    def update(self,data,valid):
        self.p.grad = None
        loss = ((self.forward(data,True)-data[:,:,39:]).abs().mean(2)*valid).sum()/valid.sum()
        loss.backward()
        with torch.no_grad():
            # Clip one independent gradient per seed and apply Adam with coupled L2.
            g = self.p.grad
            g.mul_((1./(g.norm(dim=1,keepdim=True)+1.e-6)).clamp_max_(1.))
            g.add_(self.p,alpha=1.e-4)
            self.step.add_(1)
            self.m.lerp_(g,.1)
            self.v.mul_(.999).addcmul_(g,g,value=.001)
            denom = self.v.sqrt()/(1.-.999**self.step).sqrt()+1.e-8
            self.p.add_(-self.lr/(1.-.9**self.step)*self.m/denom)


def checkpoint(ds,h,k):
    return OUT/"fits"/("%s_H%d_fold%d.pt"%(ds,h,k))


def stamp(ds,h,k):
    return (ds,h,k,SPLITS[k],signature(source(ds)),signature(Path(__file__)),
            signature(ROOT/"layers/TemporalQueryDecoder.py"),SEEDS)


def load(ds,h,k):
    path = checkpoint(ds,h,k)
    d = torch.load(path,map_location="cpu",weights_only=True)
    if d["key"]!=stamp(ds,h,k):
        raise ValueError("Inconsistent experiment checkpoint "+str(path))
    return d


def train(ds,h,k,values,device):
    dest = checkpoint(ds,h,k)
    if dest.exists():
        load(ds,h,k)
        return
    begin = time.perf_counter()
    stop,cut,end = SPLITS[k]
    key = stamp(ds,h,k)
    scale = float(values[:stop].mean())
    train_i = grid(L,stop,h)
    val_i = grid(stop,cut,h)
    data = inputs(values,train_i,h,scale,device)
    val = inputs(values,val_i,h,scale,device)
    model = Batch(h,device)
    n = model.n
    example = val[:32].expand(n,-1,-1)
    x,s,_ = windows(values,val_i[:32],h,scale)
    leads = torch.arange(1,h+1).float()
    with torch.no_grad():
        y0 = model.forward(example).cpu()
        for j,p in enumerate(model.p.detach().cpu()):
            torch.testing.assert_close(y0[j],decode(p)(x,s,leads)[0],rtol=2.e-5,atol=2.e-6)
    N = len(data)
    count = math.ceil(N/B)
    order = torch.empty((n,count*B),dtype=torch.long,device=device)
    pos = torch.zeros((),device=device,dtype=torch.long)
    ids = torch.arange(B,device=device)
    order.zero_()
    def step():
        col = ids+pos
        model.update(data[order.index_select(1,col)],(col<N).float())
        pos.add_(B)

    if device=="cuda":
        # Only replay a full optimizer step. Reset all warm-up state before epoch 1.
        graph = torch.cuda.CUDAGraph()
        for _ in range(4):
            step()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            step()
        step_fn = graph.replay
        with torch.no_grad():
            model.p.copy_(params())
            model.step.zero_()
            model.m.zero_()
            model.v.zero_()
    else:
        step_fn = step
    gens = [torch.Generator().manual_seed(seed) for seed in SEEDS]
    torch.manual_seed(2026)
    best = np.full(n,np.inf)
    at = np.zeros(n,dtype=int)
    ended = np.zeros(n,dtype=int)
    schedule_best = best.copy()
    bad = at.copy()
    states = model.p.detach().clone()
    lr = np.full(n,.0005)
    history = []
    for ep in range(1,201):
        shuffles = torch.stack([torch.randperm(N,generator=g) for g in gens])
        order[:,:N].copy_(shuffles)
        pos.zero_()
        for _ in range(count):
            step_fn()
        with torch.no_grad():
            est = model.forward(val.expand(n,-1,-1))
            rmse = (est-val[None,:,39:]).square().mean((1,2)).sqrt().cpu().numpy().astype("d")
        if not np.isfinite(rmse).all():
            raise ValueError("Nonfinite validation")
        history.append(rmse.tolist())
        better = (rmse<best)&(ended==0)
        at[better] = ep
        best[better] = rmse[better]
        if better.any():
            states.copy_(torch.where(torch.tensor(better,device=device)[:,None],model.p.detach(),states))
        good = rmse < schedule_best*(1.-1e-4)
        schedule_best[good] = rmse[good]
        bad[~good] += 1
        bad[good] = 0
        drop = bad>8
        lr[drop&(lr>2.e-8)] *= .5
        bad[drop] = 0
        ended[((ep-at>=40)|(ep>=200))&(ended==0)] = ep
        lr[ended!=0] = 0.
        model.lr.copy_(torch.tensor(lr[:,None],dtype=torch.float32))
        if ep in (1,10) or ep%40==0:
            print(dest.stem,ep,"best",round(best.mean(),7),"active",sum(ended==0),
                  round(time.perf_counter()-begin,2),"s",flush=True)
        if ended.all():
            break
    assert int(model.step.item())==ep*count
    # Validate the saved tensors with the unmodified public TQD forward pass.
    x,s,truth = windows(values,val_i,h,scale)
    for j,p in enumerate(states.cpu()):
        net = decode(p)
        val_error = (net(x,s,leads)[0]-torch.from_numpy(truth).float()).square().mean().sqrt().item()
        np.testing.assert_allclose(val_error,best[j],rtol=2.e-5,atol=2.e-6)
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp = dest.with_suffix(".partial")
    torch.save(dict(key=key,params=states.cpu(),scale=scale,train=len(data),valid=len(val),
                    best=at.tolist(),epochs=ended.tolist(),val=history,device=device,
                    elapsed=time.perf_counter()-begin),tmp)
    tmp.replace(dest)
    print("SAVED",dest.stem,at.tolist(),round(time.perf_counter()-begin,1),"s",flush=True)


def run(stage,shard):
    torch.set_num_threads(1)
    i,n = map(int,shard.split("/"))
    if not (0<=i<n) or (n!=1 and stage!="pgsc6-full-fit"):
        raise ValueError("Use shards only for pgsc6-full-fit")
    if stage in ("pgsc6-full","pgsc6-full-fit"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Device",device,torch.__version__,flush=True)
        stream = torch.cuda.stream(torch.cuda.Stream()) if device=="cuda" else torch.enable_grad()
        current = None
        with stream:
            for ds,h,k in TASKS[i::n]:
                if ds!=current:
                    values = read_water(ds)
                    current = ds
                train(ds,h,k,values,device)
    if stage!="pgsc6-full-fit":
        from exp.exp_pgsc6_eval import study
        study(stage)
