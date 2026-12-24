"""Expanding-window TQD predictions for PGSC. No outer validation/test targets here."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from exp import exp_datp_main as main
from exp.exp_selective_lasc import _history, alignment

OUT = main.ROOT / "results/pgsc_datp_main"
FOLDS = ((900, 1300), (1300, 1700), (1700, 2100))
WARMUP = 150


def prefix(w, cut):
    # Every inner fit gets its own training-only normalization.
    stop = cut - WARMUP
    z = w.values[:stop, 0]
    scale = float(z[w.observed[:stop, 0]].mean())
    return SimpleNamespace(values=w.values[:cut], observed=w.observed[:cut], history=w.history,
                           horizon=w.horizon, start=0, statistics=SimpleNamespace(scale=[scale]), factor=scale)


def block(w, first, end, scale):
    """Complete windows with labels in [first,end), using only causal history."""
    src = SimpleNamespace(values=w.values[:end], observed=w.observed[:end], history=w.history,
                          horizon=w.horizon, statistics=SimpleNamespace(scale=[scale]))
    x, s, y, mask = _history(src, first, end, w.horizon)
    return torch.from_numpy(x), torch.from_numpy(s), y, mask


def inner_tqd(train, seed):
    """Same TQD, optimizer and early stopping as main.train_tqd on a shorter timeline."""
    torch.manual_seed(seed)
    end = len(train.values)
    h, start, stop = train.horizon, train.history, end-WARMUP
    q = torch.arange(1, h+1, dtype=torch.float32)
    x, s, _, _ = block(train, start, stop, train.factor)
    xv, sv, valid_truth, valid_mask = block(train, stop, end, train.factor)
    ix = np.arange(start, stop-h+1)[:, None]+np.arange(h)
    m = torch.tensor(train.observed[ix, 0], dtype=torch.float32)
    y = torch.tensor(np.where(m.numpy()>0, train.values[ix, 0]/train.factor, 0.), dtype=torch.float32)
    *_, avg = alignment(valid_mask, h, h)
    actual = avg(valid_truth)
    net = main.newnet("TQD")
    forward = main.batch_fn(net, x, s, q)
    opt = torch.optim.Adam(net.parameters(), lr=5.e-4, weight_decay=1.e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=.5)
    best, at = float("inf"), 0
    for ep in range(1, 201):
        net.train()
        for i in torch.randperm(len(x)).split(32):
            opt.zero_grad(set_to_none=True)
            loss = ((forward(i)-y[i]).abs()*m[i]).sum()/m[i].sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = main.predict(net, xv, sv, q).numpy()
        val = float(np.mean((avg(pred)-actual)**2)**.5)
        if not np.isfinite(val):
            raise ValueError("Invalid inner validation loss")
        scheduler.step(val)
        if val < best:
            best, at = val, ep
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if ep-at >= 40:
            break
    net.load_state_dict(state)
    return net.eval().requires_grad_(False), at, ep


def cache(job, cut):
    return OUT / "folds" / (main.path_for(job).stem + "_before%d.pt" % cut)


def key(job, cut):
    return (job, cut, main.HASH[job[0]], main.sources(), main.signature(Path(__file__)))


def load_fold(job, cut):
    value = torch.load(cache(job,cut), map_location="cpu", weights_only=True)
    if value["key"] != key(job,cut):
        raise ValueError("Stale rolling cache")
    return value


def fit_fold(job, cut, end):
    path = cache(job, cut)
    if path.exists():
        load_fold(job,cut)
        return
    ds, h, seed = job
    w = main.dataset(ds,h)
    train = prefix(w,cut)
    net, at, epochs = inner_tqd(train,seed)
    x, s, _, _ = block(w,cut,end,train.factor)
    with torch.no_grad():
        pred = main.predict(net,x,s,torch.arange(1,h+1,dtype=torch.float32))
        phase = main.fit_phase(train,ds,cut-WARMUP)
    tmp = path.with_suffix(".partial")
    torch.save(dict(key=key(job,cut), scale=train.factor, at=at, epochs=epochs, pred=pred,
                    phase=phase.coef, state=net.state_dict()), tmp)
    tmp.replace(path)
    print(path.stem, "best", at, "epochs", epochs, flush=True)


def run(stage, shard):
    torch.set_num_threads(1)
    i,n = map(int,shard.split("/"))
    if not 0 <= i < n or (stage != "pgsc-main-roll" and n != 1):
        raise ValueError("Only pgsc-main-roll accepts training shards")
    (OUT/"folds").mkdir(exist_ok=True,parents=True)
    if stage in ("pgsc-main","pgsc-main-roll"):
        for job in main.JOBS[i::n]:
            for cut,end in FOLDS:
                fit_fold(job,cut,end)
    if stage != "pgsc-main-roll":
        from exp.exp_pgsc_main import study
        return study(stage)
