"""Batched independent replicas of exp_lasc_supplement.train for the OD census.

Every row owns its weights, clipped gradient, Adam moments, LR, validation
history and early stop. Replicas of the same seed consume the same CPU
randperm/dropout sequence as separate, equally sized TQD fits.
"""
import time
import math
import numpy as np
import torch
from torch.nn import functional as F
from exp import exp_lasc_supplement as original
from exp.exp_selective_lasc import _history
from layers.TemporalQueryDecoder import _time_inputs

BATCH = 32
EPOCHS = 200
SIZE = (34*256, 256, 24*256, 24)


def pack(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach()


def state(vector):
    w, b, u, c = vector.detach().cpu().clone().split(SIZE)
    return {"encoder.0.weight":w.reshape(256, 34), "encoder.0.bias":b,
            "time_head.weight":u.reshape(24, 256), "time_head.bias":c}


def constants(net, device):
    q = original.Q
    basis = (-.5*((q.log()[:, None]-net.log_knots)/.60).square()).softmax(1)
    prior = torch.stack((2.6-q/5, 1-q/12, .1*q-1, -.8+q/14, -1+q/15), 1)
    return basis.to(device), prior.to(device)


def forward(theta, features, levels, basis, prior, dropout=None):
    p, batch, _ = features.shape
    w, bias, u, shift = theta.split(SIZE, dim=1)
    hidden = F.silu(torch.baddbmm(bias[:, None], features, w.view(p, 256, 34).transpose(1, 2)))
    if dropout is not None:
        hidden = hidden * dropout
    raw = torch.baddbmm(shift[:, None], hidden, u.view(p, 24, 256).transpose(1, 2))
    parts = basis @ raw.view(p, batch, 4, 6)
    weights = (parts[..., :5] + prior).softmax(-1)
    return ((weights * levels[:, :, None]).sum(-1) + .25 * parts[..., 5]).relu()


def update(theta, m, v, lr, bias, data, const, idx, dropout):
    x, level, y, mask = [a.index_select(1, idx) for a in data[:4]]
    theta.grad = None
    pred = forward(theta, x, level, *const, dropout)
    loss = ((pred-y).abs()*mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1.)
    # Sum, not mean, over independently optimized replicas.
    loss.sum().backward()
    with torch.no_grad():
        g = theta.grad
        norm = torch.linalg.vector_norm(g, dim=1, keepdim=True)
        g.mul_((norm + 1.e-6).reciprocal().clamp_max_(1.))
        g.add_(theta, alpha=.0001)
        m.lerp_(g, .1)
        v.mul_(.999).addcmul_(g, g, value=.001)
        denom = v.sqrt().div_(bias[1]).add_(1.e-8)
        theta.addcdiv_(m * (-lr / bias[0]), denom)


def schedule(lr, plateau, bad, scores):
    # ReduceLROnPlateau(mode="min", threshold=1e-4, patience=8, factor=.5).
    better = scores < plateau * (1. - 1.e-4)
    plateau[better] = scores[better]
    bad[:] = np.where(better, 0, bad+1)
    reduce = bad > 8
    lr[reduce & (lr * .5 > 1.e-8)] *= .5
    bad[reduce] = 0


def train_data(task):
    w = original.stream(*task[:4])
    x, s, _, _ = _history(w, w.history, 2100, 20)
    feats, levels = _time_inputs(torch.from_numpy(x), torch.from_numpy(s), 1.)
    idx = np.arange(w.history, 2100-19)[:, None] + np.arange(20)
    valid = w.observed[idx, 0]
    y = np.where(valid, w.values[idx, 0]/w.statistics.scale[0], 0.).astype("f")
    xv, sv, yv, mv = _history(w, 2100, 2400, 5)
    vf, vl = _time_inputs(torch.from_numpy(xv), torch.from_numpy(sv), 1.)
    return (feats, levels, torch.from_numpy(y), torch.from_numpy(valid.astype("f")),
            vf, vl, original.valobj(yv, mv, original.known("TQD")))


def epoch_draw(length):
    order = torch.randperm(length)
    mask = torch.cat([F.dropout(torch.ones(len(ix), 256), .3, True) for ix in order.split(BATCH)])
    return order, mask


class Replicas:
    def __init__(self, theta, data, const, m=None, v=None):
        self.theta = theta.detach().requires_grad_(True)
        self.data = data
        self.const = const
        self.m = torch.zeros_like(theta) if m is None else m
        self.v = torch.zeros_like(theta) if v is None else v
        self.lr = theta.new_full((len(theta), 1), .001)
        self.graph = None

    def step(self, bias, idx, mask):
        update(self.theta, self.m, self.v, self.lr, bias, self.data, self.const, idx, mask)

    def capture(self):
        if self.theta.device.type != "cuda":
            return
        self.idx = torch.arange(BATCH, device=self.theta.device)
        self.mask = self.theta.new_ones((BATCH, 256))
        self.bias = self.theta.new_ones(2)
        keep = [item.detach().clone() for item in (self.theta, self.m, self.v)]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step(self.bias, self.idx, self.mask)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.step(self.bias, self.idx, self.mask)
        self.graph = graph
        with torch.no_grad():
            for item, value in zip((self.theta, self.m, self.v), keep):
                item.copy_(value)

    def epoch(self, rates, biases):
        device = self.theta.device
        self.lr.copy_(torch.from_numpy(rates[:, None]))
        order, mask = [a.to(device) for a in epoch_draw(self.data[0].size(1))]
        for ix, dropout, bias in zip(order.split(BATCH), mask.split(BATCH), biases):
            if self.graph is not None and len(ix) == BATCH:
                self.idx.copy_(ix)
                self.mask.copy_(dropout)
                self.bias.copy_(bias)
                self.graph.replay()
            else:
                self.step(bias, ix, dropout)

    def subset(self, ids):
        indices = torch.as_tensor(ids, device=self.theta.device)
        def select(a):
            return a.detach().index_select(0, indices)
        return Replicas(select(self.theta), [select(a) for a in self.data], self.const,
                        select(self.m), select(self.v))

    @torch.no_grad()
    def validation(self):
        out = []
        for i in range(0, len(self.theta), 64):
            sl = slice(i, i+64)
            out.append(forward(self.theta[sl], self.data[4][sl], self.data[5][sl], *self.const))
        return torch.cat(out).cpu().numpy()


def corrections(length, device):
    batches = math.ceil(length / BATCH)
    k = np.arange(1, batches * EPOCHS + 1, dtype=float)
    pairs = np.column_stack([1 - .9**k, np.sqrt(1 - .999**k)])
    return torch.as_tensor(pairs.reshape(EPOCHS, batches, 2), dtype=torch.float32, device=device)


def train_group(tasks, destination, use_graph=True):
    p = len(tasks)
    seed = tasks[0][-1]
    assert all(t[2:]==(96, 100, "TQD", seed) for t in tasks)
    device = torch.device("cuda")
    start = time.perf_counter()
    prepared = list(zip(*(train_data(t) for t in tasks)))
    objectives = prepared[-1]
    data = [torch.stack(items).to(device) for items in prepared[:-1]]
    del prepared
    torch.manual_seed(seed)
    net = original.newnet("TQD")
    theta = pack(net).repeat(p, 1).to(device)
    r = Replicas(theta, data, constants(net, device))
    bias = corrections(data[0].size(1), device)
    best_state = theta.clone()
    del theta, data
    rates = np.full(p, .001)
    best = np.full(p, np.inf)
    plateau = best.copy()
    bad, at = np.zeros(p, int), np.zeros(p, int)
    trace = [[] for _ in tasks]
    active = np.arange(p)
    finished = np.zeros(p, bool)
    if use_graph:
        r.capture()
    print("Grouped TQD", seed, p, "prepared in", round(time.perf_counter()-start, 2), flush=True)
    for ep in range(1, EPOCHS+1):
        r.epoch(rates[active], bias[ep-1])
        preds = r.validation()
        scores = np.full(p, np.inf)
        scores[active] = [objectives[k](pred) for k, pred in zip(active, preds)]
        assert np.isfinite(scores[active]).all()
        schedule(rates, plateau, bad, scores)
        improved = (scores < best) & ~finished
        best[improved], at[improved] = scores[improved], ep
        with torch.no_grad():
            has_gain = torch.as_tensor(improved[active], device=device)
            best_state = torch.where(has_gain[:, None], r.theta, best_state)
        for row, k in enumerate(active):
            if finished[k]:
                continue
            trace[k].append(float(scores[k]))
            if ep-at[k] >= 40 or ep == EPOCHS:
                path = destination / original.ckpt(tasks[k]).name
                obj = dict(state=state(best_state[row]), task=tasks[k], score=trace[k], best=int(at[k]),
                           engine="independent float32 batched CUDA", group_size=p)
                assert int(np.argmin(trace[k]))+1 == int(at[k])
                temp = path.with_suffix(".partial")
                torch.save(obj, temp)
                temp.replace(path)
                finished[k] = True
        left = (~finished).sum()
        if ep in (1, 10) or ep % 25 == 0 or not left:
            print(seed, "epoch", ep, "remaining", int(left), "elapsed", round(time.perf_counter()-start, 1),
                  "peak MB", int(torch.cuda.max_memory_allocated()/1.e6), flush=True)
        if not left:
            break
        if left <= .55*len(active) and len(active) >= 16:
            ids = np.flatnonzero(~finished[active])
            r = r.subset(ids)
            best_state = best_state[torch.as_tensor(ids, device=device)]
            active = active[ids]
            if use_graph:
                r.capture()


def train_all(tasks, destination):
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        for task in tasks:
            original.train(task, destination=destination)
        return
    for seed in original.SEEDS:
        todo = [t for t in tasks if t[-1] == seed and not (destination / original.ckpt(t).name).exists()]
        for start in range(0, len(todo), 246):
            train_group(todo[start:start+246], destination)
            torch.cuda.empty_cache()
