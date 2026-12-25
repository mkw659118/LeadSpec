"""Fit each missing split once in this run. Never open historical result directories."""
from __future__ import annotations

import time

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from exp import exp_leadspec_backbone_data as data
from exp.exp_selective_lasc import alignment
from .models import TRANSFER, construct, predict, seed_all
from .common import atomic, describe_job, load_json, save_json, save_npz, sha


def split_plan(name):
    yield "main", *cfg.SPLITS
    if name in TRANSFER:
        for start, end in cfg.FOLDS:
            yield f"fold_{start}", start-cfg.VALID_LENGTH, start, end


def chunks(n, batch):
    """Keep a singleton final example even with a BatchNorm backbone."""
    i = 0
    while i < n:
        end = min(i+batch, n)
        if n-end == 1 and batch > 2:
            end -= 1
        yield slice(i, end)
        i = end


@torch.no_grad()
def infer(net, x, seen, q, device, batch):
    net.eval()
    values = [predict(net, x[b].to(device), seen[b].to(device), q).cpu()
              for b in chunks(len(x), batch)]
    p = torch.cat(values).numpy()
    if p.shape != (len(x), len(q)) or not np.isfinite(p).all():
        raise FloatingPointError("Invalid predictions")
    return p


def learn(args, job, stop, cut, end):
    name, ds, h, seed = job
    seed_all(seed)
    dev = args.device
    opts = args.train
    started = time.monotonic()
    scale = data.scale_at(ds, stop)
    x, y, m = data.training(ds, h, stop, scale)
    seen = data.windows(ds, h, cfg.HISTORY, stop, scale)[1]
    x, seen, y, m = (v.to(dev) for v in (x, seen, y, m))
    xv, sv, yv, mv = data.windows(ds, h, stop, cut, scale)
    *_, avg = alignment(mv, h, h)
    target = avg(yv)
    q = torch.arange(1, h+1, dtype=torch.float32, device=dev)
    b = opts["batch_size"]
    net = construct(name, h, args.widths[name], b, dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=opts["lr"], weight_decay=opts["weight_decay"],
                                 foreach=False)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=opts["lr_patience"],
                                                        factor=opts["lr_decay"])
    best, at, curve = float("inf"), 0, []
    print(f"  start {job} train=[0,{stop}) val=[{stop},{cut}) forecast=[{cut},{end})", flush=True)
    for epoch in range(1, opts["epochs"]+1):
        net.train()
        order = torch.randperm(len(x)).to(dev)
        total = torch.zeros(2, device=dev)
        for i, slc in enumerate(chunks(len(x), b)):
            if args.smoke and i >= 1:
                break
            j = order[slc]
            optimizer.zero_grad(set_to_none=True)
            p = predict(net, x[j], seen[j], q)
            numerator = ((p-y[j]).abs()*m[j]).sum()
            count = m[j].sum()
            loss = numerator/count.clamp_min(1.)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), opts["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            total += torch.stack([numerator.detach(), count])
        val = infer(net, xv, sv, q, dev, args.infer_batch)
        rmse = float(np.mean((avg(val)-target)**2)**.5)
        if not np.isfinite(rmse):
            raise FloatingPointError(f"Nonfinite validation error at epoch {epoch}")
        mae = float(total[0]/total[1].clamp_min(1.))
        curve.append([epoch, mae, rmse, optimizer.param_groups[0]["lr"]])
        sched.step(rmse)
        if rmse < best:
            best, at = rmse, epoch
            # state_dict tensors may alias live parameters; copy every tensor.
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_val = val.copy()
        if epoch == 1 or epoch % 10 == 0 or epoch-at >= opts["patience"]:
            print(f"  epoch={epoch} train_L1={mae:.7g} valid_aligned_RMSE={rmse:.7g} best={at}/{best:.7g}",
                  flush=True)
        if epoch-at >= opts["patience"]:
            break
    del optimizer, sched
    net.load_state_dict(state)
    xt, st, _, _ = data.windows(ds, h, cut, end, scale)
    test = infer(net, xt, st, q, dev, args.infer_batch)
    info = dict(job=list(job), train_end=stop, val_end=cut, end=end, scale=scale,
                epochs=len(curve), best_epoch=at, best_valid_rmse=best, seconds=time.monotonic()-started,
                parameters=sum(p.numel() for p in net.parameters()), device=str(dev),
                curve_columns=["epoch", "train_L1", "valid_aligned_RMSE", "lr"])
    return test, best_val, np.asarray(curve), info, state


def train_job(args, job):
    name, ds, h, seed = job
    folder = args.root/"jobs"/describe_job(*job)
    for key, stop, cut, end in split_plan(name):
        path = folder/key
        finish, output, checkpoint = path/"done.json", path/"pred.npz", path/"best.pt"
        save_model = (name == "TQD" and key == "main") or args.keep_weights
        if finish.is_file():
            meta = load_json(finish)
            if (meta["run"] != args.signature or meta["job"] != list(job) or
                    (meta["train_end"], meta["val_end"], meta["end"]) != (stop, cut, end)):
                raise ValueError(f"Unrelated checkpoint {path}")
            if (output.is_file() and meta["pred_sha256"] == sha(output) and
                    (not save_model or (checkpoint.is_file() and meta["weights_sha256"] == sha(checkpoint)))):
                print(f"  resume OK {job} {key}")
                continue
            print(f"  damaged output: recomputing {path}")
        pred, valid, curve, info, state = learn(args, job, stop, cut, end)
        save_npz(output, forecast=pred, validation=valid, training=curve,
                 scale=info["scale"], first_target=cut, history=cfg.HISTORY)
        if save_model:
            atomic(checkpoint, lambda f: torch.save(state, f), binary=True)
            info["weights_sha256"] = sha(checkpoint)
        del state
        info.update(run=args.signature, pred_sha256=sha(output))
        save_json(finish, info)
        print(f"  done {job} {key} best_epoch={info['best_epoch']} elapsed={info['seconds']:.1f}s", flush=True)
    return folder
