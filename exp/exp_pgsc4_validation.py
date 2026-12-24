"""Replay the locked one-factor sweeps on the pre-test validation interval.
Used to qualify sensitivity plots. Never modifies fitted coefficients or defaults.
"""
import json
import numpy as np
import torch

from exp import exp_pgsc4 as p
from exp.exp_pgsc4_collect import K, OUT, meanstd, save, read, sweep


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    p.verify_reference()
    cfg = json.loads(p.LOCK.read_text(encoding="utf8"))
    assert cfg["sources"]==p.fingerprint()
    old = {(r["dataset"],int(r["horizon"]),int(r["seed"]),r["variant"]):
            np.array(json.loads(r["coefficients"])) for r in p.read(p.prior.OUT/"coefficients.csv")}
    records = []
    for ds,h,raw in p.data_all():
        if raw is None:
            data = p.prior.old.main.dataset(ds,h)
            scale = data.factor
            x,s,y,mask = p.prior.block(data,2100,2400,scale)
            # Original observation gaps in validation exclude invalid targets.
            *_,average = p.six.alignment(mask,h,h)
            idx = torch.arange(len(y))+2100
            saved = [p.prior.old.main.load((ds,h,seed)) for seed in p.SEEDS]
            nets = []
            for r in saved:
                net = p.prior.old.main.newnet("TQD").eval()
                net.load_state_dict(r["tqd"])
                nets.append(net)
            six = p.six.model_for(saved[0]["phase"],p.prior.PERIOD[ds],96)
            assert idx[-1]+h==2400
        else:
            w = p.water
            saved = w.load(ds,h,3)
            nets = [w.decode(flat) for flat in saved["params"]]
            scale = saved["scale"]
            origins = w.grid(w.TRAIN,w.TEST,h)
            assert origins[-1]+h<=w.TEST
            x,s,y = w.windows(raw,origins,h,scale)
            idx = torch.from_numpy(origins)
            phase = p.prior.LASCFusion(24).fit(raw[:w.TRAIN]/scale,np.ones(w.TRAIN,dtype=bool))
            six = p.six.model_for(phase.coef,24,w.L)
        model = p.PGSC4(x.shape[1])
        q = torch.arange(1,h+1).float()
        a = p.candidates(x,q,model)
        b = p.six.bands(six,x,s,idx,h)
        dtype = "f" if raw is None else "d"
        truth = (y*scale).astype(dtype)
        for seed,net in zip(p.SEEDS,nets):
            base = net(x,s,q)[0].double()
            weights = cfg["jobs"][p.code(ds,h,seed)]["weights"]
            z = p.predict(x,s,base,q,model,weights,a,True)
            results = {"TQD":base.numpy()}
            for k in (p.LABEL,*p.SWEEP):
                results[k] = z[k]
                v = "PGSC-6" if k==p.LABEL else k
                cues = p.six.design(b,base.numpy(),s,v)
                results["6_"+v if v!="PGSC-6" else v] = np.maximum(0.,base.numpy()+cues@old[ds,h,seed,v])
            for label,value in results.items():
                pred = (value*scale).astype(dtype)
                if raw is None:
                    observed = average(truth).astype("f")
                    scores = p.prior.metrics(observed,average(pred).astype("f"))
                    count = len(observed)
                else:
                    scores = p.prior.score(ds,truth,pred)
                    count = truth.size
                records.append(dict(dataset=ds,horizon=h,seed=seed,variant=label,
                                    targets=count,**p.prior.vals(scores)))
    assert len(records)==2300
    p.prior.save(OUT/"validation_per_seed.csv",records)
    raw = read("validation_per_seed")
    summary = meanstd(raw,["dataset","horizon","variant"],K)
    save("validation_sensitivity",sweep(summary))
    network = raw[raw.dataset.isin(p.prior.PERIOD)].groupby(
        ["horizon","seed","variant"],sort=False)[K].mean().reset_index()
    avg = meanstd(network,["horizon","variant"],K)
    save("network_validation_sensitivity",sweep(avg))
    print(avg[(avg.horizon==5)&(avg.variant.isin(["TQD","PGSC-4","PGSC-6",*p.SWEEP]))].round(6).to_string(index=False))


if __name__=="__main__":
    run()
