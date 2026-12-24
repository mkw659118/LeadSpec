"""CPU microbenchmark on the same 32 validation windows. Times exclude setup and disk I/O."""
import csv
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from exp import exp_pgsc_compact as compact
from exp import exp_pgsc_main as old
from exp import exp_pgsc_lite as lite
from exp.exp_pgsc_folds import block


@torch.inference_mode()
def benchmark():
    torch.set_num_threads(1)
    old_config = old.locked()
    lite_config = lite.locked()
    config = json.loads(compact.LOCK.read_text(encoding="utf8"))
    log = []
    for ds,h in compact.PAIRS:
        job = ds,h,2026
        w,net,_ = old.frozen(job)
        x,s,_,_ = block(w,2100,2400,w.factor)
        x,s = x[:32],s[:32]
        starts,q = old.time_grid(2100,32,h)
        tqd = lambda: old.main.predict(net,x,s,q).double()
        base = tqd()
        prev = old.restore(job,old_config)
        two = lite.restore(job,lite_config)
        nine = compact.restore(config,job,"nine")
        six = compact.restore(config,job,"six")
        calls = {"PGSC":lambda t:prev(x,s,t,starts,q)["prediction"],
                 "PGSC-Lite":lambda t:two(x,s,t),
                 "PGSC-9":lambda t:nine(x,s,t,starts,q),
                 "PGSC-6":lambda t:six(x,s,t,starts,q)}
        for name,fn in calls.items():
            for _ in range(12):
                fn(tqd())
        for mode in ["calibrator","end_to_end"]:
            names = list(calls)
            times = {k:[] for k in names}
            for repeat in range(12):
                for name in names:
                    fn = calls[name]
                    start = perf_counter_ns()
                    for _ in range(50):
                        fn(tqd() if mode=="end_to_end" else base)
                    times[name].append((perf_counter_ns()-start)/50000)
                names = names[1:]+names[:1]
            for name,vals in times.items():
                log.append(dict(dataset=ds,horizon=h,seed=2026,mode=mode,model=name,
                                batch=32,threads=1,repeats=12,calls=50,median_us=median(vals)))
    dest = compact.OUT/"diagnostic"
    dest.mkdir(exist_ok=True)
    with (dest/"timing.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=log[0].keys())
        wr.writeheader()
        wr.writerows(log)
    for h in (5,20):
        for mode in ("calibrator","end_to_end"):
            avg = {m:sum(r["median_us"] for r in log if r["model"]==m and r["horizon"]==h and r["mode"]==mode)/2
                   for m in calls}
            print(h,mode,{k:round(v,2) for k,v in avg.items()},
                  "6 vs full time reduction (%)",round(100*(1-avg["PGSC-6"]/avg["PGSC"]),2))


if __name__=="__main__":
    benchmark()
