"""Isolated LeadSpec lead-distance study. Existing H=5/20 jobs are strictly read-only."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from configs.LeadSpecConfig import DATASETS,SEEDS,DEFAULTS,HORIZONS as ARCHIVED
from exp import exp_leadspec as ref
from exp import exp_pgsc_folds as rolling
from exp.exp_lead_weight import archives, check_hash, load

HORIZONS = (5,10,15,20)
EXTRA = tuple(h for h in HORIZONS if h not in ARCHIVED)
TASKS = tuple((ds,h) for h in HORIZONS for ds in DATASETS)
FRESH = [(ds,h,s) for s in SEEDS for h in EXTRA for ds in DATASETS]
WEIGHT_DIR = ref.ROOT/"results"/"leadspec_weight_study"


def protocol():
    return dict(name="LeadSpec lead-distance study",history=96,settings=vars(DEFAULTS),seeds=SEEDS,
        networks=DATASETS,horizons=HORIZONS,archived=ARCHIVED,new=EXTRA,
        train_validation_test=[2100,300,600],calibration_folds=ref.FOLDS,
        data=ref.backbone.HASH,sources=ref.backbone.sources(),folds_code=ref.sign(Path(rolling.__file__)),
        purpose="Test original inverse LeadSpec. Higher H is independently trained using the same architecture. "
                "Compare each h with fixed weights at unchanged DCT and with fixed DCT at unchanged weight family. "
                "Use aggregate and unaggregated scores, and identical origins for comparisons of shared leads.",
        indexing="Permute the weight basis only. Evaluate reversal and all nonzero circular shifts with "
                 "frozen coefficients and after re-fitting four coefficients on the same training blocks.",
        heldout="Re-fit calibration on odds plus endpoint for interpolation. Separately fit on first ceil(H/2) "
                "leads for forward extrapolation. Always compare on excluded steps only. TQD sees the full grid.",
        secondary="Existing linear and sqrt curves as reference. Use all ten paired seeds, no tuning.",
        prior_analyses={k:ref.sign(WEIGHT_DIR/k) for k in ("evaluation.json","analysis.json","plan.json")})


def path(out,job):
    return out/"checkpoints"/(ref.code(*job)+".pt")


def read_job(out,job):
    record = torch.load(path(out,job),map_location="cpu",weights_only=True)
    if record["job"]!=job or record["plan"]!=ref.sign(out/"plan.json") or len(record["folds"])!=3:
        raise ValueError("Stale supplemental checkpoint")
    return record


def train_job(out,job):
    torch.set_num_threads(1)
    ds,h,seed = job
    if h not in EXTRA:
        raise ValueError("Only supplemental horizons may be trained")
    start = time.monotonic()
    dest = path(out,job)
    if dest.exists():
        read_job(out,job)
        return job,0.,0
    w = ref.backbone.dataset(ds,h)
    torch.manual_seed(seed)
    net,at,trace = ref.backbone.train_tqd(w)
    saved = dict(job=job,plan=ref.sign(out/"plan.json"),tqd=net.state_dict(),
                 best=at,val=trace,scale=float(w.factor),folds=[])
    for cut,end in ref.FOLDS:
        train = rolling.prefix(w,cut)
        model,best,epochs = rolling.inner_tqd(train,seed)
        x,s,_,_ = rolling.block(w,cut,end,train.factor)
        with torch.no_grad():
            p = model(x,s,torch.arange(1,h+1).float())[0]
        saved["folds"].append(dict(state=model.state_dict(),pred=p,scale=float(train.factor),
                                   best=best,epochs=epochs,cut=cut,end=end))
    tmp = dest.with_suffix(".partial")
    torch.save(saved,tmp)
    tmp.replace(dest)
    read_job(out,job)
    return job,time.monotonic()-start,len(trace)


def train(out):
    archives()
    plan = protocol()
    if (out/"plan.json").exists():
        if load(out,"plan")!=json.loads(json.dumps(plan)):
            raise ValueError("Inconsistent experiment plan")
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Choose an empty lead-study folder")
        out.mkdir(parents=True,exist_ok=True)
        ref.write_json(out/"plan.json",plan)
    (out/"checkpoints").mkdir(exist_ok=True)
    pending = [j for j in FRESH if not path(out,j).exists()]
    if pending:
        workers = max(1,min(int(os.environ.get("LEADSPEC_WORKERS","3")),len(pending)))
        print("Supplemental H, workers",EXTRA,workers,"remaining",len(pending),flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(train_job,out,j) for j in pending]
            for i,f in enumerate(as_completed(tasks),1):
                j,elapsed,epochs = f.result()
                print(f"{i}/{len(pending)}",ref.code(*j),f"{elapsed:.1f}s",epochs,"outer epochs",flush=True)
    files = {}
    for job in FRESH:
        read_job(out,job)
        files[path(out,job).name] = ref.sign(path(out,job))
    expected = dict(plan=ref.sign(out/"plan.json"),files=files)
    if (out/"training.json").exists() and load(out,"training")!=expected:
        raise ValueError("Changed training checksums")
    ref.write_json(out/"training.json",expected)


def run(config):
    torch.set_num_threads(1)
    stage,out = config.study_stage,Path(config.output_dir)
    if stage=="plan":
        print(json.dumps(protocol(),indent=2))
        return
    if stage in ("full","train"):
        train(out)
    if stage!="train":
        from exp.exp_lead_distance_eval import evaluate,verify
        if stage in ("measure","full"):
            evaluate(out)
        verify(out)
        if stage!="verify":
            from exp.exp_lead_distance_report import report
            report(out)
