"""Run extra temporal baselines against the saved clean TQD experiment.

python run_train.py --mode leadspec-temporal --device cpu
"""
import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch
from filelock import FileLock

from configs import LeadSpecBackbonesConfig as core, LeadSpecTemporalConfig as config
from exp import exp_leadspec_backbone_train as trainer
from exp.exp_leadspec_backbones import plan as original_plan, device_name
from exp.exp_leadspec_backbone_report import describe, main_tex, table_csv, write_text
from modules.LeadSpecTemporal import make_temporal


def plan(smoke=False):
    reference, base, _ = original_plan(False)
    files = ["configs/LeadSpecTemporalConfig.py", "modules/LeadSpecTemporal.py",
             "exp/exp_leadspec_temporal.py", "layers/Transformer_Enc.py"]
    files.extend("baselines/"+name+".py" for name in config.MODELS)
    sources = {name: hashlib.sha256((core.ROOT/name).read_text(encoding="utf-8-sig").encode()).hexdigest()
               for name in files}
    seeds = core.SEEDS[:1] if smoke else core.SEEDS
    protocol = dict(reference=reference, replay=base["replay"], sources=sources,
                    smoke=smoke, seeds=list(seeds), networks=list(core.DATASETS),
                    horizons=list(core.HORIZONS), history=core.HISTORY, splits=list(core.SPLITS),
                    metrics=base["metrics"], training=core.TRAIN, common=core.MODEL_CONFIG,
                    models=list(config.MODELS), options=config.OPTIONS, paired=[])
    key = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    jobs = [(name, ds, h, seed) for name in config.MODELS for h in core.HORIZONS
            for ds in core.DATASETS for seed in seeds]
    return key, protocol, jobs


@contextmanager
def temporal_factory():
    # This isolated single-worker mode reuses the original training code byte-for-byte.
    # Its source is signed by the previous study and must remain replayable.
    previous = trainer.make_backbone
    try:
        trainer.make_backbone = make_temporal
        yield
    finally:
        trainer.make_backbone = previous


def verify_existing(protocol):
    saved = core.OUTPUT / "full"
    info = json.loads((saved / "protocol.json").read_text(encoding="utf8"))
    if info["signature"] != protocol["reference"]:
        raise ValueError("Incompatible reference study")
    for name in (*config.EXISTING, "TQD"):
        for ds in core.DATASETS:
            for h in core.HORIZONS:
                for s in core.SEEDS:
                    trainer.check_job(saved, (name, ds, h, s), protocol["reference"])


def summarize(out, key, protocol, jobs, verify_only=False):
    """Only include a model after its two networks and horizons are complete."""
    missing = [j for j in jobs if not (trainer.folder(out, j)/"complete.json").is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} missing jobs, beginning with {missing[0]}")
    rows = []
    scores = {}
    seeds = protocol["seeds"]
    smoke = protocol["smoke"]
    models = list(config.MODELS)
    if not smoke:
        models += list(config.EXISTING)+["TQD", "TQD + LeadSpec"]
    for name in models:
        label = "TQD" if name == "TQD + LeadSpec" else name
        field = "calibrated" if name == "TQD + LeadSpec" else "base"
        extra = name in config.MODELS
        source = out if extra else core.OUTPUT/"full"
        signature = key if extra else protocol["reference"]
        for h in core.HORIZONS:
            for ds in core.DATASETS:
                samples = []
                for seed in seeds:
                    job = (label, ds, h, seed)
                    item = trainer.check_job(source, job, signature, deep=extra)
                    values = item["metrics"][field]
                    samples.append(values)
                    rows.append(dict(model=name, dataset=ds, horizon=h, seed=seed, **values))
                scores[ds,h,name] = describe(ds,h,name,samples)
            totals = {m: mean(scores[ds,h,name][m] for ds in core.DATASETS) for m in core.METRICS}
            scores["mean",h,name] = dict(dataset="mean",horizon=h,model=name,seeds=len(seeds),**totals)
    if verify_only:
        print("Verified temporal jobs:",len(jobs))
        return
    table_csv(out/"per_seed.csv", rows)
    export = [{k:r[k] for k in ("model","dataset","horizon","seeds",*core.METRICS)}
              for r in scores.values()]
    table_csv(out/"scores.csv", export)
    if not smoke:
        write_text(out/"Table_II.tex", main_tex(scores,False,(*config.EXISTING,*config.MODELS)))
    trainer.write_json(out/"verified.json",dict(signature=key,extra_jobs=len(jobs),
                       models=models,smoke=smoke,targets_per_seed=600,split="clean [2400,3000)"))
    print("Smoke check only, not paper results." if smoke else "Verified final report: "+str(out))


def run(args):
    torch.set_num_threads(1)
    stage = args.study_stage
    smoke = stage == "smoke"
    out = Path(args.output_dir).resolve()/("smoke" if smoke else "full")
    key, protocol, jobs = plan(smoke)
    print("Temporal baselines:",protocol["models"],"jobs:",len(jobs),"out:",out,flush=True)
    if stage == "plan":
        print(json.dumps(protocol, indent=2))
        return
    if not smoke:
        verify_existing(protocol)
    out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out/"temporal.lock"), timeout=0):
        path = out/"protocol.json"
        expected = dict(signature=key,protocol=protocol)
        if path.exists():
            if json.loads(path.read_text(encoding="utf8")) != expected:
                raise ValueError("Different experiment in output directory")
        elif stage in ("report","verify"):
            raise FileNotFoundError(path)
        else:
            trainer.write_json(path,expected)
        if stage in ("report","verify"):
            return summarize(out,key,protocol,jobs,stage=="verify")
        device = device_name(args.device)
        def update(stage, completed, current=None, **kwargs):
            trainer.write_json(out/"status.json", dict(pid=os.getpid(), stage=stage,
                time=datetime.now().isoformat(timespec="seconds"), device=device, total=len(jobs),
                completed=completed, current=current, **kwargs))
        completed=0
        job=None
        try:
            with temporal_factory():
                for job in jobs:
                    update("running",completed,job)
                    state=trainer.run_job(out,job,device,smoke,key)
                    completed+=1
                    print(f"[{completed}/{len(jobs)}]",*job,state,flush=True)
            update("verifying",completed)
            summarize(out,key,protocol,jobs)
            update("complete",completed)
        except BaseException as exc:
            update("interrupted",completed,job,error=repr(exc))
            raise
