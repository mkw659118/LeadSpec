"""Main entry point: python run_train.py --mode leadspec-backbones."""
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from configs import LeadSpecBackbonesConfig as cfg
from exp.exp_leadspec_backbone_data import check_inputs
from exp.exp_leadspec_backbone_train import run_job, write_json


def plan(smoke):
    # The signature follows the training and calibration sources, not report formatting.
    files=["configs/LeadSpecBackbonesConfig.py","modules/LeadSpecBackbones.py",
           "modules/LeadSpecShared.py","modules/LeadSpecARC.py","layers/LeadSpec.py",
           "exp/exp_leadspec_backbone_data.py","exp/exp_leadspec_backbone_train.py",
           "exp/exp_selective_lasc.py","exp/exp_pgsc6_variants.py",
           "utils/masking.py"]
    files+=["baselines/"+x+".py" for x in cfg.BACKBONES[1:]]
    files+=["layers/"+x+".py" for x in ("Embed","AutoCorrelation","FourierCorrelation",
             "Autoformer_EncDec","Transformer_EncDec","SelfAttention_Family","revin")]
    code={f:hashlib.sha256((cfg.ROOT/f).read_text(encoding="utf-8-sig").encode()).hexdigest()
          for f in files}
    protocol=dict(replay=check_inputs(),code=code,networks=cfg.DATASETS,horizons=cfg.HORIZONS,
                  seeds=cfg.SEEDS[:1] if smoke else cfg.SEEDS,smoke=smoke,
                  training=cfg.TRAIN,architecture=cfg.MODEL_CONFIG,
                  tqd="verified fixed predictions",paired=cfg.CALIBRATED,
                  models=cfg.BACKBONES,history=cfg.HISTORY,splits=cfg.SPLITS,
                  folds=cfg.FOLDS,c=cfg.C,ridge=cfg.RIDGE,
                  metrics="clean, average predictions per target before scoring, then seeds and networks")
    key=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    jobs=[(name,d,h,s) for s in protocol["seeds"] for name in cfg.BACKBONES
          for h in cfg.HORIZONS for d in cfg.DATASETS]
    return key,protocol,jobs


def split_shard(value):
    try:
        i,n=map(int,value.split("/"))
        if not 0<=i<n:
            raise ValueError
    except ValueError:
        raise ValueError("--study-shard expects INDEX/COUNT, e.g. 0/2")
    return i,n


def device_name(value):
    if value=="auto":
        value="cuda" if torch.cuda.is_available() else "cpu"
    dev=torch.device(value)
    if dev.type not in ("cpu","cuda"):
        raise ValueError("Use cpu, cuda, cuda:N or auto")
    if dev.type=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Install CUDA PyTorch or use --device cpu.")
        if dev.index is not None and dev.index>=torch.cuda.device_count():
            raise ValueError("GPU index out of range")
    return str(dev)


def run(args):
    stage=args.study_stage
    if stage=="prepare":
        from script.prepare_leadspec_backbones import prepare
        return prepare()
    if not (cfg.INPUT/"manifest.json").exists():
        raise FileNotFoundError("Missing datasets/LeadSpecReplay. Use the supplied portable package "
                                "or run --study-stage prepare on the original Memo workstation.")
    torch.set_num_threads(1)
    smoke=stage=="smoke"
    out=Path(args.output_dir).resolve()/("smoke" if smoke else "full")
    i,n=split_shard(args.study_shard)
    if stage not in ("full","plan") and n!=1:
        raise ValueError("Only full and plan can be sharded")
    key,protocol,jobs=plan(smoke)
    if n>len(jobs):
        raise ValueError("More shards than jobs")
    todo=jobs[i::n]
    fits=sum(0 if name=="TQD" else 4 if name in cfg.TRANSFER else 1 for name,*_ in todo)
    print("LeadSpec | %s | %d jobs | %d trainable splits | %s" %
          (stage,len(todo),fits,out),flush=True)
    if stage=="plan":
        print(json.dumps({k:v for k,v in protocol.items() if k!="code"},indent=2))
        return
    file=out/"protocol.json"
    if file.exists():
        old=json.loads(file.read_text(encoding="utf8"))
        if old["signature"]!=key or old["protocol"]!=json.loads(json.dumps(protocol)):
            raise ValueError("Inputs or protocol changed. Supply a fresh --output-dir; old runs are preserved.")
    elif stage in ("verify","report"):
        raise FileNotFoundError("No saved protocol at "+str(out))
    else:
        write_json(file,dict(signature=key,protocol=protocol))
    if stage in ("full","smoke"):
        dev=device_name(args.device)
        print("Device:",dev,"workers:",args.workers,"shard:",args.study_shard,flush=True)
        if dev!="cpu" and args.workers!=1:
            raise ValueError("Use one process per GPU. See --study-shard for multi-GPU runs.")
        if args.workers==1:
            for j,job in enumerate(todo,1):
                status=run_job(out,job,dev,smoke,key)
                print("[%d/%d]"%(j,len(todo)),*job,status,flush=True)
        else:
            for k in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
                os.environ[k]="1"
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
                pending={pool.submit(run_job,out,job,dev,smoke,key):job for job in todo}
                for j,f in enumerate(as_completed(pending),1):
                    print("[%d/%d]"%(j,len(todo)),*pending[f],f.result(),flush=True)
        if n!=1:
            print("Shard complete. After all shards finish use --study-stage report.",flush=True)
            return
    from exp.exp_leadspec_backbone_report import report
    return report(out,jobs,key,smoke,verify_only=stage=="verify")
