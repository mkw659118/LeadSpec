"""One-time local export of verified TQD windows and the unmodified reference series."""
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    # Only this export needs the archive on the original workstation.
    # The portable package already contains the output of this function.
    from exp import exp_leadspec_arc as arc
    from exp import exp_datp_main as main
    from exp.exp_pgsc_folds import prefix
    ctx = arc.context()
    reference = cfg.ROOT / "results" / "leadspec_shared"
    spec = json.loads((reference / "locked.json").read_text(encoding="utf8"))
    if spec["chosen"]["candidate"] != ["weight", "arc", True, cfg.C, cfg.RIDGE]:
        raise ValueError("Expected the frozen shared LeadSpec configuration.")
    with (reference / "scores_per_seed.csv").open(encoding="utf-8-sig") as f:
        scores = {(r["dataset"], int(r["horizon"]), int(r["seed"]), r["variant"]):
                  [float(r[k]) for k in cfg.METRICS] for r in csv.DictReader(f)}
    out = cfg.INPUT
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        manifest = json.loads((out/"manifest.json").read_text(encoding="utf8"))
        if not all(digest(out/key) == val for key, val in manifest["files"].items()):
            raise ValueError("Invalid replay inputs. Preserve the directory and restore a clean copy.")
        print("Using existing verified inputs:", out, flush=True)
        return
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "replay"
        stage.mkdir()
        for ds in cfg.DATASETS:
            if digest(main.input_path(ds)) != cfg.DATA_HASH[ds]:
                raise ValueError("Wrong original CSV for " + ds)
            shutil.copyfile(main.input_path(ds), stage/(ds+".csv"))
            for h in cfg.HORIZONS:
                data = main.dataset(ds, h)
                weights = arc.read(reference/("weights_%s_H%d.json" % (ds,h)))["candidate"]
                for index,seed in enumerate(cfg.SEEDS):
                    job = (ds,h,seed)
                    with arc.load_grid(ds,h,seed,ctx) as ar:
                        parts = dict(base=ar["TQD"], truth=ar["truth"])
                    for cut,_ in cfg.FOLDS:
                        path = arc.fold_path(job,cut)
                        arc.assert_hash(path,ctx["fold_inputs"])
                        ck = torch.load(path,map_location="cpu",weights_only=True)
                        if ck["key"][:2] != (job,cut) or ck["scale"] != prefix(data,cut).factor:
                            raise ValueError("Fold metadata mismatch: "+str(path))
                        parts["oof_%d"%cut] = ck["pred"].numpy()
                    parts["coef"] = np.array(weights[index])
                    parts["metrics"] = np.array([scores[job+(v,)] for v in ("TQD","candidate")])
                    np.savez_compressed(stage/("%s_H%d_seed%d.npz"%job), **parts)
        meta = {"source":"verified clean TQD rolling windows and training-only expanding folds",
                "files":{q.name:digest(q) for q in sorted(stage.iterdir())}}
        (stage/"manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
        stage.rename(out)
    print("Portable inputs:",out,flush=True)
