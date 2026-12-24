"""Recompute PGSC or PGSC-Lite comparisons from raw windows in the DATP evaluator."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from verify_datp_main import EXPECTED, digest
import csv

OUT = Path(__file__).resolve().parents[1]/"results/pgsc_datp_main"


def rows(stem, out=OUT):
    with (out/(stem+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["dataset"], int(row["horizon"]), int(row["seed"])


def run(src, lite=False, compact=False):
    out = OUT.with_name("pgsc_lite_datp_main") if lite else OUT
    models = ("TQD", "LASC", "PGSC", "PGSC-Lite") if lite else ("TQD", "LASC", "PGSC")
    if compact:
        out = OUT.with_name("pgsc_compact_datp_main")
        models = ("TQD", "LASC", "PGSC", "PGSC-Lite", "PGSC-9", "PGSC-6")
    if any(digest(src/p)!=h for p,h in EXPECTED.items()):
        raise ValueError("DATP source changed")
    sys.path.insert(0,str(src))
    from exp import exp_base, exp_metrics
    if any(Path(m.__file__).resolve()!=(src/name).resolve() for m,name in zip((exp_base,exp_metrics),EXPECTED)):
        raise ValueError("Unexpected evaluator import")
    manifest,pts = rows("manifest",out),rows("predictions",out)
    rep = {(*key(r),r["model"],r["level"]):r for r in rows("per_seed",out)}
    assert len(set(map(key,manifest)))==40 and len(pts)==24000 and len(rep)==80*len(models)
    errors = []
    for i,item in enumerate(manifest):
        job = key(item)
        h = job[1]
        p = out/"windows"/item["predictions"]
        assert digest(p)==item["sha256"]
        part = pts[600*i:600*(i+1)]
        assert all(key(r)==job for r in part)
        cfg = SimpleNamespace(seq_len=96,pred_len=h)
        wrapper = SimpleNamespace(config=cfg)
        with np.load(p) as a:
            for model in models:
                y,z,ix = exp_base.BasicModel.aggregate_series_by_time(
                    wrapper,a["truth"],a[model],np.arange(2400-96,3001-h-96))
                np.testing.assert_array_equal(ix,[int(r["time"]) for r in part])
                np.testing.assert_array_equal(y.ravel(),[float(r["truth"]) for r in part])
                np.testing.assert_array_equal(z.ravel(),[float(r[model]) for r in part])
                for level,truth,pred in [("aggregate",y,z),("direct",a["truth"].ravel(),a[model].ravel())]:
                    measures = exp_metrics.ErrorMetrics(truth,pred,cfg,"test")
                    assert measures["Valid_count"]==truth.size
                    for metric in ("NMAE","NRMSE","COS"):
                        errors.append(abs(measures[metric]-float(rep[(*job,model,level)][metric])))
    if len(errors)!=240*len(models) or max(errors)>1.e-12:
        raise ValueError("Score mismatch: "+str(max(errors)))
    report = dict(status="passed",settings=4,jobs=40,models=len(models),targets=600,metrics=len(errors),
                  max_error=max(errors),official_source=EXPECTED,selection=digest(out/"selection.json"),
                  files={p.name:digest(p) for p in out.glob("*.csv")})
    (out/"verified.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("Verified",len(errors),"DATP scores. Max absolute error",max(errors))


if __name__=="__main__":
    run(Path(sys.argv[1]), lite="--lite" in sys.argv[2:], compact="--compact" in sys.argv[2:])
