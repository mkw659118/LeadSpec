"""Exact same-timestamp error identities, computed only from saved windows.

Run from E:/Memo with python -B -m exp.exp_calibration_attribution.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from exp.exp_calibration_report import ARCHIVE, GRID, KEY, MAIN, NEW, check_hash, load, read, ref, save

NAMES = ("LeadSpec","TQD","parallel","last_only","no_level","no_anchor","hier","incr",
         "hier_raw","hier_reverse","incr_only","incr_shared","incr_reverse")


def parts(y,p):
    """Each of the 600 target timestamps has unit weight before and after averaging."""
    n,h = y.shape
    idx = (np.arange(n)[:,None]+np.arange(h)).ravel()
    count = np.bincount(idx)
    def avg(a):
        return np.bincount(idx,weights=a.ravel())/count
    actual = avg(y)
    e = p-y
    center = avg(e)
    spread = (e.ravel()-center[idx])**2
    sq_scale = np.sum(actual**2)
    abs_scale = np.sum(abs(actual))
    results = {}
    for key,before,cancel,after in (
        ("AE",avg(abs(e)).sum(),(avg(abs(e))-abs(center)).sum(),abs(center).sum()),
        ("SE",avg(e**2).sum(),avg(spread).sum(),(center**2).sum())):
        norm = abs_scale if key=="AE" else sq_scale
        np.testing.assert_allclose(before-cancel,after,rtol=1e-12,atol=1e-12)
        if cancel < -1e-12:
            raise ValueError("Averaging increased a convex loss on identical targets")
        results.update({key+"_before":before/norm,key+"_cancel":cancel/norm,key+"_after":after/norm})
    return results


def run(out):
    info = load(out,"analysis")
    check_hash(out/"verified.json",info["study_verification"])
    for name in ("manifest.csv","per_seed.csv"):
        check_hash(out/name,info["metrics"][name])
    scores = read(out,"per_seed").query("condition=='clean'").set_index(KEY+["variant"])
    manifest = read(out,"manifest").set_index(KEY)
    rows = []
    for ds,h,seed in GRID:
        item = manifest.loc[(ds,h,seed)]
        new,existing = out/"windows"/item.file,ARCHIVE/"windows"/item.file
        check_hash(new,item.sha256)
        check_hash(existing,item.archive_sha256)
        with np.load(new) as a,np.load(existing) as b:
            y = a["truth"].astype(float)
            for m in NAMES:
                row = parts(y,(a if m in NEW else b)[m].astype(float))
                record = scores.loc[ds,h,seed,m]
                np.testing.assert_allclose([row["AE_after"],np.sqrt(row["SE_after"])],
                                           [record.NMAE,record.NRMSE],rtol=1e-5,atol=1e-7)
                rows.append(dict(dataset=ds,horizon=h,seed=seed,variant=m,**row))
    results = pd.DataFrame(rows)
    fields = list(row)
    save(out,"averaging_seed",results)
    summary = pd.concat([frame.groupby(["dataset","horizon","variant"],as_index=False)[fields].mean()
                         for frame in (results,results.assign(dataset="mean"))])
    save(out,"averaging_summary",summary)
    changes = []
    for (ds,h),group in summary.groupby(["dataset","horizon"]):
        z = group.set_index("variant")[fields]
        for m in MAIN:
            for control in NAMES:
                if control==m:
                    continue
                for metric in ("AE","SE"):
                    # Normalize the three changes to the same baseline aggregate risk.
                    denom = z.loc[control,metric+"_after"]
                    diff = 100*(z.loc[m]-z.loc[control])/denom
                    before = float(diff[metric+"_before"])
                    cancel = float(diff[metric+"_cancel"])
                    after = float(diff[metric+"_after"])
                    np.testing.assert_allclose(before-cancel,after,atol=1e-10)
                    changes.append(dict(dataset=ds,horizon=h,model=m,control=control,loss=metric,
                                        delta_before=before,delta_cancel=cancel,delta_after=after))
    save(out,"averaging_delta",pd.DataFrame(changes))
    ref.write_json(out/"attribution.json",dict(analysis_sha256=ref.sign(out/"analysis.json"),
                   code_sha256=ref.sign(Path(__file__)),rows=len(rows),
                   csv={f.name:ref.sign(f) for f in sorted(out.glob("averaging_*.csv"))}))
    print("checked target averaging for",len(rows),"forecast sets",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path, default=ref.ROOT/"results"/"calibration_study")
    run(parser.parse_args().output_dir)
