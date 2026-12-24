"""Post-processing only. Exact decomposition and matched three-coefficient ablations."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

from exp.exp_lead_distance import ref, load, check_hash, HORIZONS
from exp.exp_lead_distance_report import read, save, compare, KEY
from exp.exp_calibration_attribution import parts


def run(out):
    analysis=load(out,"analysis")
    check_hash(out/"verified.json",analysis["audit"])
    for name in ("per_seed.csv","manifest.csv"):
        check_hash(out/name,analysis["files"][name])
    scores=read(out,"per_seed")
    scores=scores[scores.scope.isin(["aggregate","direct"])]
    matched=compare(scores,["horizon","scope"],("vary_bg",),model="vary_loc")
    save(out,"matched_slopes",matched)
    sq=compare(scores,["horizon","scope"],("inverse","linear","constant"),model="sqrt")
    save(out,"sqrt_comparison",sq)
    parts_all=[]
    for tag in read(out,"manifest").itertuples():
        file=out/"windows"/tag.file
        check_hash(file,tag.sha256)
        with np.load(file) as a:
            y=a["truth"].astype(float)
            for v in ("inverse","constant","fixed","reverse","TQD","sqrt","linear"):
                measures=parts(y,a[v].astype(float))
                parts_all.append(dict(dataset=tag.dataset,horizon=tag.horizon,seed=tag.seed,
                                      variant=v,**measures))
    frame=pd.DataFrame(parts_all)
    keys=KEY+["variant"]
    ref_scores=scores[scores.scope=="aggregate"].set_index(keys)
    z=frame.set_index(keys)
    for v,n in ((z.AE_after,"NMAE"),(np.sqrt(z.SE_after),"NRMSE")):
        np.testing.assert_allclose(v,ref_scores.loc[v.index,n],rtol=1e-5,atol=1e-7)
    save(out,"averaging_seed",frame)
    avg=pd.concat([d.groupby(["dataset","horizon","variant"],as_index=False)[list(measures)].mean()
                   for d in (frame,frame.assign(dataset="mean"))])
    save(out,"averaging",avg)
    results=[]
    for (ds,h),p in avg.groupby(["dataset","horizon"]):
        q=p.set_index("variant")[list(measures)]
        for item in ("constant","fixed","TQD","reverse"):
            for label in ("AE","SE"):
                delta=100*(q.loc[item]-q.loc["inverse"])/q.loc[item,label+"_after"]
                raw=float(delta[label+"_before"])
                extra=-float(delta[label+"_cancel"])
                net=float(delta[label+"_after"])
                np.testing.assert_allclose(raw+extra,net,rtol=1.e-10,atol=1.e-10)
                results.append(dict(dataset=ds,horizon=h,control=item,loss=label,raw_gain=raw,
                                    extra_cancellation=extra,net_gain=net))
    save(out,"averaging_changes",pd.DataFrame(results))
    files=("averaging_seed","averaging","averaging_changes","matched_slopes","sqrt_comparison")
    ref.write_json(out/"supplement.json",dict(source=ref.sign(Path(__file__)),analysis=ref.sign(out/"analysis.json"),
                   files={k+".csv":ref.sign(out/(k+".csv")) for k in files}))
    print("Verified",len(parts_all),"forecast error decompositions")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",type=Path,default=ref.ROOT/"results"/"leadspec_lead_study")
    run(p.parse_args().output_dir)
