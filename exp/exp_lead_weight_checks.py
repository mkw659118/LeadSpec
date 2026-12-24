"""Equal-size ablations and target-averaging diagnostics using saved windows only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from configs.LeadSpecConfig import DATASETS, HORIZONS
from configs.LeadWeightConfig import ALL,SHAPES,ablations
from exp.exp_lead_weight import read,save,load,check_hash,KEY,ERR,ref
from exp.exp_lead_weight_report import windows
from exp.exp_calibration_analysis import counts,boot,INTERVALS
from exp.exp_calibration_attribution import parts


def run(out):
    analysis = load(out,"analysis")
    check_hash(out/"verified.json",analysis["verified"])
    for key in ("per_seed.csv","manifest.csv"):
        check_hash(out/key,analysis["files"][key])
    for row in read(out,"manifest").itertuples():
        check_hash(out/"windows"/row.file,row.sha256)
    scores = read(out,"per_seed")
    paired,averaging = [],[]
    for h in HORIZONS:
        grids = {}
        for ds in DATASETS:
            y,p = windows(out,ds,h,"clean")
            for name in SHAPES:
                for seed,pred in zip(ref.SEEDS,p[ALL.index(name)]):
                    values = parts(y,pred)
                    averaging.append(dict(dataset=ds,horizon=h,variant=name,seed=seed,**values))
            ag = ref.prior.aggregate
            grids[ds] = (ag(y).astype(float)[:,None],
                         np.asarray([[ag(a) for a in row] for row in p],float)[:,:,:,None])
        for block in INTERVALS:
            by = {ds:boot(*g,counts(600,block,ds,HORIZONS[0])) for ds,g in grids.items()}
            for ds,q in [*by.items(),("mean",np.mean(list(by.values()),axis=0))]:
                sub = scores[(scores.horizon==h)&(scores.condition=="clean")]
                if ds!="mean":
                    sub = sub[sub.dataset==ds]
                s = sub.set_index(["variant",*KEY])[ERR].sort_index()
                for name in SHAPES:
                    ab = ablations(name)
                    # Both retain both residuals and cost three fitted scalars.
                    vary_local,vary_bg = ab["freeze_background"],ab["freeze_local"]
                    a,b = s.loc[vary_local],s.loc[vary_bg]
                    wins = int((a<b).all(1).sum())
                    gain = 100*(1-q[:,ALL.index(vary_local)]/q[:,ALL.index(vary_bg)])
                    np.testing.assert_allclose(gain[0],100*(1-a.mean()/b.mean()),atol=1.e-9)
                    lo,hi = np.quantile(gain[1:],[.025,.975],axis=0)
                    paired.append(dict(dataset=ds,horizon=h,shape=name,block=block,
                                       vary_local=vary_local,vary_background=vary_bg,pairs=len(a),both=wins,
                                       NMAE_pct=gain[0,0],NMAE_lo=lo[0],NMAE_hi=hi[0],
                                       NRMSE_pct=gain[0,1],NRMSE_lo=lo[1],NRMSE_hi=hi[1]))
    save(out,"equal_coefficients",pd.DataFrame(paired))
    frame = pd.DataFrame(averaging)
    match = scores.query("condition=='clean'").set_index(KEY+["variant"])
    measured = frame.set_index(KEY+["variant"])
    for label,pred in (("NMAE",measured.AE_after),("NRMSE",np.sqrt(measured.SE_after))):
        np.testing.assert_allclose(pred,match.loc[pred.index,label],atol=1e-7,rtol=1e-5)
    save(out,"averaging_seed",frame)
    avg = pd.concat([f.groupby(["dataset","horizon","variant"],as_index=False)[list(values)].mean()
                     for f in (frame,frame.assign(dataset="mean"))])
    save(out,"averaging",avg)
    names = ("equal_coefficients.csv","averaging.csv","averaging_seed.csv")
    ref.write_json(out/"supplement.json",dict(code=ref.sign(Path(__file__)),analysis=ref.sign(out/"analysis.json"),
                   files={k:ref.sign(out/k) for k in names},forecast_sets=len(frame)))
    print("verified averaging",len(frame),"sets, paired slope comparisons",len(paired))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=ref.ROOT/"results"/"leadspec_weight_study")
    run(parser.parse_args().output_dir)
