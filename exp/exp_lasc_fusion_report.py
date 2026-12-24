"""Paired macro averages on the existing lead-study paths."""
import numpy as np

from exp.exp_lasc_fusion import write, LENGTHS, PRIMARY
from exp.exp_lasc_leads_report import boot_indices
from exp.exp_lead_results import path_scores


def report(rows):
    summary, paired, paths = [], [], []
    for cohort in ("all", "original", "extra"):
        for ds in ("all", "abilene", "geant"):
            for h in ("all", *LENGTHS):
                sel = [r for r in rows if (cohort == "all" or r["cohort"] == cohort)
                       and (ds == "all" or r["ds"] == ds) and (h == "all" or r["h"] == h)]
                keys, scores = path_scores(sel)
                info = dict(cohort=cohort, ds=ds, h=h, n=len(keys))
                assert len(keys) == (40 if cohort == "all" else 20) // (1 if ds == "all" else 2)
                idx = boot_indices(keys)
                for name, vals in scores.items():
                    mae, rmse = vals.mean(0)
                    g = 100 * (1 - vals.mean(0) / scores["base"].mean(0))
                    summary.append(dict(**info, model=name, NMAE=mae, NRMSE=rmse,
                                        NMAE_gain_pct=g[0], NRMSE_gain_pct=g[1]))
                    if cohort == ds == "all":
                        for (network, col), (v, r) in zip(keys, vals):
                            paths.append(dict(ds=network, col=col, h=h, model=name, NMAE=v, NRMSE=r))
                    if cohort == ds == h == "all":
                        print(name, np.round(vals.mean(0), 8), "gains %", g.round(4), flush=True)
                    if name == PRIMARY:
                        continue
                    delta = vals - scores[PRIMARY]
                    wins = int((delta > 0).all(1).sum())
                    ci = np.quantile(delta[idx].mean(1), [.025, .975], axis=0)
                    for j, label in enumerate(("NMAE", "NRMSE")):
                        paired.append(dict(**info, candidate=PRIMARY, reference=name, metric=label,
                                           gain=delta[:, j].mean(), gain_pct=100 * delta[:, j].mean()/vals[:, j].mean(),
                                           ci_low=ci[0, j], ci_high=ci[1, j],
                                           better=int((delta[:, j] > 0).sum()), both_better=wins))
    write("summary", summary)
    write("paired", paired)
    write("per_path", paths)
