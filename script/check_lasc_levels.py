"""Post-hoc scale checks. Run after single-full-report. No changes to the model or evaluation set."""
import csv
from pathlib import Path
import numpy as np


def read(stem):
    with (p/(stem+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


root = Path(__file__).resolve().parents[1]
p = root / "results" / "lasc_single_full"


def main():
    out=[]
    files={'abilene':'datasets/Abilene/Abilene_12_12_3000.csv','geant':'datasets/Geant/Geant_23_23_3000.csv'}
    data={ds:np.loadtxt(root / f,delimiter=',') for ds,f in files.items()}
    for row in read('per_path'):
        if row['horizons']!='all':continue
        ds,col=row['ds'],int(row['col'])
        z=data[ds][:,col]
        train,valid,test=[x[x>0] for x in (z[:2100],z[2100:2400],z[2400:])]
        tr=np.mean(train)
        v=np.median(valid)/np.median(train)
        series=[]
        for seed in range(2026,2031):
            with np.load(p/'cases'/f'{ds}_{col}_96_100_TQD_{seed}.npz') as q:
                m=q['mask'][:-19]
                y,t,f,g,s=[q[k][:-19][m] for k in ('truth','temporal','spectral','gate','single_gate')]
                series.append([t.mean()/y.mean(),f.mean()/y.mean(),s.mean()/y.mean(),g.mean()])
        t,f,s,g=np.mean(series,0)
        out.append(dict(**row,train_mean=tr,val_mean_ratio=np.mean(valid)/tr,test_mean_ratio=np.mean(test)/tr,
                        val_median_ratio=v,test_median_ratio=np.median(test)/np.median(train),
                        H20_T_mean_ratio=t,H20_F_mean_ratio=f,H20_single_mean_ratio=s,H20_gate_mean=g,
                        NMAE_increase=float(row['NMAE'])-float(row['T_NMAE'])))
    out.sort(key=lambda r:-r['NMAE_increase'])
    with (p/'scale_check.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for label,fl in [('low',lambda v:v<.1),('other',lambda v:v>=.1)]:
        group=[r for r in out if fl(r['val_median_ratio'])]
        print(label,len(group),sum(r['ds']=='geant' for r in group),np.mean([[float(r[k]) for k in ('T_NMAE','NMAE','T_NRMSE','NRMSE')] for r in group],0))
    for r in out[:4]: print(r['ds'],r['col'],[round(float(r[k]),6) for k in ('val_median_ratio','test_mean_ratio','H20_F_mean_ratio','T_NMAE','NMAE')])


if __name__ == "__main__":
    main()
