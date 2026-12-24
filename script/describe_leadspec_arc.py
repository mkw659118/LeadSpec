"""Explain changes after averaging, using existing saved predictions only."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/leadspec_verified"
NEW = ROOT / "results/leadspec_arc"


def detail(truth, prediction):
    n,h = truth.shape
    idx = (np.arange(n)[:, None] + np.arange(h)).ravel()
    def pool(z):
        return np.bincount(idx, weights=z.ravel()) / np.bincount(idx)
    y = pool(truth.astype('d'))
    residual = prediction.astype('d') - truth
    base = pool(abs(residual)).sum() / (abs(y).sum() + 1.e-8)
    after = abs(pool(residual)).sum() / (abs(y).sum() + 1.e-8)
    before_sq = pool(residual**2).sum() / (np.linalg.norm(y)+1.e-8)**2
    after_sq = (pool(residual)**2).sum() / (np.linalg.norm(y)+1.e-8)**2
    return [base, base-after, after, before_sq, before_sq-after_sq, after_sq]


def compute():
    records=[]
    for h in (5,20):
        for ds in ('abilene','geant'):
            for s in range(2026,2036):
                tag = f'{ds}_H{h}_seed{s}.npz'
                with np.load(NEW/'windows'/tag,allow_pickle=False) as new, np.load(OLD/'windows'/tag,allow_pickle=False) as old:
                    for src,k in [(new,'LeadSpec-ARC'),(old,'TQD'),(old,'LeadSpec')]:
                        records.append((ds,h,s,k,*detail(old['truth'],src[k])))
    target = NEW/'analysis'
    target.mkdir(exist_ok=True)
    with (target/'aggregation.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dataset','H','seed','method','before_abs','cancel_abs','after_abs','before_sq','cancel_sq','after_sq'])
        w.writerows(records)
    for h in (5,20):
        for k in ('TQD','LeadSpec','LeadSpec-ARC'):
            v=np.array([r[4:] for r in records if r[1]==h and r[3]==k])
            assert v.shape==(20,6)
            print(h,k,np.round(v.mean(0),6))

if __name__=='__main__':
    compute()
