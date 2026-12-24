"""Diagnostics only. No parameter or prediction changes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from script.describe_leadspec_arc import detail
DIR=ROOT/'results/leadspec_shared'
OLD=ROOT/'results/leadspec_verified'
ARC=ROOT/'results/leadspec_arc'


def cancellation():
    rows=[]
    for h in (5,20):
        for ds in ('abilene','geant'):
            for seed in range(2026,2036):
                tag=f'{ds}_H{h}_seed{seed}.npz'
                with np.load(OLD/'windows'/tag) as ar, np.load(ARC/'windows'/tag) as prior, np.load(DIR/'predictions'/tag) as nxt:
                    truth=ar['truth']
                    pred={'TQD':ar['TQD'],'published_config':prior['LeadSpec-ARC'],
                          **{k:nxt[k] for k in ('candidate','old_fixed','coef','dynamic','local_only','level_only')}}
                    for k,p in pred.items():
                        rows.append([ds,h,seed,k,*detail(truth,p)])
    table=pd.DataFrame(rows,columns=['dataset','horizon','seed','variant','before_abs','cancel_abs','after_abs',
                                     'before_sq','cancel_sq','after_sq'])
    table.to_csv(DIR/'decomposition_per_seed.csv',index=False)
    mean=table.groupby(['horizon','variant'])[list(table.columns[4:])].mean()
    agg=pd.read_csv(DIR/'scores.csv').set_index(['horizon','variant'])
    np.testing.assert_allclose(mean['after_abs'],agg.loc[mean.index,'NMAE'],rtol=0.,atol=1e-6)
    mean.to_csv(DIR/'decomposition.csv')


def bootstrap():
    # Same whole-week indices across variants, seeds, and both horizons.
    src=pd.read_csv(DIR/'weeks.csv')
    rng=np.random.default_rng(20261216)
    weeks=sorted(src.week.unique())
    assert len(weeks)==19
    mult=rng.multinomial(len(weeks),np.full(len(weeks),1./len(weeks)),size=10000)
    methods=['candidate','published_config','TQD','old_fixed','coef','dynamic','joint','level_only','local_only']
    results=[]
    for h in [5,20]:
        stats={}
        for k in methods:
            a=src[(src.variant==k)&(src.horizon==h)].sort_values(['week','seed'])
            assert list(a.week.unique())==weeks
            temp=a[['sa','ss','sya','sys']].to_numpy().reshape(len(weeks),10,4)
            def metric(t):
                return np.stack([t[...,0]/(t[...,2]+1.e-8),np.sqrt(t[...,1])/(np.sqrt(t[...,3])+1.e-8)],axis=-1).mean(1)
            sampled=(mult@temp.reshape(len(weeks),-1)).reshape(len(mult),10,4)
            stats[k]=metric(np.concatenate([temp.sum(0,keepdims=True),sampled],axis=0))
        for k in methods[1:]:
            gains=100*(1-stats['candidate']/stats[k])
            for i,measure in enumerate(['NMAE','NRMSE']):
                low,hi=np.quantile(gains[1:,i],[.025,.975])
                results.append(dict(horizon=h,control=k,metric=measure,gain=gains[0,i],lo=low,hi=hi))
    df=pd.DataFrame(results)
    df.to_csv(DIR/'weekly_ci.csv',index=False)
    print(df[df.control.isin(['published_config','old_fixed','coef'])].round(4).to_string(index=False))

if __name__=="__main__":
    cancellation()
    bootstrap()

