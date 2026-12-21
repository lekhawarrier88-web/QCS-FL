"""Post-hoc log-only reanalysis of largest-silo experiment; no training.
Run from any directory; all 18 complete runs are retained.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]
def analyze():
    records=[]
    for p in (ROOT/'largest_silo/full').rglob('summary.json'):
        s=json.loads(p.read_text())
        c=pd.read_csv(p.parent/'clients.csv')
        r=pd.read_csv(p.parent/'rounds.csv')
        assert len(c)==100 and len(r)==20 and c.groupby('round').client.nunique().eq(5).all()
        assert c[['delta_coefficient','delta_norm']].ge(0).all().all()
        c['term']=c.delta_coefficient*c.delta_norm
        c['badterm']=c.term*c.corrupted
        z=c.groupby('round').agg(S=('term','sum'),SB=('badterm','sum')).join(r.set_index('round'))
        z['MB']=np.divide(z.SB,z.S,out=np.zeros(len(z)),where=z.S>1e-12)
        assert np.allclose(z.MB,z.corrupt_norm_share,atol=1e-11,rtol=1e-10)
        bad=c[c.corrupted==1]
        assert len(bad)==20 and np.allclose(bad.loc[bad.admitted==0,'term'],0)
        pre=z.loc[z.index<=s['best_round']]
        assert len(pre)==s['best_round']
        margins=[]
        if s['method'] in ('qcs_fl','validation_topk'):
            for _,u in c.groupby('round'):
                v=np.sort(u.score.to_numpy())[::-1]
                margins.append(v[3]-v[4])
                assert v[3]>v[4]
        records.append(dict(method=s['method'],seed=s['seed'],best_round=s['best_round'],
            mean_SB=z.SB.mean(),mean_S=z.S.mean(),mean_MB_pct=100*z.MB.mean(),
            prefix_MB_pct=100*pre.MB.mean(),prefix_SB=pre.SB.mean(),
            SB_sum=z.SB.sum(),admitted=int(bad.admitted.sum()),max_MB_pct=100*z.MB.max(),
            noisy_fraction_total=s['corrupt_sample_share']*s['actual_flip_rate'],
            min_decision_gap=min(margins) if margins else np.nan,
            median_decision_gap=np.median(margins) if margins else np.nan))
    d=pd.DataFrame(records).sort_values(['method','seed'])
    assert set(d.seed)==set(range(20,26)) and len(d)==18 and d.groupby('method').size().eq(6).all()
    g=d.groupby('method').agg(mean_SB=('mean_SB','mean'),mean_S=('mean_S','mean'),
        mean_MB_pct=('mean_MB_pct','mean'),prefix_MB_pct=('prefix_MB_pct','mean'),
        prefix_SB=('prefix_SB','mean'),SB_sum=('SB_sum','sum'),admitted=('admitted','sum'),
        max_MB_pct=('max_MB_pct','max'),min_decision_gap=('min_decision_gap','min'))
    g['conditional_SB']=g.SB_sum/g.admitted
    comp=[]
    p=d.pivot(index='seed',columns='method',values='mean_SB')
    for m in ['fltrust_adapted','validation_topk']:
        diff=p.qcs_fl-p[m]; mu=diff.mean()
        half=t.ppf(.975,len(diff)-1)*diff.std(ddof=1)/np.sqrt(len(diff))
        comp.append(dict(comparator=m,mean_diff=mu,ci_low=mu-half,ci_high=mu+half,
            reduction_pct=100*(1-p.qcs_fl.mean()/p[m].mean()),
            lower=int((diff<0).sum()),higher=int((diff>0).sum()),ties=int((diff==0).sum())))
    out=ROOT/'data'
    d.to_csv(out/'absolute_magnitude_per_seed.csv',index=False)
    g.to_csv(out/'absolute_magnitude_group.csv')
    pd.DataFrame(comp).to_csv(out/'absolute_magnitude_pairs.csv',index=False)
    print(g.to_string()); print(pd.DataFrame(comp).to_string(index=False))
    print('Realized overall noise min/max:',d.noisy_fraction_total.min(),d.noisy_fraction_total.max())
    return d,g,pd.DataFrame(comp)
if __name__=='__main__':
    analyze()
