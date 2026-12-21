"""Independent archive consistency and paired accuracy reanalysis; no GPU needed."""
from pathlib import Path
import json,hashlib,math
import numpy as np
import pandas as pd
from scipy.stats import t
root=Path(__file__).resolve().parents[1]/'largest_silo'
df=pd.read_csv(root/'all_runs.csv')
cfg=json.loads((root/'config.json').read_text())
assert len(df)==18 and set(df.seed)==set(range(20,26)) and set(df.method)==set(cfg['methods'])
assert not df.duplicated(['seed','method']).any() and not df.smoke.any()
assert df.groupby('seed').method.nunique().eq(3).all()
assert df.groupby('seed').partition_hash.nunique().eq(1).all()
assert cfg['rounds']==20 and cfg['local_epochs']==3 and cfg['noise']==[.8]
for row in df.itertuples():
 pth=root/'full'/'noise_80'/f'seed_{row.seed:02d}'/row.method
 p=json.loads((pth/'partition.json').read_text());s=json.loads((pth/'summary.json').read_text())
 r=pd.read_csv(pth/'rounds.csv');c=pd.read_csv(pth/'clients.csv')
 assert len(r)==20 and len(c)==100 and p['bad']==np.argmax(p['sizes'])==row.corrupted_client
 assert hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()==row.partition_hash
 assert len(p['score_idx'])==500 and len(p['monitor_idx'])==1212
 assert not set(p['score_idx'])&set(p['monitor_idx'])
 assert len(set(x for g in p['parts'] for x in g))==sum(p['sizes'])==11959
 assert set(p['flipped_indices'])<=set(p['parts'][p['bad']])
 assert np.isclose(row.actual_flip_rate,len(p['flipped_indices'])/p['sizes'][p['bad']])
 assert np.isclose(row.corrupt_sample_share,p['sizes'][p['bad']]/11959)
 for k in ('test_accuracy','test_macro_f1','test_balanced_accuracy','test_worst_class_recall','total_seconds','corrupt_norm_share'):
  assert np.isclose(s[k],getattr(row,k))
 for k in ('clean_rejection','corrupt_admission','corrupt_mix_weight','corrupt_norm_share'):
  assert np.isclose(r[k].mean(),getattr(row,k))
 cc=c[c.corrupted==1].sort_values('round')
 assert len(cc)==20 and np.allclose(cc.norm_share,r.corrupt_norm_share)
 assert np.allclose(cc.mix_weight,r.corrupt_mix_weight)
 assert np.allclose(c.groupby('round').norm_share.sum(),1)
 assert np.allclose(c.groupby('round').mix_weight.sum(),1)
 best=-1;round_best=0
 for rr in r.itertuples():
  if rr.monitor_acc>best+1e-4:best=rr.monitor_acc;round_best=rr.round
 assert round_best==row.best_round and np.isclose(row.monitor_accuracy,best,atol=1e-8)
q=df[df.method=='qcs_fl'].set_index('seed').sort_index()
results=[]
for method in ['fltrust_adapted','validation_topk']:
 b=df[df.method==method].set_index('seed').sort_index()
 a=100*(q.test_accuracy-b.test_accuracy)
 wins=int((a>0).sum());losses=int((a<0).sum());ties=int((a==0).sum());n=wins+losses
 p=sum(math.comb(n,k) for k in range(wins,n+1))/2**n if n else 1.
 h=t.ppf(.975,len(a)-1)*a.std(ddof=1)/math.sqrt(len(a))
 results.append(dict(baseline=method,mean_accuracy_diff_pp=a.mean(),accuracy_ci95_low_pp=a.mean()-h,accuracy_ci95_high_pp=a.mean()+h,accuracy_wins=wins,accuracy_losses=losses,accuracy_ties=ties,one_sided_sign_p=p,magnitude_share_reduction_percent=100*(1-q.corrupt_norm_share.mean()/b.corrupt_norm_share.mean()),runtime_reduction_percent=100*(1-q.total_seconds.mean()/b.total_seconds.mean())))
idx=sorted(range(len(results)),key=lambda j:results[j]['one_sided_sign_p']);prev=0.
for rank,j in enumerate(idx):
 prev=max(prev,(len(results)-rank)*results[j]['one_sided_sign_p'])
 results[j]['holm_adjusted_one_sided_sign_p']=min(1.,prev)
recomputed=pd.DataFrame(results).set_index('baseline')
archived=pd.read_csv(root/'comparison.csv').set_index('baseline')
assert np.allclose(recomputed.to_numpy(dtype=float),archived[recomputed.columns].to_numpy(dtype=float))
print('PASS: 18 runs, 360 rounds, 1800 client-rounds; source archive, partitions, checkpoint selection and paired analysis consistent.')
print(recomputed.to_string())
