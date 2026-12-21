from pathlib import Path
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from collections import Counter
repo=Path(__file__).resolve().parents[1]; r=repo/'recovered_raw'; h=r/'QCS_FL_OptionB'; m=r/'QCS_FL_FINAL_MATCHED_20261218'; out=repo/'data'/'recovered_audit'; out.mkdir(exist_ok=True)
# historical records
folders={'Clean':'results','1 client, 50% noise':'results_noisy_1c_50pct','1 client, 80% noise':'results_noisy_1c_80pct','2 clients, 50% noise':'results_noisy_2c_50pct'}
tags={'FedAvg':'fedavg','FedNova':'fednova','SCAFFOLD':'scaffold','FedAvg + server FT':'fedavg_ft','FLTrust':'fltrust','Trimmed mean':'trimmed_mean','Random selection':'qcs_fl__random_select','QCS-FL':'qcs_rev_b','MC':'qcs_fl'}
hist={}
for scenario,folder in folders.items():
 for p in (h/folder).rglob('summary.json'):
  s=json.loads(p.read_text()); k=(scenario,s['dataset'],s['tag'],s['seed']); assert k not in hist; hist[k]=(s,p)
def get(s,d,method,seed):
 tag=tags.get(method)
 if method=='FedProx (tuned)': tag='fedprox' if s=='Clean' and d=='organamnist' else 'fedprox_mu0.001'
 return hist[(s,d,tag,seed)][0]
def accs(s,d,method,seeds): return np.array([get(s,d,method,i)['test_acc'] for i in seeds])
legacy=pd.read_csv(repo/'data/legacy_accuracy_table4_transcribed.csv')
bad=[]; audit=[]
for a in legacy.itertuples():
 x=accs(a.scenario,a.dataset.lower(),a.method,range(5) if a.scenario=='Clean' else range(5,10))
 diff=max(abs(x.mean()-a.accuracy_mean),abs(x.std(ddof=1)-a.accuracy_sd))
 audit.append(dict(scenario=a.scenario,dataset=a.dataset,method=a.method,n=len(x),mean=x.mean(),sd=x.std(ddof=1),transcribed_mean=a.accuracy_mean,transcribed_sd=a.accuracy_sd,match=diff<=0.0000501))
 if diff>0.0000501: bad.append((a.scenario,a.dataset,a.method,x.mean(),x.std(ddof=1),a.accuracy_mean,a.accuracy_sd))
pd.DataFrame(audit).to_csv(out/'historical_accuracy_recomputed.csv',index=False)
assert not bad,bad
print('historical unique',len(hist),'means/sds match',len(audit)-len(bad),'/',len(audit),'bad',bad)
# comparisons
def holm(p):
 p=np.asarray(p); order=np.argsort(p); q=np.empty(len(p)); q[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)));return q
rows=[]
for scenario in folders:
 for stage,ss,methods in [('main',range(5) if scenario=='Clean' else range(5,10),list(tags.keys())[:-2]+['FedProx (tuned)','MC']),('replication',range(10,15),['FedAvg','FLTrust'])]:
  tmp=[]
  for meth in methods:
   vals=np.stack([100*(accs(scenario,d,'QCS-FL',ss)-accs(scenario,d,meth,ss)) for d in ['pathmnist','bloodmnist','organamnist']])
   x=vals.ravel(); rng=np.random.default_rng(20261221); boot=np.stack([v[rng.integers(0,5,size=(10000,5))].mean(axis=1) for v in vals]).mean(axis=0)
   lo,hi=np.quantile(boot,[.025,.975]); w=wilcoxon(x,alternative='two-sided')
   tmp.append(dict(scenario=scenario,stage=stage,comparator=meth,mean=x.mean(),lo=lo,hi=hi,wins=(x>0).sum(),p=w.pvalue))
  for t,q in zip(tmp,holm([t['p'] for t in tmp])):t['p_holm']=q;rows.append(t)
pd.DataFrame(rows).to_csv(out/'historical_paired_recomputed.csv',index=False)
print(pd.DataFrame(rows).query("comparator in ['FedAvg','FLTrust']").to_string(index=False))
# initial matched
keys=['method','dataset','seed','noise']; prior=pd.read_csv(repo/'data/matched_console_summaries.csv').sort_values(keys).reset_index(drop=True); allruns=pd.read_csv(m/'all_runs.csv').sort_values(keys).reset_index(drop=True)
pd.testing.assert_frame_equal(prior,allruns,check_exact=False,rtol=1e-10,atol=1e-10)
sums=[]; errors=[]; nr=nc=0; partitions={}; records=[]
for p in sorted((m/'full').rglob('summary.json')):
 s=json.loads(p.read_text()); sums.append(s); rr=pd.read_csv(p.parent/'rounds.csv'); cc=pd.read_csv(p.parent/'clients.csv'); nr+=len(rr); nc+=len(cc)
 assert len(rr)==20 and len(cc)==100 and rr['round'].tolist()==list(range(1,21))
 assert not cc.duplicated(['round','client']).any()
 part=json.loads((p.parent/'partition.json').read_text()); k=(s['seed'],s['noise'])
 if k in partitions: assert partitions[k]==part
 else: partitions[k]=part
 assert int(rr.loc[rr.monitor_acc.idxmax(),'round'])==s['best_round'], (p,rr.loc[rr.monitor_acc.idxmax(),'round'],s['best_round'])
 for c in ['clean_rejection','corrupt_admission','corrupt_mix_weight','corrupt_norm_share']:
  if s[c] is not None and abs(rr[c].mean()-s[c])>1e-9: errors.append((str(p),c,rr[c].mean(),s[c]))
 for rnd,grp in cc.groupby('round'):
  rr0=rr.loc[rr['round']==rnd].iloc[0]
  terms=grp.delta_coefficient*grp.delta_norm; den=terms.sum()
  share=terms/den if den>1e-12 else terms*0
  assert np.allclose(grp.norm_share,share,atol=1e-10)
  a=grp.corrupted==1; clean=grp.loc[~a]
  assert np.isclose((1-clean.admitted).mean(),rr0.clean_rejection)
  if a.any():
   assert np.isclose(grp.loc[a,'admitted'].mean(),rr0.corrupt_admission)
   assert np.isclose(grp.loc[a,'mix_weight'].sum(),rr0.corrupt_mix_weight)
   assert np.isclose(grp.loc[a,'norm_share'].sum(),rr0.corrupt_norm_share)
   records.append(dict(seed=s['seed'],method=s['method'],round=rnd,best_round=s['best_round'],absolute=terms[a].sum(),total=den,relative=share[a].sum()))
pd.testing.assert_frame_equal(pd.DataFrame(sums)[prior.columns].sort_values(keys).reset_index(drop=True),prior,check_exact=False,check_dtype=False,rtol=1e-10,atol=1e-10)
assert not errors,errors
print('matched 40 complete, records',nr,nc,'errors',errors)
print(pd.DataFrame(records).groupby('method')[['absolute','total','relative']].mean())
pd.DataFrame(records).to_csv(out/'initial_matched_magnitude_rounds.csv',index=False)
# Historical main + replication partition and checkpoint verification
checks=[]; parts={}; checkerrors=[]; versions=Counter()
for sc in folders:
 for ds in ['pathmnist','bloodmnist','organamnist']:
  for stage,seeds,methods in [('main',range(5) if sc=='Clean' else range(5,10),list(legacy.method.unique())),('replication',range(10,15),['FedAvg','FLTrust','QCS-FL'])]:
   for meth in methods:
    for seed in seeds:
     s=get(sc,ds,meth,seed); p=hist[(sc,ds,s['tag'],seed)][1]; rr=pd.read_csv(p.parent/'round_metrics.csv'); cc=pd.read_csv(p.parent/'client_round_metrics.csv')
     part=json.loads((p.parent/'partition.json').read_text())
     k=(sc,ds,seed)
     if k in parts and any(parts[k].get(key,default)!=part.get(key,default) for key,default in [('sizes',None),('class_counts',None),('noisy_clients',[]),('flipped_labels',{})]): checkerrors.append(('partition',k,meth))
     else: parts[k]=part
     if len(rr)!=20 or len(cc)!=100:checkerrors.append(('rows',p,len(rr),len(cc)))
     best=-np.inf; br=None
     for a in rr.itertuples():
      if a.val_acc>best+0.0001:best=a.val_acc;br=a.round
     if br!=s['best_round_by_val'] or not np.isclose(best,s['val_acc'],atol=1e-8):checkerrors.append(('best checkpoint',p,br,s['best_round_by_val'],best,s['val_acc']))
     row=rr.loc[rr['round']==s['best_round_by_val']].iloc[0]
     if not np.isclose(row.test_acc,s['test_acc'],atol=1e-8):checkerrors.append(('checkpoint test',p,row.test_acc,s['test_acc']))
     versions[s.get('torch_version')]+=1
     hp=s['hyperparameters']; checks.append(dict(scenario=sc,dataset=ds,stage=stage,method=meth,tag=s['tag'],seed=seed,rounds=len(rr),clients=len(cc),best=br,torch=s.get('torch_version'),epochs=hp.get('local_epochs'),beta=hp.get('dirichlet_beta'),smoothing=hp.get('label_smoothing'),p_mu=hp.get('prox_mu'),noise=hp.get('label_noise',0)))
assert not checkerrors,checkerrors
print('historical log/partition checks',len(checks),'errors',len(checkerrors),'first 12',checkerrors[:12],'versions',versions)
pd.DataFrame(checks).to_csv(out/'historical_protocol_audit.csv',index=False)
# direct stage AUROC via pairwise comparison
def auroc(cc,corrupt,field):
 a=cc.loc[~cc.client.isin(corrupt),field].to_numpy()
 b=cc.loc[cc.client.isin(corrupt),field].to_numpy()
 return np.mean((a[:,None]>b[None,:])+0.5*(a[:,None]==b[None,:]))
st=[]
sc='1 client, 50% noise'
for tag,seeds in [('qcs_fl',range(10)),('qcs_rev_b',range(5,10)),('qcs_fl__random_select',range(5,10)),('qcs_rev_b_val1',range(5,10)),('qcs_rev_b_val10',range(5,10))]:
 for ds in ['pathmnist','bloodmnist','organamnist']:
  for seed in seeds:
   s,p=hist[(sc,ds,tag,seed)]; cc=pd.read_csv(p.parent/'client_round_metrics.csv')
   d=dict(tag=tag,dataset=ds,seed=seed)
   for field in ['gain','utility','entropy','qci','reward','adjusted','weight']:
    d[field]=np.mean([auroc(g,s['noisy_clients'],field) for _,g in cc.groupby('round')])
   st.append(d)
st=pd.DataFrame(st);st.to_csv(out/'historical_auroc_recomputed.csv',index=False)
print(st.groupby(['tag','dataset'])[['gain','utility','entropy','qci','reward','adjusted','weight']].mean().round(3).to_string())
# Development configuration and selected variants, scoring fraction sensitivity and adaptive negative evidence
dev=json.loads((h/'dev_selection.json').read_text())
for row in dev['ranking']:
 tag=row['variant']; vals=[np.mean([hist[(sc,d,tag,i)][0]['val_acc'] for i in range(3)]) for d in ['bloodmnist','pathmnist']]
 assert np.allclose(vals,[row['bloodmnist'],row['pathmnist']],atol=1e-9)
print('development variant means matched',len(dev['ranking']))
fp=json.loads((h/'fedprox_mu_selection.json').read_text())
for row in fp['table']:
 setting='Clean' if row['scenario']=='clean' else sc
 for mu,tag in [('0.001','fedprox_mu0.001'),('0.01','fedprox'),('0.1','fedprox_mu0.1')]:
  mean=np.mean([hist[(setting,row['dataset'],tag,i)][0]['val_acc'] for i in range(3)])
  assert np.isclose(mean,row['mu='+mu],atol=1e-9)
print('FedProx tuning means matched',len(fp['table'])*3)
val=[]
for ds in ['pathmnist','bloodmnist','organamnist']:
 for tag in ['qcs_rev_b','qcs_rev_b_val10','qcs_rev_b_val1']:
  ss=[hist[(sc,ds,tag,i)][0] for i in range(5,10)]
  val.append(dict(dataset=ds,tag=tag,n_images=ss[0].get('utility_val_size',ss[0]['val_size']),accuracy_mean=np.mean([s['test_acc'] for s in ss]),accuracy_sd=np.std([s['test_acc'] for s in ss],ddof=1),gain_auroc=st[(st.dataset==ds)&(st.tag==tag)].gain.mean()))
pd.DataFrame(val).to_csv(out/'historical_validation_subset_recomputed.csv',index=False)
print(pd.DataFrame(val).to_string(index=False))
a=[]
for scen in folders:
 for ds in ['pathmnist','bloodmnist','organamnist']:
  for i in range(10,15):
   sa=hist[(scen,ds,'qcs_ad_d02',i)][0]
   sf=hist[(scen,ds,'qcs_rev_b',i)][0]
   a.append(dict(scenario=scen,dataset=ds,seed=i,diff=100*(sa['test_acc']-sf['test_acc'])))
print('adaptive differences',pd.DataFrame(a).groupby('scenario')['diff'].mean())

# Initial matched absolute and checkpoint-prefix analysis; post-hoc.
from scipy.stats import t
x=pd.DataFrame(records)
y=x.groupby(['seed','method']).absolute.mean().unstack()
a=[]
for c in ['fltrust_adapted','validation_topk']:
 d=y.qcs_fl-y[c]; e=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
 a.append(dict(comparator=c,n=len(d),qcs_mean=y.qcs_fl.mean(),comparator_mean=y[c].mean(),mean_diff=d.mean(),ci_low=d.mean()-e,ci_high=d.mean()+e,reduction_pct=100*(1-y.qcs_fl.mean()/y[c].mean()),lower=sum(d<0),ties=sum(d==0),higher=sum(d>0)))
pd.DataFrame(a).to_csv(out/'initial_matched_absolute_pairs.csv',index=False)
prefix=x[x['round']<=x.best_round].groupby(['seed','method']).relative.mean().groupby('method').mean()
g=x.groupby('method')[['absolute','total','relative']].mean()
g['prefix_relative']=prefix
g.to_csv(out/'initial_matched_absolute_group.csv')
print('PASS: all primary raw-record consistency checks completed')
arr=np.array([[100*(hist[(sc,d,'qcs_rev_b_val1',i)][0]['test_acc']-hist[(sc,d,'qcs_rev_b',i)][0]['test_acc']) for i in range(5,10)] for d in ['pathmnist','bloodmnist','organamnist']])
rng=np.random.default_rng(20261221)
boot=np.stack([v[rng.integers(0,5,size=(10000,5))].mean(axis=1) for v in arr]).mean(axis=0)
lo,hi=np.quantile(boot,[.025,.975])
pd.DataFrame([dict(comparison='1% vs full validation',mean=arr.mean(),lo=lo,hi=hi)]).to_csv(out/'historical_validation_subset_interval.csv',index=False)
