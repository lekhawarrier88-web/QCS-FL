"""Check manuscript table entries against available run/aggregate CSVs.
Usage: python code/audit_manuscript_tables.py path/to/manuscript.tex
Existing historical rows are checked against transcribed aggregates (independently checked by audit_recovered_records.py); MC is checked directly from restored per-run summaries. MC paired differences, bootstrap intervals and Holm-adjusted Wilcoxon p-values are recomputed from the complete nine-comparison family. Run restore_records.py first.
"""
from pathlib import Path
import re,sys,json
from scipy.stats import wilcoxon
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
tex=Path(sys.argv[1]).read_text()
pat=re.compile(r'\\begin\{table\}.*?\\end\{table\}',re.S)
tables={re.search(r'\\label\{(tab:[^}]+)\}',t)[1]:t for t in pat.findall(tex)}
assert len(tables)==24, len(tables)
method_names={'FedAvg':'fedavg','FedAvg+FT':'fedavg_ft','FLTrust*':'fltrust_adapted','Zeno*':'zeno_adapted','Utility Top-K':'validation_topk','QCS-FL':'qcs_fl'}
m=pd.read_csv(root/'data/matched_console_summaries.csv')
l=pd.read_csv(root/'largest_silo/all_runs.csv')
h=pd.read_csv(root/'data/legacy_accuracy_table4_transcribed.csv')
assert len(m)==40 and len(l)==18 and len(h)==108
m=m[m.noise==.8]
n=0
def rows(key):
  t=tables['tab:'+key].split(r'\midrule',1)[1]
  for ln in t.splitlines():
    if '&' not in ln:continue
    ln=ln.split(r'\\',1)[0]
    if ln.startswith(r'\bottomrule'):continue
    yield [x.strip() for x in ln.split('&')]
def vals(seq):
  return [float(x) for a in seq for x in re.findall(r'[-+]?(?:\d+(?:\.\d+)?|\.\d+)',a)]
def check(got, expected, tag, atol=.00501):
  global n
  if len(got)!=len(expected) or not np.allclose(got,expected,rtol=0,atol=atol):
    print('FAIL',tag,got,expected);raise AssertionError(tag)
  n+=len(got)
def mu_sd(g,fields,scale=100):
  return [v for f in fields for v in [scale*g[f].mean(),scale*g[f].std(ddof=1)]]
def grp(d,meth):
  return d[d.method==method_names[meth]].sort_values('seed')
for row in rows('matched'):
 g=grp(m,row[0]); fields=['corrupt_mix_weight','corrupt_norm_share','corrupt_admission','clean_rejection']
 check(vals(row[1:]), [100*g[f].mean() for f in fields]+mu_sd(g,['test_accuracy','test_macro_f1']),'matched '+row[0])
q=grp(m,'QCS-FL')
for row in rows('matchedpaired'):
 g=grp(m,row[0]); dif=100*(q.test_accuracy.to_numpy()-g.test_accuracy.to_numpy())
 check(vals(row[1:]),[*dif,dif.mean()],'matched paired '+row[0])
for row in rows('advantages'):
 g=grp(m,row[0]); dif=100*(q.test_accuracy.to_numpy()-g.test_accuracy.to_numpy())
 expected=[dif.mean(),100*(1-q.corrupt_norm_share.mean()/g.corrupt_norm_share.mean()),100*(1-q.total_seconds.mean()/g.total_seconds.mean()), ((dif>0)&(q.corrupt_norm_share.to_numpy()<g.corrupt_norm_share.to_numpy())).sum(),len(g)]
 check(vals(row[1:]),expected,'advantages '+row[0])
for row in rows('stresssuppression'):
 g=grp(l,row[0]);fields=['corrupt_mix_weight','corrupt_norm_share','corrupt_admission','clean_rejection']
 check(vals(row[1:5]),[100*g[f].mean() for f in fields],'stress suppression '+row[0])
 check(vals(row[5:]),[g.total_seconds.mean()],'stress runtime '+row[0],.05001)
for row in rows('stresspredict'):
 g=grp(l,row[0]);check(vals(row[1:]),mu_sd(g,['test_accuracy','test_macro_f1','test_balanced_accuracy','test_worst_class_recall']),'stress predict '+row[0])
cmp=pd.read_csv(root/'largest_silo/comparison.csv').set_index('baseline')
for row in rows('stresspairs'):
 g=cmp.loc[method_names[row[0]]]
 check(vals(row[1:3]),[g.mean_accuracy_diff_pp,g.accuracy_ci95_low_pp,g.accuracy_ci95_high_pp],'stress pairs '+row[0],.000501)
 check(vals(row[3:]),[g.accuracy_wins,g.accuracy_losses,g.accuracy_ties,g.holm_adjusted_one_sided_sign_p],'stress pairs '+row[0],.00000501)
sc=None
for row in rows('screeningsynthesis'):
 if row[0]: sc=row[0]
 d=m if sc=='Random silo' else l
 q=grp(d,'QCS-FL');g=grp(d,row[1]); fields=['corrupt_norm_share','corrupt_admission','clean_rejection','total_seconds']
 check(vals(row[2:]),[100*(1-q[f].mean()/g[f].mean()) for f in fields]+[100*(q.test_accuracy.mean()-g.test_accuracy.mean())],'synthesis '+sc+' '+row[1])
for row in rows('time'):
 check(vals(row[1:]),mu_sd(grp(m,row[0]),['total_seconds'],1),'runtime '+row[0],.05001)
print(f'PASS: {n} matched-study numerical table entries cross-checked against available summaries; largest-silo raw verification separate.')
scenarios=h.scenario.drop_duplicates().tolist()
print('Historical scenarios:',scenarios)
fields=['PathMNIST','BloodMNIST','OrganAMNIST']
# The older MC method was recorded as qcs_fl; the final QCS-FL is qcs_rev_b.
# Do not substitute the matched-study qcs_fl runs for these historical runs.
folders={
    'Clean':'results',
    '1 client, 50% noise':'results_noisy_1c_50pct',
    '1 client, 80% noise':'results_noisy_1c_80pct',
    '2 clients, 50% noise':'results_noisy_2c_50pct',
}
assert scenarios==list(folders), scenarios
raw=root/'recovered_raw'/'QCS_FL_OptionB'
historical={}
for sc, folder in folders.items():
    for pth in (raw/folder).rglob('summary.json'):
        rec=json.loads(pth.read_text())
        key=(sc,rec['dataset'],rec['tag'],rec['seed'])
        assert key not in historical, ('duplicate historical summary',key)
        historical[key]=rec
mc_expected={(sc,d.lower(),'qcs_fl',seed)
             for sc in scenarios for d in fields
             for seed in (range(5) if sc=='Clean' else
                          range(10) if sc=='1 client, 50% noise' else range(5,10))}
mc_found={k for k in historical if k[2]=='qcs_fl'}
assert mc_found==mc_expected, ('MC archive coverage',mc_expected-mc_found,mc_found-mc_expected)
assert len(mc_found)==75
tags={'FedAvg':'fedavg','FedNova':'fednova','SCAFFOLD':'scaffold',
      'FedAvg + server FT':'fedavg_ft','FLTrust':'fltrust',
      'Trimmed mean':'trimmed_mean','Random selection':'qcs_fl__random_select',
      'QCS-FL':'qcs_rev_b','MC':'qcs_fl'}
def historical_acc(sc,d,meth):
    d=d.lower()
    tag=tags.get(meth)
    if meth=='FedProx (tuned)':
        tag='fedprox' if sc=='Clean' and d=='organamnist' else 'fedprox_mu0.001'
    seeds=range(5) if sc=='Clean' else range(5,10)
    arr=np.array([historical[(sc,d,tag,i)]['test_acc'] for i in seeds],dtype=float)
    assert len(arr)==5 and np.isfinite(arr).all() and ((arr>=0)&(arr<=1)).all()
    return arr

mc_checked=0
mc_pooled=[]
start=n
for key,sc in zip(['full','full1','full2','full3'],scenarios):
 for row in rows(key):
  if row[0]=='MC (diagnostic)':
   arrays=[historical_acc(sc,d,'MC') for d in fields]
   expected=[100*v for a in arrays for v in (a.mean(),a.std(ddof=1))]
   check(vals(row[1:]),expected,'MC raw appendix '+sc)
   mc_checked+=len(expected)
   mc_pooled.append(100*np.mean([a.mean() for a in arrays]))
   continue
  g=h[(h.scenario==sc)&(h.method==row[0])].set_index('dataset').loc[fields]
  expected=100*g[['accuracy_mean','accuracy_sd']].to_numpy().flatten()
  check(vals(row[1:]),expected,'historical '+sc+' '+row[0])
for row in rows('all'):
 if row[0]=='MC (diagnostic)':
  assert len(mc_pooled)==4, 'missing MC appendix row'
  check(vals(row[1:]),mc_pooled,'MC raw pooled accuracy')
  mc_checked+=4
  continue
 name={'FedProx':'FedProx (tuned)','FedAvg+FT':'FedAvg + server FT','Random 4/5':'Random selection'}.get(row[0],row[0])
 g=h[h.method==name].groupby('scenario').accuracy_mean.mean().loc[scenarios]
 # Historical values are rounded twice (source means, then pooled table).
 check(vals(row[1:]),100*g.to_numpy(),'historical pooled '+name,.01001)
assert mc_checked==28, ('missing or duplicated MC cells',mc_checked)
print(f'PASS: {n-start-mc_checked} historical table entries agree with the transcribed aggregate source; {mc_checked} MC entries agree with restored per-run summaries (75 archived runs; 60 comparative runs).')

# Recompute the MC inference with all nine historical comparators included in
# Holm correction, matching the manuscript's defined family and bootstrap.
family=[k for k in tags if k!='QCS-FL']+['FedProx (tuned)']
assert len(family)==9
mc_effects=[]
mc_pvalues=[]
for sc in scenarios:
    pvalues=[]
    effects=[]
    for meth in family:
        diff=np.stack([100*(historical_acc(sc,d,'QCS-FL')-
                          historical_acc(sc,d,meth)) for d in fields])
        rng=np.random.default_rng(20261221)
        bootstrap=np.stack([v[rng.integers(0,5,size=(10000,5))].mean(axis=1)
                            for v in diff]).mean(axis=0)
        lo,hi=np.quantile(bootstrap,[.025,.975])
        effects.append((diff.mean(),lo,hi))
        pvalues.append(wilcoxon(diff.ravel(),alternative='two-sided').pvalue)
    pvalues=np.array(pvalues)
    order=np.argsort(pvalues)
    adjusted=np.empty(len(pvalues))
    adjusted[order]=np.minimum(1,np.maximum.accumulate(pvalues[order]*np.arange(len(pvalues),0,-1)))
    idx=family.index('MC')
    mc_effects.extend(effects[idx])
    mc_pvalues.append(adjusted[idx])
paragraphs=[p for p in tex.split('\n\n') if p.startswith('The MC diagnostic variant adds 75 runs')]
assert len(paragraphs)==1, 'missing or duplicated MC statistical paragraph'
paragraph=paragraphs[0]
assert 'The paired accuracy differences' in paragraph and 'Holm-adjusted' in paragraph
# Exclude the interval confidence level and noise-regime percentages.
effect_text=paragraph.split('are ',1)[1].split(' percentage points',1)[0]
effect_text=re.sub(r'95\\% interval ', '', effect_text)
p_text=paragraph.split('Holm-adjusted $p=',1)[1].split('. None',1)[0]
check(vals([effect_text]),mc_effects,'MC raw paired effects and bootstrap intervals',.00501)
check(vals([p_text]),mc_pvalues,'MC raw Holm-adjusted p-values',.000501)
assert all(p>.05 for p in mc_pvalues)
print('PASS: 16 additional MC statistical values recomputed from historical runs, including all nine comparisons in Holm adjustment.')


start=n
ci=pd.read_csv(root/'data/screening_paired_intervals.csv')
loo=pd.read_csv(root/'data/screening_leave_one_seed_out.csv')
cond=pd.read_csv(root/'data/screening_conditional_magnitude.csv')
sc=None
for row in rows('screeninterval'):
 if row[0]:sc=row[0]
 z=ci[(ci.scenario==sc)&(ci.comparator==method_names[row[1]])].set_index('metric')
 expected=[z.loc[f,a] for f in ['corrupt_norm_share','corrupt_admission','clean_rejection'] for a in ['mean_pp','low_pp','high_pp']]
 check(vals(row[2:]),expected,'screening interval '+sc+' '+row[1])
for row in rows('loosensitivity'):
 if row[0]:sc=row[0]
 z=cond[cond.scenario==sc].set_index('method')
 g=loo[(loo.scenario==sc)&(loo.comparator==method_names[row[1]])&(loo.metric=='corrupt_norm_share')]
 # TeX -- denotes a range, not a negative sign.
 actual=vals([v.replace('--',', ') for v in row[2:]])
 expected=[100*(1-z.loc['qcs_fl','mean_magnitude_pp']/z.loc[method_names[row[1]],'mean_magnitude_pp']),g.reduction_percent.min(),g.reduction_percent.max()]
 check(actual,expected,'LOO '+sc+' '+row[1])
for row in rows('conditional'):
 if row[0]:sc=row[0]
 z=cond[(cond.scenario==sc)&(cond.method==method_names[row[1]])].iloc[0]
 check(vals(row[2:]),[z.admitted,z.rounds,z.conditional_magnitude_pp],'conditional '+sc+' '+row[1])
print(f'PASS: {n-start} new screening entries compared with reanalysis outputs.')
start=n
a=pd.read_csv(root/'data/absolute_magnitude_group.csv').set_index('method')
p=pd.read_csv(root/'data/absolute_magnitude_pairs.csv').set_index('comparator')
for row in rows('absolute'):
    g=a.loc[method_names[row[0]]]
    check(vals(row[1:4]),g[['mean_SB','mean_S','conditional_SB']].to_numpy(),'absolute group '+row[0],.000051)
    check(vals(row[4:]),g[['mean_MB_pct','prefix_MB_pct','max_MB_pct']].to_numpy(),'absolute relative '+row[0])
for row in rows('abspairs'):
    g=p.loc[method_names[row[0]]]
    check(vals(row[1:3]),g[['mean_diff','ci_low','ci_high']].to_numpy(),'absolute paired interval '+row[0],.000051)
    check(vals(row[3:4]),[g.reduction_pct],'absolute reduction '+row[0])
    check(vals(row[4:]),g[['lower','higher','ties']].to_numpy(),'absolute wins '+row[0],0)
print(f'PASS: {n-start} additional absolute/checkpoint entries checked; total numerical entries checked {n}.')
