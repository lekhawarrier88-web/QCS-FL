"""Check manuscript table entries against available run/aggregate CSVs.
Usage: python code/audit_manuscript_tables.py path/to/manuscript.tex
Historical rows are based on transcribed published-in-draft aggregates, not raw runs.
"""
from pathlib import Path
import re,sys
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
start=n
for key,sc in zip(['full','full1','full2','full3'],scenarios):
 for row in rows(key):
  g=h[(h.scenario==sc)&(h.method==row[0])].set_index('dataset').loc[fields]
  expected=100*g[['accuracy_mean','accuracy_sd']].to_numpy().flatten()
  check(vals(row[1:]),expected,'historical '+sc+' '+row[0])
for row in rows('all'):
 name={'FedProx':'FedProx (tuned)','FedAvg+FT':'FedAvg + server FT','Random 4/5':'Random selection'}.get(row[0],row[0])
 g=h[h.method==name].groupby('scenario').accuracy_mean.mean().loc[scenarios]
 # Historical values are rounded twice (source means, then pooled table).
 check(vals(row[1:]),100*g.to_numpy(),'historical pooled '+name,.01001)
print(f'PASS: {n-start} historical table entries agree with the transcribed aggregate source (not independently regenerated).')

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
