# Produce manuscript figures and matched summaries from audited, deposited CSV data.
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
data=root/'data'
figs=root/'figures'
figs.mkdir(exist_ok=True)
full=pd.read_csv(data/'matched_console_summaries.csv')
assert len(full)==40 and not full.smoke.any()
assert full.groupby(['noise','seed']).partition_hash.nunique().eq(1).all()
assert full.groupby(['noise','seed']).size().tolist()==[2]*5+[6]*5
assert set(full.seed)==set(range(15,20))
# Figures generated from matched console summaries and published draft aggregates, no fabricated data.
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
labels={'fedavg':'FedAvg','fedavg_ft':'FedAvg+FT','fltrust_adapted':'FLTrust*','zeno_adapted':'Zeno*','validation_topk':'Utility Top-K','qcs_fl':'QCS-FL'}
d=full[full.noise==.8]; g=d.groupby('method'); mean=g[['test_accuracy','corrupt_norm_share']].mean()*100; std=g[['test_accuracy','corrupt_norm_share']].std()*100
fig,ax=plt.subplots(figsize=(7.05,4.15)); offsets={'fedavg':(-88,9),'fedavg_ft':(-86,10),'fltrust_adapted':(12,9),'zeno_adapted':(12,-18),'validation_topk':(10,10),'qcs_fl':(10,-20)}
for m in labels:
 col='#1A7F67' if m=='qcs_fl' else '#537A9F'; marker='D' if m=='qcs_fl' else 'o'; ax.errorbar(mean.loc[m,'corrupt_norm_share'],mean.loc[m,'test_accuracy'],yerr=std.loc[m,'test_accuracy'],fmt=marker,color=col,capsize=3,markersize=6,zorder=3); ax.annotate(labels[m],(mean.loc[m,'corrupt_norm_share'],mean.loc[m,'test_accuracy']),xytext=offsets[m],textcoords='offset points',fontsize=9,color='#163E34' if m=='qcs_fl' else '#263A4C')
ax.set_xscale('log');ax.set_xlim(.42,33);ax.set_ylim(90.5,96.0);ax.set_xlabel('Corrupted-client update magnitude share (%) — log scale');ax.set_ylabel('Test accuracy (%)');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(figs/'accuracy_suppression.pdf',bbox_inches='tight');plt.close(fig)
# Seed-paired QCS minus comparator deltas, no inferential flags.
pa=d.pivot(index='seed',columns='method',values='test_accuracy')*100;pm=d.pivot(index='seed',columns='method',values='corrupt_norm_share')*100; comps=[m for m in labels if m!='qcs_fl'];fig,axes=plt.subplots(1,2,figsize=(8.2,4.0),sharey=True); colors=['#486B91','#D77C37','#6D5E9D','#3F8C8B','#9D6276']; y=np.arange(len(comps))
for ax,tab,xlab in zip(axes,[pa,pm],['Test accuracy difference (percentage points)','Magnitude-share difference (percentage points)']):
 for j,m in enumerate(comps):
  dif=(tab.qcs_fl-tab[m]).to_numpy();ax.scatter(dif,j+np.linspace(-.13,.13,5),s=24,alpha=.8,color=colors[j],edgecolor='white',linewidth=.4);ax.scatter(dif.mean(),j,s=85,marker='D',facecolor='white',edgecolor=colors[j],linewidth=1.7,zorder=5)
 ax.axvline(0,color='#444444',ls='--',lw=.9);ax.set_xlabel(xlab,fontsize=9);ax.set_yticks(y,labels=[labels[m] for m in comps]);ax.grid(axis='x',alpha=.18)
axes[0].invert_yaxis();fig.tight_layout();fig.savefig(figs/'paired_differences.pdf',bbox_inches='tight');plt.close(fig)
# original fixed scenario paired differences (reported summaries in Table 5/8)
regime_keys=['Clean','1 client, 50% noise','1 client, 80% noise','2 clients, 50% noise'];regimes=[x.replace(' noise','') for x in regime_keys]
hist=pd.read_csv(data/'recovered_audit/historical_paired_recomputed.csv')
mat=[hist[(hist.stage==st)&(hist.comparator=='FedAvg')].set_index('scenario').loc[regime_keys] for st in ['main','replication']]
vals=np.stack([x['mean'].to_numpy() for x in mat]);lo=np.stack([x.lo.to_numpy() for x in mat]);hi=np.stack([x.hi.to_numpy() for x in mat]);fig,ax=plt.subplots(figsize=(7.05,3.7));pos=np.arange(4)
for k,lab in enumerate(['Main seeds','Replication seeds']):ax.errorbar(vals[k],pos+(-.12 if k==0 else .12),xerr=[vals[k]-lo[k],hi[k]-vals[k]],fmt='o' if k==0 else 's',color=['#3D6487','#1A7F67'][k],capsize=3,label=lab)
ax.axvline(0,color='#555',ls='--',lw=.9);ax.set_yticks(pos,regimes);ax.invert_yaxis();ax.set_xlabel('QCS-FL − FedAvg test accuracy (percentage points)');ax.set_xlim(-1.6,2.8);ax.legend(loc='upper right',frameon=False,fontsize=9);ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(figs/'regime_effects.pdf',bbox_inches='tight');plt.close(fig)
# export table of exact paired differences and all aggregate matched statistics
pd.concat([pd.DataFrame({'seed':pa.index,'baseline':m,'accuracy_diff_pp':pa.qcs_fl-pa[m],'magnitude_share_diff_pp':pm.qcs_fl-pm[m]}) for m in comps],ignore_index=True).to_csv(data/'matched_paired_differences.csv',index=False)
cols=['test_accuracy','test_macro_f1','corrupt_mix_weight','corrupt_norm_share','corrupt_admission','clean_rejection','total_seconds'];full.groupby(['noise','method'])[cols].agg(['mean','std']).to_csv(data/'matched_group_summary.csv')
