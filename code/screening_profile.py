"""Reproduce descriptive screening comparison from the two matched data sets."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

root=Path(__file__).resolve().parents[1]
files=[root/'data/matched_console_summaries.csv',root/'largest_silo/all_runs.csv']
names=['Random silo (5 seeds)','Largest silo (6 seeds)']
methods=['fltrust_adapted','validation_topk','qcs_fl']
labels=['FLTrust (adapted)','Utility Top-K','QCS-FL']
colors=['#5B7998','#A0A3A5','#17745F']
fields=['corrupt_norm_share','corrupt_admission','clean_rejection','total_seconds']
titles=['Corrupted magnitude share (%)','Corrupted admission (%)','Clean rejection (%)','Elapsed training time (s)']
frames=[pd.read_csv(f).query('noise == 0.8') for f in files]
means=[x.groupby('method')[fields+['test_accuracy']].mean() for x in frames]
rows=[]
for name,g in zip(names,means):
    q=g.loc['qcs_fl']
    for m,lab in zip(methods[:2],labels[:2]):
        b=g.loc[m]
        rows.append(dict(scenario=name,comparator=lab,
          **{k:100*(1-q[k]/b[k]) for k in fields},
          accuracy_difference_pp=100*(q.test_accuracy-b.test_accuracy)))
pd.DataFrame(rows).to_csv(root/'data/screening_reductions.csv',index=False)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(7.3,4.95))
for ax,k,title in zip(axes.flat, fields, titles):
    x=np.arange(2)
    for j,(method,label,col) in enumerate(zip(methods,labels,colors)):
        y=[g.loc[method,k]*(100 if k!='total_seconds' else 1) for g in means]
        ax.bar(x+(j-1)*0.24,y,.22,color=col,label=label,edgecolor='white',linewidth=.5,zorder=3)
        for xi,yi in zip(x+(j-1)*.24,y):
            ax.text(xi,yi, f'{yi:.1f}' if k!='total_seconds' else f'{yi:.0f}',ha='center',va='bottom',fontsize=7.7)
    ax.set_title(title,loc='left',fontsize=10,fontweight='medium')
    ax.set_xticks(x,names,fontsize=8)
    ax.set_ylim(0,max(ax.get_ylim()[1], max(max(g.loc[methods,k]) for g in means)*(100 if k!='total_seconds' else 1)*1.18))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(axis='y',color='#E2E5E8',zorder=0)
    ax.set_axisbelow(True)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1))
fig.tight_layout(rect=[0,0,1,.93],h_pad=1.8,w_pad=1.5)
fig.savefig(root/'figures/screening_profile.pdf',bbox_inches='tight')
print(pd.DataFrame(rows).to_string(index=False))
