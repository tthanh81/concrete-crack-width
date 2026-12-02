"""Recalculate baseline and CCR distribution displays on fixed common cohorts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_results import ORDER,LABEL,COLORS,ROOT,save
A=ROOT/'results/analysis'
t=pd.read_csv(A/'trajectories.csv');base=pd.read_csv(A/'cohort_membership.csv')
fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
for index,s in enumerate(ORDER):
 for shift,(q,col) in zip([-.18,.18],COLORS.items()):
  for ax,day,metric,positive in [(axs[0],0,'width',False),(axs[1],28,'ccr',True)]:
   z=t[(t.Series==s)&(t.source==q)&(t.day==day)]
   if positive:z=z[z.C]
   ax.boxplot(z[metric],positions=[index+shift],widths=.3,whis=(5,95),patch_artist=True,
     boxprops=dict(facecolor=col,alpha=.55),medianprops=dict(color='black'),flierprops=dict(markersize=2,marker='.',markeredgecolor=col))
for ax in axs:ax.set(xticks=range(4),xticklabels=['0,23; 2','0,23; 20','0,28; 2','0,28; 20'],xlabel='W/B; tuổi khi tạo nứt (tháng)');ax.grid(axis='y',alpha=.2)
axs[0].set(ylabel='Độ rộng ngày 0 (µm)',title='Phân bố ban đầu trên F')
axs[1].set_yscale('symlog',linthresh=50);axs[1].set(ylabel='CCR ngày 28 (%) — thang symlog',title='Phân bố CCR trên C')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor=c,alpha=.55,label=q) for q,c in COLORS.items()],loc='outside upper center',ncol=2)
save(fig,'baseline_ccr_distributions')
rows=[]
for (s,q),h in t[(t.day==28)&t.C].groupby(['Series','source']):
 x=h.ccr.to_numpy();rows.append(dict(Series=s,source=q,n=len(x),mean=x.mean(),median=np.median(x),
     q05=np.quantile(x,.05),q95=np.quantile(x,.95),minimum=x.min(),negative=int((x<0).sum())))
pd.DataFrame(rows).to_csv(A/'ccr_distribution.csv',index=False)
print('Created baseline/CCR distributions')
