"""Publication figures from new Alg2 result tables; no old Alg1 figure data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];A=ROOT/'results/analysis';OUT=ROOT/'Images/revision'
ORDER=['CMd_0.23_2mths','CMd_0.23_20mths','CMd_0.28_2mths','CMd_0.28_20mths']
LABEL=['W/B=0,23; tuổi 2 tháng','W/B=0,23; tuổi 20 tháng','W/B=0,28; tuổi 2 tháng','W/B=0,28; tuổi 20 tháng']
COLORS={'MANwidth':'#0072B2','Alg2LC':'#D55E00'};DAYS=[0,2,4,7,14,28]
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):fig.savefig(OUT/(name+'.png'),dpi=280,bbox_inches='tight');plt.close(fig)
def panels():return plt.subplots(2,2,figsize=(9,6.5),layout='constrained')

def main():
 t=pd.read_csv(A/'trajectory_summary.csv');se=pd.read_csv(A/'selection_effect.csv')
 fig,axes=panels()
 for ax,s,label in zip(axes.flat,ORDER,LABEL):
  h=se[se.Series==s].sort_values('day');ax.plot(h.day,100*h.valid/h['all'],'o-',label='Bản ghi hợp lệ');ax.axhline(100*h.F.iloc[0]/h['all'].iloc[0],ls='--',c='#D55E00',label='Tập F đủ sáu Stage')
  ax.set(title=label,xlabel='Ngày',ylabel='Tỷ lệ trên tập gốc (%)',xticks=DAYS,ylim=(0,105));ax.grid(alpha=.2);ax.legend(fontsize=8)
 save(fig,'geometry_coverage')
 for cohort,metric,name,ylabel in [('F','width','width_trajectories','Độ rộng trung bình (µm)'),('C','ccr','ccr_trajectories','CCR trung bình (%)')]:
  fig,axes=panels()
  for ax,s,label in zip(axes.flat,ORDER,LABEL):
   for source,col in COLORS.items():
    h=t[(t.Series==s)&(t.source==source)&(t.cohort==cohort)&(t.metric==metric)&(t.weight=='Gridline')].sort_values('day')
    ax.plot(h.day,h['mean'],'o-',c=col,label=source)
   ax.set(title=label,xlabel='Ngày',ylabel=ylabel,xticks=DAYS);ax.grid(alpha=.2);ax.legend(fontsize=8)
  save(fig,name)
 fig,axes=panels()
 for ax,s,label in zip(axes.flat,ORDER,LABEL):
  for source,col in COLORS.items():
   for weight,ls in [('Gridline','-'),('Image','--')]:
    h=t[(t.Series==s)&(t.source==source)&(t.cohort=='C')&(t.metric=='ccr')&(t.weight==weight)].sort_values('day')
    ax.plot(h.day,h['mean'],ls,marker='o',ms=3,c=col,label=source+' — '+weight)
  ax.set(title=label,xlabel='Ngày',ylabel='CCR trung bình (%)',xticks=DAYS);ax.grid(alpha=.2);ax.legend(fontsize=7)
 save(fig,'weighting_ccr')
 d=pd.read_csv(A/'paired_records.csv');fig,axs=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
 for s,label in zip(ORDER,LABEL):
  z=d[d.Series==s];axs[0].scatter(z.MANwidth,z.Alg2LC,s=2,alpha=.24,rasterized=True,label=label)
 lim=max(d.MANwidth.max(),d.Alg2LC.max());axs[0].plot([0,lim],[0,lim],'k--',lw=1);axs[0].set(xlabel='MANwidth (µm)',ylabel='Alg2-LC (µm)');axs[0].legend(fontsize=7)
 for s,label in zip(ORDER,LABEL):
  h=d[d.Series==s].groupby('day').d.mean();axs[1].plot(h.index,h,'o-',label=label)
 axs[1].axhline(0,c='k',ls='--',lw=1);axs[1].set(xlabel='Ngày',ylabel='Trung bình (LC − MANwidth), µm',xticks=DAYS);axs[1].legend(fontsize=7)
 save(fig,'paired_width_differences')
 fig,axes=panels();loo=pd.read_csv(A/'leave_image_out_summary.csv')
 for ax,s,label in zip(axes.flat,ORDER,LABEL):
  for offset,(source,col) in zip([-.12,.12],COLORS.items()):
   h=t[(t.Series==s)&(t.source==source)&(t.metric=='ccr')&(t.day==28)&(t.weight=='Gridline')&t.cohort.isin(['C','C20','C50'])].set_index('cohort').reindex(['C','C20','C50'])
   ax.plot(np.arange(3)+offset,h['mean'],'o-',c=col,label=source)
   l=loo[(loo.Series==s)&(loo.source==source)].iloc[0]
   ax.vlines(3+offset,l.CCR28_min,l.CCR28_max,color=col,lw=2);ax.plot(3+offset,l.CCR28_full,'s',c=col)
  ax.set(title=label,ylabel='CCR ngày 28 (%)',xticks=range(4),xticklabels=['C','>20 µm','>50 µm','Bỏ từng ảnh']);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
 save(fig,'ccr_sensitivity')
 # L/LC comparisons only when the complete fixed sample is present.
 samples={}
 for name in ['budget','tolerance']:
  p=ROOT/'results'/('rq1_'+name+'_cached')/'results.jsonl'
  rows=[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines()]
  if len(rows)!=144:continue
  q=pd.DataFrame(rows);samples[name]=q
 if len(samples)==2:
  fig,axs=plt.subplots(2,2,figsize=(9,6.5),layout='constrained')
  for col,(name,q) in enumerate(samples.items()):
   pair=q.pivot(index='record_id',columns='configuration',values=['n_calls','gap','status','chord_calls'])
   for mode,color in [('L','#0072B2'),('LC','#D55E00')]:
    z=q[q.configuration==mode].sort_values('record_id');axs[0,col].plot(range(1,73),z.n_calls,'o',ms=3,c=color,label=mode)
    axs[1,col].plot(range(1,73),z.gap,'o',ms=3,c=color,label=mode)
   axs[0,col].set_yscale('log');axs[1,col].set_yscale('log')
   axs[0,col].set(title='Cùng ngân sách 129' if name=='budget' else 'Cùng dung sai; trần 4.097',ylabel='Số lần gọi tại điểm')
   axs[1,col].axhline(.25,c='k',ls='--',lw=1);axs[1,col].set(xlabel='Thứ tự bản ghi cố định',ylabel='Gap (điểm ảnh)')
   for row in range(2):axs[row,col].grid(alpha=.2);axs[row,col].legend(fontsize=8)
  save(fig,'rq1_comparison')
 print('Created new result figures')

if __name__=='__main__':main()
