"""Generate the current RQ1 table/figure from 72 completed paired runs."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

def data(root):
 p=Path(root)/'results/rq1_complete/results.csv'
 d=pd.read_csv(p);assert len(d)==144 and d.status.eq('converged').all()
 assert not d.duplicated(['record_id','configuration']).any()
 ids=set(json.loads((Path(root)/'results/rq1_selection/ids.json').read_text()))
 assert set(d.record_id)==ids and len(ids)==72
 assert (d.gap<=.25+1e-10).all()
 return d

def write_table(root,out):
 d=data(root);lines=[]
 def fmt(x,n=0):return f'{x:,.{n}f}'.replace(',','@').replace('.',r'{,}').replace('@',r'\,')
 s=r'\begin{table}[H]\centering\small'+'\n'+r'\caption{So sánh trên 72 đầu vào cố định.}\label{tab:rq1}'+'\n'
 s+=r'\FitReportTable{\begin{tabular}{lrrrrr}\toprule'+'\n'+r'Cấu hình & Đạt & Lần gọi & Tính dây & Gap (px) & Thời gian\\\midrule'+'\n'
 for mode in ['L','LC']:
  q=d[d.configuration==mode]
  lines.append(' & '.join([mode,'72/72',fmt(q.n_calls.median(),1),fmt(q.chord_calls.median()),fmt(q.gap.median(),4),fmt(q.seconds.median(),4)])+r'\\')
 s+='\n'.join(lines)+'\n'+r'\bottomrule\end{tabular}}'+'\n'+r'\end{table}'+'\n'
 out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'rq1.tex').write_text(s,encoding='utf-8')
 return d

def plot(root,out):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.ticker import FixedLocator,FuncFormatter
 d=data(root);fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for mode,color in [('L','#356a9d'),('LC','#d46b28')]:
  z=d[d.configuration==mode].sort_values('record_id')
  for ax,k in zip(axs,['n_calls','gap']):ax.plot(range(1,73),z[k],'.',label=mode,color=color,markersize=4)
 axs[0].set_yscale('log');axs[1].set_yscale('log')
 axs[0].set_ylabel('Số lần gọi tại điểm (thang logarit)')
 axs[1].set_ylabel('Khoảng cách hai cận cuối (điểm ảnh)')
 axs[1].axhline(.25,color='black',ls='--',lw=.8,label='ε = 0,25 px')
 axs[1].yaxis.set_major_locator(FixedLocator([.10,.15,.20,.25]));axs[1].yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.2f}'.replace('.',',')));axs[1].yaxis.set_minor_formatter(FuncFormatter(lambda x,p:''))
 for ax in axs:ax.set_xlabel('Thứ tự bản ghi (sắp theo mã cố định)');ax.legend();ax.grid(alpha=.2)
 out=Path(out);out.mkdir(parents=True,exist_ok=True);fig.savefig(out/'rq1_comparison.png',dpi=220);plt.close(fig)
