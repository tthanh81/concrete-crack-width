"""Plots from saved logs; these are not new training or test runs."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'Images/revision';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def main():
 fig,axs=plt.subplots(2,2,figsize=(9,6),layout='constrained')
 for row,(name,title) in enumerate([('crack_seg_baseline','Mô hình nền'),('yolo26n_self_healing_finetuned','Tinh chỉnh')]):
  d=pd.read_csv(ROOT/'results/training_audit'/(name+'_embedded_results.csv'))
  ax=axs[row,0];ax.plot(d.epoch,d['train/seg_loss'],label='Huấn luyện');ax.plot(d.epoch,d['val/seg_loss'],label='Validation')
  ax.set(xlabel='Epoch',ylabel='Mất mát mặt nạ',title=title);ax.legend();ax.grid(alpha=.2)
  ax=axs[row,1]
  for column,label in [('metrics/mAP50(M)','mAP@50'),('metrics/mAP50-95(M)','mAP@50–95')]:ax.plot(d.epoch,d[column],label=label)
  ax.set(xlabel='Epoch',ylabel='mAP mặt nạ trên validation',ylim=(0,1),title=f'{len(d)} epoch được lưu');ax.legend();ax.grid(alpha=.2)
 fig.savefig(OUT/'training_curves.png',dpi=300,bbox_inches='tight');plt.close(fig)
 print(OUT/'training_curves.png')

if __name__=='__main__':main()
