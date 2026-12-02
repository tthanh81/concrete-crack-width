from pathlib import Path
import json,gzip,shutil,hashlib,argparse
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'review');args=parser.parse_args();OUT=args.out.resolve();OUT.mkdir(parents=True,exist_ok=True)
def main():
 src=ROOT/'results/rq1_complete';df=pd.read_csv(src/'results.csv')
 assert len(df)==144 and df.status.eq('converged').all()
 pairs=pd.DataFrame(index=sorted(df.record_id.unique()))
 for metric in ['n_calls','chord_calls','seconds','gap','L','U']:
  p=df.pivot(index='record_id',columns='configuration',values=metric)
  pairs[metric+'_L']=p['L'];pairs[metric+'_LC']=p['LC']
  if metric in ['n_calls','chord_calls','seconds']:pairs[metric+'_LC_over_L']=p['LC']/p['L']
 pairs.index.name='record_id';pairs.to_csv(OUT/'72_cap_ket_qua.csv')
 df.to_csv(OUT/'144_luot_chay.csv',index=False)
 old=[json.loads(s) for s in (ROOT/'results/rq1_tolerance_cached/results.jsonl').read_text().splitlines()]
 bad=[r['record_id'] for r in old if r['status']!='converged']
 pairs.loc[bad].to_csv(OUT/'8_truong_hop_bo_sung.csv')
 summary={}
 for mode in ['L','LC']:
  z=df[df.configuration==mode]
  summary[mode]={'converged':int(z.status.eq('converged').sum())}
  for metric in ['n_calls','chord_calls','seconds','gap']:
   summary[mode][metric]={'min':float(z[metric].min()),'median':float(z[metric].median()),'mean':float(z[metric].mean()),'max':float(z[metric].max()),'sum':float(z[metric].sum())}
 for metric in ['n_calls','chord_calls','seconds']:
  r=pairs[metric+'_LC_over_L'];a=pairs[metric+'_LC'];b=pairs[metric+'_L']
  summary[metric+'_paired']={'LC_less':int((a<b).sum()),'equal':int((a==b).sum()),'LC_more':int((a>b).sum()),'median_LC_over_L':float(r.median()),'min_LC_over_L':float(r.min()),'max_LC_over_L':float(r.max()),'median_L_over_LC':float((1/r).median())}
 summary['original_incomplete_ids']=bad
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
 for name in ['validation.json','environment.json','config.json','independent_point_checks.csv']:
  shutil.copy2(src/name,OUT/name)
 with gzip.open(OUT/'chi_tiet_cac_diem.jsonl.gz','wb') as f:f.write((src/'results.jsonl').read_bytes())
 for name in ['run_rq1_complete.py','check_rq1_complete.py','summarize_rq1_complete.py']:
  shutil.copy2(ROOT/'code'/name,OUT/name)
 fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 x=np.arange(1,73)
 for mode,color in [('L','#356a9d'),('LC','#d46b28')]:
  for ax,metric in zip(axs,['n_calls','gap']):ax.plot(x,pairs[metric+'_'+mode],'.',label=mode,color=color,markersize=4)
 axs[0].set_yscale('log');axs[0].set_ylabel('Số lần gọi tại điểm (thang logarit)')
 axs[1].axhline(.25,color='black',linestyle='--',linewidth=.8,label='ε = 0,25 px');axs[1].set_ylabel('Khoảng cách hai cận cuối (điểm ảnh)')
 for ax in axs:ax.set_xlabel('Thứ tự bản ghi (sắp theo mã cố định)');ax.legend();ax.grid(alpha=.2)
 fig.savefig(OUT/'RQ1_cung_dung_sai.png',dpi=180);fig.savefig(OUT/'RQ1_cung_dung_sai.pdf');plt.close(fig)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
