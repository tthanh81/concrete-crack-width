"""Selection, paired sensitivity and numerical checks beyond aggregate means."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/analysis'

def main():
 g=pd.read_csv(ROOT/'results/geometry/geometry.csv',dtype={'Gridline':str})
 c=pd.read_csv(OUT/'cohort_membership.csv',dtype={'Gridline':str})
 k=['Series','Image','Gridline'];z=g.merge(c[k+['C']],on=k,how='left',validate='many_to_one');z['F']=z.C.notna()
 rows=[]
 for (s,stage),h in z.groupby(['Series','Stage']):
  f=h[h.F];rows.append(dict(Series=s,Stage=stage,day={1:0,2:2,3:4,4:7,5:14,6:28}[stage],all=len(h),
   valid=int((h.status=='valid').sum()),F=len(f),MAN_all=h.MANwidth.mean(),MAN_F=f.MANwidth.mean(),
   MAN_zero_all=int((h.MANwidth==0).sum()),MAN_zero_valid=int(((h.MANwidth==0)&h.status.eq('valid')).sum())))
 pd.DataFrame(rows).to_csv(OUT/'selection_effect.csv',index=False)
 loo=pd.read_csv(OUT/'leave_image_out.csv');rows=[]
 for (s,q),h in loo[(loo.metric=='ccr')&(loo.day.isin([14,28]))].groupby(['Series','source']):
  p=h.pivot(index='omitted_image',columns='day',values='value');a=h[h.day==28]
  rows.append(dict(Series=s,source=q,CCR28_full=a.full.iloc[0],CCR28_min=a.value.min(),CCR28_max=a.value.max(),
   shift_min=a['shift'].min(),shift_max=a['shift'].max(),change14_28_min=(p[28]-p[14]).min(),change14_28_max=(p[28]-p[14]).max()))
 pd.DataFrame(rows).to_csv(OUT/'leave_image_out_summary.csv',index=False)
 sen=pd.read_csv(ROOT/'results/sensitivity/results.csv');assert len(sen)==120 and sen.status.eq('converged').all()
 base=sen[sen.variant=='baseline'];rows=[]
 for name,h in sen.groupby('variant'):
  z=h.merge(base,on='record_id',suffixes=('','_base'),validate='one_to_one');diff=z.width_um-z.width_um_base
  rows.append(dict(variant=name,n=len(z),mean_shift=diff.mean(),median_abs_shift=abs(diff).median(),
   max_abs_shift=abs(diff).max(),n_calls_median=z.n_calls.median(),calls_base_median=z.n_calls_base.median(),
   interval_overlap=int((np.maximum(z.L,z.L_base)<=np.minimum(z.U,z.U_base)+1e-7).sum())))
 pd.DataFrame(rows).to_csv(OUT/'algorithm_sensitivity_summary.csv',index=False)
 # Independently recompute means from a pivot with no helper from analyze_results.
 raw=[json.loads(x) for x in (ROOT/'results/application_final/results.jsonl').read_text().splitlines()]
 d=pd.DataFrame(raw);paired=pd.read_csv(OUT/'paired_records.csv',dtype={'Gridline':str})
 assert len(d)==len(paired)==15895 and d.status.eq('converged').all()
 assert np.allclose(d.width_um,d.width_mid*3.96875)
 assert np.allclose(d.width_mid,(d.L+d.U)/2)
 assert np.allclose(d.width_um.to_numpy()-d.MANwidth.to_numpy(),paired.d.to_numpy())
 pivot=d.pivot(index=k,columns='Stage',values=['width_um','MANwidth']).dropna()
 assert len(pivot)==len(c)==2070
 table=pd.read_csv(OUT/'trajectory_summary.csv');tested=0
 for (s,source,day),h in table[(table.cohort=='F')&(table.metric=='width')&(table.weight=='Gridline')].groupby(['Series','source','day']):
  stage={0:1,2:2,4:3,7:4,14:5,28:6}[day];name='width_um' if source=='Alg2LC' else 'MANwidth'
  truth=pivot.loc[s,(name,stage)].mean();assert abs(truth-h['mean'].iloc[0])<1e-9;tested+=1
 (ROOT/'results/verification/analysis_checks.json').write_text(json.dumps(dict(paired=15895,complete=2070,
  independently_recomputed_series_stage_means=tested,conversion_and_midpoint=True,CCR_identities='checked in primary analysis',
  result='passed'),indent=2))
 print('PASS independent descriptive checks',tested)

if __name__=='__main__':main()
