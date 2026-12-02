"""Descriptive RQ1–RQ3 analysis of newly computed results, never old Alg1 widths."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from analysis_helpers import ccr,summary
ROOT=Path(__file__).resolve().parents[1]
KEY=['Series','Image','Gridline'];REC=KEY+['Stage'];DAYS={1:0,2:2,3:4,4:7,5:14,6:28}

def read_runs(folder):
 f=Path(folder)/'results.jsonl'
 return pd.DataFrame(json.loads(s) for s in f.read_text(encoding='utf-8').splitlines() if s.strip())

def main():
 p=argparse.ArgumentParser();p.add_argument('--geometry',type=Path,default=ROOT/'results/geometry')
 p.add_argument('--application',required=True,type=Path);p.add_argument('--rq1',type=Path);p.add_argument('--out',type=Path,default=ROOT/'results/analysis')
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 def save(d,name):d.to_csv(a.out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.15g')
 g=pd.read_csv(a.geometry/'geometry.csv',dtype={'Gridline':str});r=read_runs(a.application)
 assert not g.duplicated(REC).any() and not r.duplicated(['record_id','configuration']).any()
 lc=r[r.configuration=='LC'].copy();expected=set(g.loc[g.status=='valid','record_id'])
 if set(lc.record_id)!=expected:raise ValueError(f'Application incomplete: {len(lc)} of {len(expected)} valid inputs')
 assert np.isfinite(lc[['L','U','width_mid','MANwidth']]).all().all()
 assert (lc.L<=lc.U+1e-8).all()
 converged=lc[lc.status=='converged'].copy()
 assert (converged.gap<=converged.epsilon+1e-8).all()
 save(g.groupby(['Series','Stage','status']).size().rename('n').reset_index(),'geometry_statuses')
 save(lc.groupby(['Series','Stage','status']).size().rename('n').reset_index(),'solver_statuses')
 save(g[g.status=='valid'].groupby(['Series','Stage']).agg(n=('record_id','size'),
   rG_median=('r_G','median'),rG_min=('r_G','min'),retained_median=('retained_ratio','median'),
   retained_p05=('retained_ratio',lambda x:x.quantile(.05)),cuts_median=('cuts','median')) .reset_index(),'geometry_summary')
 # Fixed P set: paired converged records; zeros in MANwidth remain zeros.
 d=converged.rename(columns={'width_um':'Alg2LC'})
 d['day']=d.Stage.map(DAYS);d['d']=d.Alg2LC-d.MANwidth;d['abs_d']=abs(d.d)
 d['numeric_half_gap_um']=(d.U_um-d.L_um)/2
 save(d,'paired_records')
 rq2=[]
 for label,by in [('ALL',[]),('Series',['Series']),('Stage',['day']),('Series_Stage',['Series','day'])]:
  groups=[((),d)] if not by else d.groupby(by)
  for keys,z in groups:
   if not isinstance(keys,tuple):keys=(keys,)
   ident=dict(zip(by,keys));rq2.append(dict(group=label,**ident,n=len(z),mean_d=z.d.mean(),median_d=z.d.median(),
     mean_abs=z.abs_d.mean(),rms_difference=np.sqrt(np.mean(z.d**2)),q95_abs=z.abs_d.quantile(.95),
     MAN_zero=int((z.MANwidth==0).sum()),mean_numeric_half_gap=z.numeric_half_gap_um.mean(),
     abs_d_exceeds_numeric_half_gap=int((z.abs_d>z.numeric_half_gap_um).sum())))
 save(pd.DataFrame(rq2),'rq2_summary')
 save(d.sort_values(['abs_d']+REC,ascending=[False]+[True]*4).head(20),'largest_differences')
 selection=g.merge(lc[['record_id','status']],on='record_id',how='left',suffixes=('_geometry','_solver'),validate='one_to_one')
 selection['included']=selection.status_solver.eq('converged')
 selection['MAN_bin']=pd.cut(selection.MANwidth,[-1e-9,0,20,50,100,200,np.inf])
 save(selection.groupby(['Series','Stage','MAN_bin'],observed=True).agg(n=('record_id','size'),included=('included','sum')).reset_index(),'selection_by_MANwidth')
 # F includes precisely the positions with six converged LC records and six MAN values.
 counts=d.groupby(KEY).Stage.nunique();F=counts[counts==6].reset_index()[KEY]
 if F.empty:raise ValueError('No complete six-stage common trajectories')
 long=d.merge(F,on=KEY,validate='many_to_one')
 baseline=long[long.Stage==1][KEY+['MANwidth','Alg2LC']].rename(columns={'MANwidth':'M0','Alg2LC':'A0'})
 baseline['C']=(baseline.M0>0)&(baseline.A0>0)
 long=long.merge(baseline,on=KEY,validate='many_to_one');save(baseline,'cohort_membership')
 save(baseline.groupby('Series').agg(F=('C','size'),C=('C','sum'),images=('Image','nunique')).reset_index(),'cohort_counts')
 trajectories=[]
 for source,w,w0 in [('MANwidth','MANwidth','M0'),('Alg2LC','Alg2LC','A0')]:
  z=long[KEY+['Stage','day','C','M0','A0']].copy();z['source']=source;z['width']=long[w];z['baseline']=long[w0]
  z['delta']=z.baseline-z.width;z['ccr']=ccr(z.baseline,z.width);trajectories.append(z)
 t=pd.concat(trajectories,ignore_index=True);save(t,'trajectories')
 # Numerical bound propagation, not a confidence interval or measurement uncertainty.
 b0=long[long.Stage==1][KEY+['L_um','U_um']].rename(columns={'L_um':'L0','U_um':'U0'})
 nb=long[KEY+['Stage','L_um','U_um','C']].merge(b0,on=KEY,validate='many_to_one')
 nb=nb[nb.C & (nb.L0>0)].copy()
 nb['CCR_lower']=100*(1-nb.U_um/nb.L0);nb['CCR_upper']=100*(1-nb.L_um/nb.U0)
 nb['CCR_numeric_span']=nb.CCR_upper-nb.CCR_lower
 save(nb,'ccr_numerical_bounds')
 tables=[];sensitivity=[]
 for cohort,mask in [('F',np.ones(len(t),bool)),('C',t.C.to_numpy()),
   ('C20',t.C.to_numpy()&(t.M0.to_numpy()>20)&(t.A0.to_numpy()>20)),
   ('C50',t.C.to_numpy()&(t.M0.to_numpy()>50)&(t.A0.to_numpy()>50))]:
  z=t.loc[mask]
  for (s,q,day),h in z.groupby(['Series','source','day']):
   for metric in ['width','delta']+(['ccr'] if cohort!='F' else []):
    vals=h[metric].to_numpy();im=h.groupby('Image')[metric].mean()
    for weight,x in [('Gridline',vals),('Image',im.to_numpy())]:
     stats=dict(cohort=cohort,Series=s,source=q,day=day,metric=metric,weight=weight,images=h.Image.nunique(),positions=len(h),**summary(x))
     tables.append(stats)
     if day==28:sensitivity.append(stats)
 save(pd.DataFrame(tables),'trajectory_summary');save(pd.DataFrame(sensitivity),'sensitivity_summary')
 # All five time intervals are analyzed; no predefined preference for 14–28.
 intervals=[]
 for source,h in t.groupby('source'):
  v=h.pivot(index=KEY,columns='day',values='width')
  for x,y in zip(list(DAYS.values())[:-1],list(DAYS.values())[1:]):
   z=(v[x]-v[y]).rename('decrease').reset_index();z['velocity']=z.decrease/(y-x)
   for s,k in z.groupby('Series'):intervals.append(dict(Series=s,source=source,start=x,end=y,n=len(k),
       mean_decrease=k.decrease.mean(),median_decrease=k.decrease.median(),mean_velocity=k.velocity.mean(),
       increasing=int((k.decrease<0).sum()),equal=int((k.decrease==0).sum()),decreasing=int((k.decrease>0).sum())))
 save(pd.DataFrame(intervals),'interval_summary')
 # Leave one Image out within its own Series, on fixed C, for every time point.
 loo=[]
 for (s,q,day),h in t[t.C].groupby(['Series','source','day']):
  for metric in ['width','delta','ccr']:
   main=h[metric].mean()
   for image in sorted(h.Image.unique()):
    v=h[h.Image!=image][metric];loo.append(dict(Series=s,source=q,day=day,metric=metric,omitted_image=image,
       full=main,value=v.mean(),shift=v.mean()-main,n=len(v)))
 save(pd.DataFrame(loo),'leave_image_out')
 # Independent algebraic identities and zero/negative CCR fixtures.
 assert np.isnan(ccr(0,10)) and ccr(10,20)==-100 and ccr(10,0)==100
 assert np.allclose(d.width_mid,(d.L+d.U)/2)
 for (s,q,day),h in t[t.C].groupby(['Series','source','day']):
  assert np.allclose(100*h.delta.sum()/h.baseline.sum(),np.average(h.ccr,weights=h.baseline))
 if a.rq1:
  rq=read_runs(a.rq1);assert not rq.duplicated(['record_id','configuration']).any()
  left=rq[rq.configuration=='L'];right=rq[rq.configuration=='LC']
  pair=left.merge(right,on='record_id',suffixes=('_L','_LC'),validate='one_to_one')
  assert (pair.epsilon_L==pair.epsilon_LC).all() and (pair.eta_L==pair.eta_LC).all()
  assert (pair.geometry_sha256_L==pair.geometry_sha256_LC).all()
  assert (np.maximum(pair.L_L,pair.L_LC)<=np.minimum(pair.U_L,pair.U_LC)+1e-6).all()
  for m in ['n_calls','splits','chord_calls','seconds','gap']:pair[m+'_LC_minus_L']=pair[m+'_LC']-pair[m+'_L']
  save(pair,'rq1_pairs')
  ss=[]
  for mode,h in rq.groupby('configuration'):
   conv=h[h.status=='converged'];ss.append(dict(configuration=mode,n=len(h),converged=len(conv),
     n_calls_median=h.n_calls.median(),chord_calls_median=h.chord_calls.median(),gap_median=h.gap.median(),
     converged_seconds_median=conv.seconds.median(),converged_calls_median=conv.n_calls.median()))
  save(pd.DataFrame(ss),'rq1_summary')
 audit=dict(input_records=len(g),valid_geometry=len(expected),converged=len(converged),paired=len(d),
   complete_positions=len(F),positive_baseline_positions=int(baseline.C.sum()),
   notes='Descriptive analysis; excluded failures remain missing; no physical closure imputation; no independence-based inference',
   hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [a.geometry/'geometry.csv',a.application/'results.jsonl']})
 (a.out/'analysis_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
