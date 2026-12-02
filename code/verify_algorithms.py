"""Independent analytic fixtures, legacy trace reproduction, and failure tests."""
from pathlib import Path
import sys,json,math,importlib.util,csv
import numpy as np
from width_algorithms import Disk,ConvexPolygon,point_width,algorithm2,upper_envelope
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/verification';OUT.mkdir(parents=True,exist_ok=True)

def clean(r):return {k:v for k,v in r.items() if k not in ('history','first','points')}

def main():
 checks=[]
 def check(name,condition):
  checks.append(dict(check=name,passed=bool(condition)))
  assert condition,name
 S=Disk();r=point_width(S,(.2,.3),.1,trace=True)
 check('disk219',r['splits']==219 and r['calls']==443)
 check('disk interval',r['ell']<=2*math.sqrt(.87)<=r['u'] and r['gap']<=.1)
 legacy=ROOT/'verification/reference_sources/legacy_disk.py'
 spec=importlib.util.spec_from_file_location('legacy_disk',legacy);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 old,oh,oreg,osp=mod.run(.1)
 # Compare every state, selected arc, radius, and direction, not just final values.
 for a,b in zip(oh,r['history']):
  assert a['k']==b['k']
  for oldkey,newkey in [('lower','ell'),('upper','u'),('gap','gap'),('split_radius','radius')]:assert abs(a[oldkey]-b[newkey])<1e-9,(a['k'],oldkey)
  for oldkey,newkey in [('split_interval_left_deg','selected_left'),('split_interval_right_deg','selected_right'),('best_theta_deg','theta')]:assert abs(math.radians(a[oldkey])-b[newkey])<1e-9,(a['k'],oldkey)
 check('legacy all220 states and selected arcs',len(oh)==len(r['history'])==220)
 saved=ROOT/'verification/reference_sources/220_trang_thai.csv'
 if saved.exists():
  with saved.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
  check('uploaded saved states220',len(rows)==220)
 results={'alg1':r,'legacy_summary':old}
 exact=2*math.sqrt(.91)
 for B,tag in [(2.,''),(exact,'_chord')]:
  for lc in [False,True]:
   ans=algorithm2(S,(-.4,.3),(.2,.3),epsilon=.02,eta=.01,Lf=2.4,B=B,
      concavity=lc,partition='radius',max_calls=200,trace=True)
   check(f'outer {lc} {tag}',ans['status']=='converged' and ans['L']<=exact<=ans['U'] and ans['gap']<=.02)
   for t,p in ans['points'].items():
    value=2*math.sqrt(.91-(-.4+.6*t)**2);assert p['ell']<=value+1e-11<=p['u']+1e-11
   for h in ans['history']:
    assert h['L']<=exact<=h['U']+1e-10
    for I in h['intervals']:
     for t in np.linspace(I['x'],I['y'],31):
      upper=min(m*(t-I['x'])+c for m,c,n in I['lines'])
      assert 2*math.sqrt(.91-(-.4+.6*t)**2)<=upper+1e-9
   results[('LC' if lc else 'L')+tag]=ans
 # Rectangle centre and trapezoid provide independent polygon fixtures.
 for name,vertices,p,exactp in [('rectangle',[(0,0),(5,0),(5,2),(0,2)],(2.5,1),2.),
    ('trapezoid',[(0,0),(5,0),(4,2),(1,2)],(2.25,.75),2.),
    ('triangle',[(0,0),(2,0),(1,math.sqrt(3))],(1,math.sqrt(3)/3),4/3)]:
  poly=ConvexPolygon(vertices)
  for part in ['radius','angle']:
   ans=point_width(poly,p,.02,partition=part,max_splits=100000)
   check(f'{name}_{part}',ans['status']=='converged' and ans['ell']<=exactp+1e-9<=ans['u']+1e-9)
   results[name+'_'+part]=ans
 constant=algorithm2(S,(.2,.3),(.2,.3),epsilon=.02,eta=.01,Lf=0.,B=2.,concavity=True)
 check('constant gamma',constant['n_calls']==1 and constant['status']=='converged')
 limited=algorithm2(S,(-.4,.3),(.2,.3),epsilon=.02,eta=.01,Lf=2.4,B=2.,concavity=True,max_calls=1)
 check('outer budget status',limited['status']=='budget' and limited['U']>=exact)
 failed=algorithm2(S,(-.4,.3),(.2,.3),epsilon=.02,eta=.01,Lf=2.4,B=2.,point_max_splits=0)
 check('point failure propagated',failed['status']=='point_budget')
 for t0 in [0.,1.]:
  ans=algorithm2(S,(-.4,.3),(.2,.3),epsilon=.02,eta=.01,Lf=2.4,B=2.,concavity=True,t0=t0)
  check(f'endpoint t0 {t0}',ans['status']=='converged' and ans['L']<=exact<=ans['U'])
 try:point_width(S,(1.,0.),.1)
 except ValueError:check('boundary rejected',True)
 else:check('boundary rejected',False)
 # Concave quadratics with inexact bounds: check each affine upper bound separately.
 rng=np.random.default_rng(42)
 for _ in range(200):
  curv=rng.uniform(0,5);slope=rng.uniform(-2,2);intercept=10
  ts=sorted(rng.uniform(0,1,6));fun=lambda t:intercept+slope*t-curv*t*t
  pts={t:dict(ell=fun(t)-rng.uniform(0,.1),u=fun(t)+rng.uniform(0,.1)) for t in ts}
  Lf=abs(slope)+2*curv;B=20
  for x,y in zip(ts,ts[1:]):
   uL,_=upper_envelope(pts,x,y,Lf,B,False);uC,info=upper_envelope(pts,x,y,Lf,B,True)
   assert uC<=uL+1e-10
   assert all(fun(t)<=min(m*(t-x)+c for m,c,n in info['lines'])+1e-9 for t in np.linspace(x,y,21))
 check('200 random concave inexact cases',True)
 (OUT/'algorithm_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 (OUT/'algorithm_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 print(json.dumps({k:clean(v) if isinstance(v,dict) else v for k,v in results.items()},indent=2))
 print('PASSED',len(checks),flush=True)

if __name__=='__main__':main()
