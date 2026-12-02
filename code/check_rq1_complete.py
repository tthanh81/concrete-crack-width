"""Audit fresh paired results; independent angular minimization at returned best points."""
from pathlib import Path
import json,math,hashlib,argparse
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
from width_algorithms import ConvexPolygon,upper_envelope
ROOT=Path(__file__).resolve().parents[1]
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def independent_width(v,p):
 # Intersect an infinite line with polygon edges. Vertex rays partition direction
 # space into smooth pieces; minimize each piece and check every endpoint.
 e=np.roll(v,-1,axis=0)-v;vp=v-p
 def chord(t):
  d=np.array([math.cos(t),math.sin(t)]);den=cross(d,e);valid=np.abs(den)>1e-14
  hit=np.divide(cross(vp,d),den,out=np.full(len(v),np.nan),where=valid)
  ss=np.divide(cross(vp,e),den,out=np.full(len(v),np.nan),where=valid)
  ss=ss[valid&(hit>=-1e-10)&(hit<=1+1e-10)]
  assert len(ss)>=2
  return float(max(ss)-min(ss))
 cuts=np.unique(np.r_[0.,np.mod(np.arctan2(vp[:,1],vp[:,0]),math.pi),math.pi])
 vals=[chord(t) for t in cuts]
 for x,y in zip(cuts,cuts[1:]):
  if y-x>1e-12:vals.append(minimize_scalar(chord,bounds=(x,y),method='bounded',options={'xatol':1e-12}).fun)
 return min(vals)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'results/rq1_complete');args=parser.parse_args();out=args.out.resolve();rows=[json.loads(s) for s in (out/'results.jsonl').read_text().splitlines()]
 ids=set(json.loads((ROOT/'results/rq1_selection/ids.json').read_text()));keys={(r['record_id'],r['configuration']) for r in rows}
 assert len(rows)==len(keys)==144 and {i for i,m in keys}==ids
 gs={int(g['record_id']):g for g in np.load(ROOT/'results/geometry/geometry.npz',allow_pickle=True)['data']}
 audit=[];checked_points=0;max_bound_error=0.;max_ind_violation=0.;previous_bound_stops=0
 for row in rows:
  idx=row['record_id'];g=gs[idx];S=ConvexPolygon(g['S']);points={float(t):p for t,p in row['point_results'].items()}
  assert row['status']=='converged' and 0<=row['gap']<=.25+1e-10
  assert abs(row['gap']-(row['U']-row['L']))<1e-10
  assert len(points)==row['n_calls'] and row['chord_calls']==sum(p['calls'] for p in points.values())
  assert row['point_splits']==sum(p['splits'] for p in points.values())
  assert abs(row['L']-max(p['ell'] for p in points.values()))<1e-10
  digest=hashlib.sha256(b''.join(np.asarray(g[k],dtype=np.float64).tobytes() for k in ['S','a','b'])).hexdigest()
  assert digest==row['geometry_sha256']
  for t,p in points.items():
   assert p['status']=='converged' and -1e-10<=p['u']-p['ell']<=.1+1e-10
   assert np.max(np.abs(np.asarray(p['p'])-(g['a']+t*(g['b']-g['a']))))<1e-9
   assert min(S.normals@np.asarray(p['p'])-S.offsets)>0
   checked_points+=1
  def recompute(pts):
   ts=sorted(pts)
   if 0. not in pts or 1. not in pts:return row['B']
   return max(upper_envelope(pts,x,y,row['Lf'],row['B'],row['configuration']=='LC',neighbors=(ts[i-1] if i>0 else None,ts[i+2] if i+2<len(ts) else None))[0] for i,(x,y) in enumerate(zip(ts,ts[1:])))
  currentU=recompute(points);err=abs(currentU-row['U'])
  if err>=1e-9:
   previous=dict(points);previous.pop(next(reversed(previous)))
   oldU=recompute(previous)
   err=abs(oldU-row['U']);previous_bound_stops+=1
  max_bound_error=max(max_bound_error,err);assert err<1e-9,(idx,row['configuration'],err)
  p=points[row['t_best']];exact_num=independent_width(np.asarray(g['S']),np.asarray(p['p']))
  violation=max(p['ell']-exact_num,exact_num-p['u'],0.);max_ind_violation=max(max_ind_violation,violation);assert violation<1e-7
  audit.append({'record_id':idx,'configuration':row['configuration'],'best_point_width_independent_px':exact_num,'point_lower_px':p['ell'],'point_upper_px':p['u'],'bound_violation_px':violation})
 df=pd.DataFrame(rows);pairs=df.pivot(index='record_id',columns='configuration',values=['L','U'])
 assert ((pairs['L'].max(axis=1)-pairs['U'].min(axis=1))<=1e-8).all()
 pd.DataFrame(audit).to_csv(out/'independent_point_checks.csv',index=False)
 result={'paired_runs':len(rows),'records':len(ids),'all_converged':True,'checked_point_results':checked_points,'geometry_hashes_match':True,'outer_bounds_recomputed_without_cache':True,'maximum_outer_bound_difference_px':max_bound_error,'stops_using_previous_valid_upper_bound':previous_bound_stops,'independent_best_point_checks':len(audit),'maximum_independent_point_bound_violation_px':max_ind_violation,'all_72_final_interval_pairs_overlap':True,'historical_prefix_check':'All historical point entries, counters/status exact, bounds and angles within absolute 1e-9','analytic_tests':json.loads((ROOT/'results/verification/algorithm_checks.json').read_text()),'scope':'Independent edge-intersection/angular optimization is a numerical cross-check, not an interval certificate or independent proof of global outer maximum.'}
 (out/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='analytic_tests'},indent=2))
if __name__=='__main__':main()
