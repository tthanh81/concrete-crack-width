"""Compare cached outer bounds with all saved uncached 72-case budget outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from width_algorithms import ConvexPolygon,algorithm2
from run_experiments import warm_backend
ROOT=Path(__file__).resolve().parents[1]

def main():
 g={int(x['record_id']):x for x in np.load(ROOT/'results/geometry/geometry.npz',allow_pickle=True)['data']}
 d=pd.read_csv(ROOT/'results/geometry/geometry.csv').set_index('record_id')
 old=[json.loads(s) for s in (ROOT/'results/rq1_budget/results.jsonl').read_text(encoding='utf-8').splitlines()]
 warm_backend({'backend':'numba'});checked=0
 for r in old:
  z=g[r['record_id']];k=d.loc[r['record_id']]
  a=algorithm2(ConvexPolygon(z['S']),z['a'],z['b'],epsilon=.25,eta=.1,Lf=k.Lf,B=k.B,
       concavity=r['configuration']=='LC',max_calls=129,point_max_splits=200000,trace=False,point_backend='numba')
  for name in ['L','U','gap','width_mid','t_best','ell_best','u_best','theta_best','n_calls','splits','chord_calls','status']:
   assert a[name]==r[name],(r['record_id'],r['configuration'],name,a[name],r[name])
  checked+=1
 (ROOT/'results/verification/outer_cache_checks.json').write_text(json.dumps(dict(checked_runs=checked,
   compared_fields=['L','U','gap','width_mid','t_best','ell_best','u_best','theta_best','n_calls','splits','chord_calls','status'],
   result='exact equality; caches keyed by interval endpoints and both neighbors; point bounds immutable'),indent=2))
 print('PASS',checked)

if __name__=='__main__':main()
