"""Compare the compiled solver to saved Python point evaluations on real inputs."""
from pathlib import Path
import json,time,hashlib
import numpy as np
from width_algorithms import ConvexPolygon,point_width
ROOT=Path(__file__).resolve().parents[1]

def main():
 gs={int(g['record_id']):g for g in np.load(ROOT/'results/geometry/geometry.npz',allow_pickle=True)['data']}
 path=ROOT/'results/application/results.jsonl';rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
 checks=[];count=0;maxdiff=0.;callsdiff=0
 for row in rows[:100]:
  g=gs[row['record_id']];S=ConvexPolygon(g['S'])
  for t,p in row['point_results'].items():
   r=point_width(S,p['p'],row['eta'],partition='angle',max_splits=200000,backend='numba')
   err=max(abs(r[k]-p[k]) for k in ['ell','u','theta']);maxdiff=max(maxdiff,err)
   assert err<1e-9,(row['record_id'],t,err)
   assert r['status']==p['status']
   callsdiff+=r['calls']!=p['calls'];count+=1
 checks=dict(records=min(100,len(rows)),point_evaluations=count,max_abs_difference=maxdiff,
    points_with_different_call_counts=callsdiff,passed=True,reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    arithmetic='binary64; LLVM fastmath disabled; numerical agreement is not an interval certificate')
 (ROOT/'results/verification/compiled_backend_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
