"""Same frozen RQ1 inputs and solver; remove only the outer call ceiling."""
from pathlib import Path
import sys,json,math,hashlib,platform,time,argparse
import numpy as np,pandas as pd,numba,llvmlite
from run_experiments import solve_one,warm_backend
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'results/rq1_complete');args=parser.parse_args()
 out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 cfg=json.loads((ROOT/'code/rq1_tolerance_config.json').read_text());cfg['max_calls']=math.inf
 protocol={**cfg,'max_calls':None,'purpose':'Paired RQ1 until identical tolerance; no outer call ceiling; original 72 IDs, point solver, and inner split ceiling unchanged','continuation':'fresh deterministic solves, no reuse of old point states','time_comparison':'new L and LC runs on the same machine; no pooling of historical timings'}
 protocol.pop('retry_rule',None)
 if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=protocol:raise ValueError('resume configuration mismatch')
 (out/'config.json').write_text(json.dumps(protocol,indent=2))
 old=[json.loads(s) for s in (ROOT/'results/rq1_tolerance_cached/results.jsonl').read_text().splitlines()]
 oldmap={(x['record_id'],x['configuration']):x for x in old};bad={x['record_id'] for x in old if x['status']!='converged'}
 ids=json.loads((ROOT/'results/rq1_selection/ids.json').read_text());assert len(set(ids))==72
 gs={int(g['record_id']):g for g in np.load(ROOT/'results/geometry/geometry.npz',allow_pickle=True)['data']}
 df=pd.read_csv(ROOT/'results/geometry/geometry.csv',dtype={'Gridline':str}).set_index('record_id')
 order=sorted(ids,key=lambda i:(i not in bad,i));path=out/'results.jsonl';done=set()
 if path.exists():done={(r['record_id'],r['configuration']) for r in map(json.loads,path.read_text().splitlines())}
 warm_backend(cfg)
 env={'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'numpy':np.__version__,'pandas':pd.__version__,'numba':numba.__version__,'llvmlite':llvmlite.__version__,'geometry_sha256':sha(ROOT/'results/geometry/geometry.npz'),'ids_sha256':sha(ROOT/'results/rq1_selection/ids.json'),'solver_sha256':sha(ROOT/'code/width_algorithms.py'),'inner_sha256':sha(ROOT/'code/point_width_numba.py')}
 (out/'environment.json').write_text(json.dumps(env,indent=2))
 with path.open('a') as f:
  for idx in order:
   for lc in ([False,True] if idx%2==0 else [True,False]):
    mode='LC' if lc else 'L'
    if (idx,mode) in done:continue
    ans,_=solve_one(gs[idx],df.loc[idx],cfg,lc);ref=oldmap[idx,mode]
    assert ans['geometry_sha256']==ref['geometry_sha256']
    assert ans['epsilon']==ref['epsilon'] and ans['eta']==ref['eta']
    for t,p in ref['point_results'].items():
     q=ans['point_results'][t]
     for k in ['ell','u','calls','splits','theta','status']:
      assert (q[k]==p[k] if k in ['calls','splits','status'] else math.isclose(q[k],p[k],rel_tol=0,abs_tol=1e-9)),(idx,mode,t,k,q[k],p[k])
    if ref['status']=='converged':
     for k in ['L','U','gap','n_calls','chord_calls','status','t_best','theta_best']:
      assert (ans[k]==ref[k] if k in ['n_calls','chord_calls','status'] else math.isclose(ans[k],ref[k],rel_tol=0,abs_tol=1e-9)),(idx,mode,k)
    ans['historical_prefix_matches']=True;ans['historical_float_atol']=1e-9
    f.write(json.dumps(ans)+'\n');f.flush();done.add((idx,mode))
    print(json.dumps({'completed':len(done),'id':idx,'mode':mode,'status':ans['status'],'calls':ans['n_calls'],'chords':ans['chord_calls'],'gap':ans['gap'],'seconds':ans['seconds']}),flush=True)
    (out/'checkpoint.json').write_text(json.dumps({'completed':len(done),'last_id':idx,'last_mode':mode}))
 rows=[json.loads(s) for s in path.read_text().splitlines()];pd.DataFrame([{k:v for k,v in r.items() if k!='point_results'} for r in rows]).to_csv(out/'results.csv',index=False)
 print('COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
