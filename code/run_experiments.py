"""Resumable paired L/LC runs. Geometry is read from a fixed prepared archive."""
from pathlib import Path
import argparse,json,time,hashlib,sys,platform
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from width_algorithms import ConvexPolygon,algorithm2
ROOT=Path(__file__).resolve().parents[1]

def solve_one(g,row,cfg,lc):
 S=ConvexPolygon(g['S'])
 ans=algorithm2(S,g['a'],g['b'],epsilon=cfg['epsilon_px'],eta=cfg['eta_px'],
   Lf=row.Lf,B=row.B,concavity=lc,t0=.5,max_calls=cfg['max_calls'],
   point_max_splits=cfg['point_max_splits'],partition='angle',trace=cfg['trace'],point_backend=cfg.get('backend','python'))
 result={k:v for k,v in ans.items() if k not in ('history','points')}
 digest=hashlib.sha256(b''.join(np.asarray(g[k],dtype=np.float64).tobytes() for k in ['S','a','b'])).hexdigest()
 point_results={str(t):{k:v for k,v in z.items() if k not in ('history','first')} for t,z in ans['points'].items()}
 return dict(record_id=g['record_id'],Series=row.Series,Image=int(row.Image),Image_TIFF=int(row.Image_TIFF),
   Gridline=row.Gridline,Stage=int(row.Stage),MANwidth=row.MANwidth,
   geometry_sha256=digest,point_results=point_results,**result,width_um=ans['width_mid']*cfg['pixel_to_um'],L_um=ans['L']*cfg['pixel_to_um'],U_um=ans['U']*cfg['pixel_to_um']),ans if cfg['trace'] else None

def solve_task(task):return solve_one(*task)

def warm_backend(cfg):
 if cfg.get('backend')=='numba':
  S=ConvexPolygon([(0,0),(2,0),(2,2),(0,2)])
  from width_algorithms import point_width
  point_width(S,(1.,1.),.1,partition='angle',backend='numba',max_splits=1000)

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=Path);p.add_argument('--geometry',type=Path,default=ROOT/'results/geometry')
 p.add_argument('--out',required=True,type=Path);p.add_argument('--ids',type=Path);p.add_argument('--limit',type=int);p.add_argument('--lc-only',action='store_true')
 p.add_argument('--workers',type=int,default=1)
 a=p.parse_args();cfg=json.loads(a.config.read_text());a.out.mkdir(parents=True,exist_ok=True)
 frozen=a.out/'config.json'
 if frozen.exists() and json.loads(frozen.read_text())!=cfg:raise ValueError('resume configuration mismatch')
 frozen.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
 d=pd.read_csv(a.geometry/'geometry.csv',dtype={'Gridline':str}).set_index('record_id')
 geoms=np.load(a.geometry/'geometry.npz',allow_pickle=True)['data']
 ids=set(json.loads(a.ids.read_text())) if a.ids else None
 selected=[g for g in geoms if ids is None or int(g['record_id']) in ids]
 if a.limit:selected=selected[:a.limit]
 path=a.out/'results.jsonl';done=set()
 if path.exists():
  for line in path.read_text(encoding='utf-8').splitlines():
   r=json.loads(line);done.add((r['record_id'],r['configuration']))
 start=time.perf_counter();runs=0
 tasks=[]
 for g in selected:
   modes=[True] if a.lc_only else ([False,True] if int(g['record_id'])%2==0 else [True,False])
   for lc in modes:
    mode='LC' if lc else 'L';idx=int(g['record_id'])
    if (idx,mode) in done:continue
    tasks.append((g,d.loc[idx],cfg,lc))
 pool=ProcessPoolExecutor(max_workers=a.workers,initializer=warm_backend,initargs=(cfg,)) if a.workers>1 else None
 if pool is None:warm_backend(cfg)
 answers=pool.map(solve_task,tasks,chunksize=1) if pool else map(solve_task,tasks)
 with path.open('a',encoding='utf-8') as out:
   for row,trace in answers:
    idx=int(row['record_id']);mode=row['configuration']
    out.write(json.dumps(row,ensure_ascii=False)+'\n');out.flush()
    if cfg['trace']:(a.out/f'trace_{idx}_{mode}.json').write_text(json.dumps(trace,indent=2),encoding='utf-8')
    done.add((idx,mode));runs+=1
    print(idx,mode,row['status'],row['n_calls'],row['chord_calls'],round(row['gap'],6),round(row['seconds'],3),flush=True)
    (a.out/'checkpoint.json').write_text(json.dumps(dict(completed=len(done),runs_this_session=runs,
       last_record_id=idx,last_configuration=mode,elapsed=time.perf_counter()-start),indent=2),encoding='utf-8')
 if pool:pool.shutdown()
 rows=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]
 pd.DataFrame(rows).to_csv(a.out/'results.csv',index=False,encoding='utf-8-sig')
 env=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,
   geometry_sha256=hashlib.sha256((a.geometry/'geometry.npz').read_bytes()).hexdigest())
 (a.out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')

if __name__=='__main__':main()
