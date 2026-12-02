"""LC sensitivity with fixed convex S and predefined 24-record sample."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import pandas as pd
from width_algorithms import ConvexPolygon,algorithm2
from run_experiments import warm_backend
ROOT=Path(__file__).resolve().parents[1]

def main():
    ids=set(json.loads((ROOT/'results/rq1_selection/sensitivity_ids.json').read_text()))
    geoms=np.load(ROOT/'results/geometry/geometry.npz',allow_pickle=True)['data']
    info=pd.read_csv(ROOT/'results/geometry/geometry.csv').set_index('record_id')
    out=ROOT/'results/sensitivity';out.mkdir(exist_ok=True)
    warm_backend({'backend':'numba'});rows=[]
    variants=[('baseline',.1,.25,.1),('trim05',.05,.25,.1),('trim20',.2,.25,.1),
              ('eps0125',.1,.125,.05),('eps05',.1,.5,.1)]
    with (out/'results.jsonl').open('w',encoding='utf-8') as f:
      for g in geoms:
        if int(g['record_id']) not in ids:continue
        S=ConvexPolygon(g['S']);v=(g['b']-g['a'])/.8;c=g['a']-.1*v;d=c+v;r=info.loc[g['record_id']]
        for name,trim,eps,eta in variants:
          a=c+trim*v;b=d-trim*v;k=S.segment_data(a,b)
          z=algorithm2(S,a,b,epsilon=eps,eta=eta,Lf=k['Lf'],B=k['B'],concavity=True,t0=.5,
                 max_calls=1025,point_max_splits=1000000,trace=False,point_backend='numba')
          row=dict(record_id=int(g['record_id']),Series=r.Series,Stage=int(r.Stage),variant=name,trim=trim,
                   epsilon=eps,eta=eta,rG=k['r_G'],Lf=k['Lf'],width_um=z['width_mid']*3.96875,
                   L=z['L'],U=z['U'],gap=z['gap'],status=z['status'],n_calls=z['n_calls'],chord_calls=z['chord_calls'])
          rows.append(row);f.write(json.dumps(row)+'\n');f.flush();print(row,flush=True)
    pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(selected_ids=sorted(ids),variants=variants,
        fixed='same S; only trim or tolerance changes; no complete-cohort physical inference'),indent=2))

if __name__=='__main__':main()
