"""Propagate the two replayed color conventions through the personal pipeline."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from prepare_geometry import prepare
from width_algorithms import ConvexPolygon,algorithm2
from run_experiments import warm_backend
ROOT=Path(__file__).resolve().parents[1]

def main():
 samples=np.load(ROOT/'results/illustration_inputs/samples.npz',allow_pickle=True)['data']
 def key(r):return (r['series'],r['tif_name'],r['roi_id'],int(r['stage']))
 lookup={key(s['mask_record']):s['mask_record'] for s in samples}
 contours=np.load(ROOT/'results/inference_check/inference_contours.npz',allow_pickle=True)['data']
 warm_backend({'backend':'numba'});rows=[]
 for item in contours:
  rec=dict(lookup[tuple(item['key'])]);rec['masks_xy']=item['outers'];rec['masks_holes']=item['holes']
  info,g=prepare(rec,.1);row=dict(Series=rec['series'],Gridline=rec['roi_id'],Stage=int(rec['stage']),
    mode=item['mode'],geometry_status=info['status'])
  if g is not None:
   z=algorithm2(ConvexPolygon(g['S']),g['a'],g['b'],epsilon=.25,eta=.1,Lf=info['Lf'],B=info['B'],
      concavity=True,max_calls=1025,point_max_splits=1000000,trace=False,point_backend='numba')
   row.update(status=z['status'],width_um=z['width_mid']*3.96875,L=z['L'],U=z['U'],gap=z['gap'],
     S_area=info['S_area'],p0=info['p0'],B=info['B'],rG=info['r_G'])
  rows.append(row);print(row,flush=True)
 out=ROOT/'results/inference_check'
 pd.DataFrame(rows).to_csv(out/'width_color_sensitivity.csv',index=False)
 (out/'width_color_sensitivity.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')

if __name__=='__main__':main()
