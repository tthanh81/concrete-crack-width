"""Independent image/profile diagnostic for the 24 fixed real patches."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',required=True,type=Path);a=p.parse_args()
 csv=pd.read_csv(a.csv,dtype={'Gridline':str}).set_index(['Series','Gridline','Stage'])
 samples=np.load(ROOT/'results/illustration_inputs/samples.npz',allow_pickle=True)['data'];rows=[]
 for s in samples:
  r=s['mask_record'];ref=csv.loc[(r['series'],r['roi_id'],int(r['stage']))]
  a=np.asarray(r['A_loc'],float);b=np.asarray(r['B_loc'],float);xy=a[:,None]+(b-a)[:,None]*np.linspace(0,1,501)
  patch=s['patch'].astype(float);target=ref[[f'x{i}' for i in range(1,502)]].to_numpy(float)
  for name,weights in [('mean_RGB',[1/3]*3),('weighted_RGB',[.299,.587,.114])]:
   gray=patch@np.array(weights)
   for offset in [0.,-.5,.5]:
    values=map_coordinates(gray,[xy[1]+offset,xy[0]+offset],order=1,mode='nearest')
    rows.append(dict(Series=r['series'],tif_name=r['tif_name'],Image_CSV=int(ref.Image),Gridline=r['roi_id'],
       Stage=int(r['stage']),gray=name,offset=offset,rmse=float(np.sqrt(np.mean((values-target)**2))),
       correlation=float(np.corrcoef(values,target)[0,1]),max_abs=float(np.max(abs(values-target)))))
 out=ROOT/'results/verification/profile_alignment.csv';pd.DataFrame(rows).to_csv(out,index=False)
 d=pd.DataFrame(rows);print(d.groupby(['gray','offset']).agg(rmse_median=('rmse','median'),rmse_max=('rmse','max'),corr_min=('correlation','min')).to_string())

if __name__=='__main__':main()
