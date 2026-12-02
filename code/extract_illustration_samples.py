"""Select one median valid Stage-1 Gridline per available TIFF; keep all six stages."""
from pathlib import Path
import argparse,json,gc
import numpy as np
from prepare_geometry import prepare
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--patches',required=True,type=Path);p.add_argument('--masks',required=True,type=Path);a=p.parse_args()
 out=ROOT/'results/illustration_inputs';out.mkdir(exist_ok=True);samples=[];selection=[]
 for patchfile in sorted(a.patches.glob('patch_*.npz')):
  if patchfile.stat().st_size==0:continue
  maskfile=a.masks/patchfile.name.replace('patch_','mask_',1)
  records=np.load(maskfile,allow_pickle=True)['data'];candidates=[]
  for r in records:
   if int(r['stage'])!=1:continue
   info,g=prepare(r)
   if g is not None:candidates.append((str(r['roi_id']),r))
  candidates.sort(key=lambda z:z[0]);roi=candidates[len(candidates)//2][0]
  data=np.load(patchfile,allow_pickle=True)['data']
  pm={(str(r['roi_id']),int(r['stage'])):r for r in data if str(r['roi_id'])==roi}
  for r in records:
   if str(r['roi_id'])!=roi:continue
   key=(roi,int(r['stage']));patch=pm[key]['patch']
   # Confirm coordinates came from the same ROI and patch construction.
   assert np.allclose(pm[key]['A_loc'],r['A_loc'],atol=1e-7)
   assert np.allclose(pm[key]['B_loc'],r['B_loc'],atol=1e-7)
   info,g=prepare(r)
   samples.append(dict(patch=patch,mask_record=r,info=info,geometry=g))
  selection.append(dict(patch_file=patchfile.name,mask_file=maskfile.name,roi_id=roi,
       candidate_count=len(candidates),criterion='median lexicographic Gridline among valid Stage-1 geometries; no result-based selection'))
  del data,pm,records;gc.collect();print(patchfile.name,roi,flush=True)
 np.savez_compressed(out/'samples.npz',data=np.array(samples,dtype=object))
 (out/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
 print('Saved',len(samples),'samples')

if __name__=='__main__':main()
