"""Replay cached-mask inference and audit RGB/BGR handling on eight fixed samples."""
from pathlib import Path
import os,json,hashlib,gc
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'results/yolo_settings'))
import numpy as np
import torch
from shapely.geometry import Polygon
from shapely.ops import unary_union
from segmentation_from_notebook import YOLO,LogOddsPredictor,logodds_to_polygons

def geometry(outers,holes):
 parts=[]
 for a,b in zip(outers,holes):
  q=Polygon(a,b)
  if not q.is_valid:raise ValueError('invalid contour')
  if not q.is_empty:parts.append(q)
 return unary_union(parts)

def main():
 torch.set_num_threads(2)
 out=ROOT/'results/inference_check';out.mkdir(exist_ok=True)
 samples=np.load(ROOT/'results/illustration_inputs/samples.npz',allow_pickle=True)['data']
 weights=ROOT/'data/training/yolo26n_self_healing_finetuned/weights/best.pt'
 model=YOLO(str(weights));predictor=LogOddsPredictor(overrides=dict(model=str(weights),conf=.25,iou=.7,
   imgsz=640,batch=1,device='cpu',save=False,verbose=False))
 predictor.setup_model(model.model);rows=[];newrecords=[]
 for sample in samples:
  rec=sample['mask_record']
  if int(rec['stage']) not in [1,6]:continue
  patch=sample['patch'];cached=geometry(rec['masks_xy'],rec['masks_holes'])
  polys={}
  for mode in ['legacy_rgb_array','correct_bgr_array']:
   image=patch if mode.startswith('legacy') else np.ascontiguousarray(patch[...,::-1])
   results=list(predictor(source=[image]));lo=predictor.batch_logodds[0];outers=[];holes=[]
   if lo is not None:
    for field in lo:
     os_,hs_=logodds_to_polygons(field);outers.extend(os_);holes.extend(hs_)
   q=geometry(outers,holes);polys[mode]=q
   union=cached.union(q).area;iou=cached.intersection(q).area/union if union>0 else 1.
   rows.append(dict(series=rec['series'],tif_name=rec['tif_name'],roi_id=rec['roi_id'],stage=rec['stage'],mode=mode,
      cached_polygons=len(rec['masks_xy']),new_polygons=len(outers),cache_IoU=iou,cached_area=cached.area,new_area=q.area,
      mean_abs_red_blue=float(np.mean(abs(patch[...,0].astype(float)-patch[...,2].astype(float)))) ))
   newrecords.append(dict(key=(rec['series'],rec['tif_name'],rec['roi_id'],rec['stage']),mode=mode,outers=outers,holes=holes))
  print(rec['tif_name'],rec['roi_id'],rec['stage'],rows[-2]['cache_IoU'],rows[-1]['cache_IoU'],flush=True)
 metadata=dict(weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),torch=torch.__version__,
    end2end=bool(getattr(model.model.model[-1],'end2end',False)),device='CPU',conf=.25,iou=.7,imgsz=640,
    scope='8 fixed real patches; replay inference only, no retraining and no test-set reevaluation')
 (out/'inference_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
 (out/'inference_comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 np.savez_compressed(out/'inference_contours.npz',data=np.array(newrecords,dtype=object))

if __name__=='__main__':main()
