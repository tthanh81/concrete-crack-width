"""Logit extraction for 640x640 RGB patches; pinned Ultralytics environment."""
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from ultralytics.engine.results import Results
from ultralytics.utils import ops

class LogitPredictor(SegmentationPredictor):
    def construct_result(self, pred, img, orig_img, img_path, proto):
        h, w = orig_img.shape[:2]
        if img.shape[2:] != (h,w):
            raise ValueError("This implementation requires 640-square inputs without letterbox padding")
        c,mh,mw=proto.shape
        if len(pred):
            logits=(pred[:,6:] @ proto.float().view(c,-1)).view(-1,mh,mw)
            logits=F.interpolate(logits[None],size=(h,w),mode="bilinear",align_corners=False)[0]
            # crop_mask on ones follows the installed loader's bbox convention.
            logits=ops.crop_mask(logits.clamp(min=-10.0)+10.0,pred[:,:4])-10.0
            masks=(logits>0).to(torch.uint8)
            keep=masks.amax((-2,-1))>0
            logits=logits[keep];pred=pred[keep];masks=masks[keep]
        else:
            logits=torch.empty((0,h,w),device=proto.device,dtype=torch.float32)
            masks=torch.empty((0,h,w),device=proto.device,dtype=torch.uint8)
        pred[:,:4]=ops.scale_boxes(img.shape[2:],pred[:,:4],orig_img.shape)
        result=Results(orig_img,path=img_path,names=self.model.names,boxes=pred[:,:6],masks=masks if len(masks) else None)
        result.saved_instance_logits=logits.detach().cpu().numpy().astype(np.float32)
        return result

def infer(model,patch):
    if patch.shape!=(640,640,3) or patch.dtype!=np.uint8:
        raise ValueError("Expected 640x640 RGB uint8 patch")
    result=model.predict(source=np.ascontiguousarray(patch[:,:,::-1]),
        imgsz=640,conf=0.25,iou=0.7,device="cpu",
        retina_masks=False,verbose=False,save=False,predictor=LogitPredictor)[0]
    instance=result.saved_instance_logits
    merged=instance.max(axis=0) if len(instance) else np.full((640,640),-10,dtype=np.float32)
    return instance,merged,merged>0
