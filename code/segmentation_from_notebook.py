"""Read-only notebook cell 6, extracted definitions only; caller controls RGB/BGR."""
import gc
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from contourpy import FillType, contour_generator
from ultralytics import YOLO
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from ultralytics.utils import ops
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.7
IMGSZ = 640
LOGODDS_LEVEL = 0.0
BATCH_SIZE = 32
OUTSIDE_BOX_LOGODDS = -10.0
PAD_LOGODDS = -20.0
ZERO_EDGE_EPS = 1e-06

class LogOddsPredictor(SegmentationPredictor):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_logodds = []

    def postprocess(self, preds, img, orig_imgs):
        self.batch_logodds = []
        return super().postprocess(preds, img, orig_imgs)

    def construct_result(self, pred, img, orig_img, img_path, proto):
        if pred.shape[0] > 0:
            c, mh, mw = proto.shape
            logits_lr = (pred[:, 6:] @ proto.float().view(c, -1)).view(1, -1, mh, mw)
            logits_up = F.interpolate(logits_lr, img.shape[2:], mode='bilinear', align_corners=False)
            logits_hr = ops.scale_masks(logits_up, orig_img.shape[:2])[0]
            boxes_orig = ops.scale_boxes(img.shape[2:], pred[:, :4].clone(), orig_img.shape)
            logits_hr = ops.crop_mask(torch.clamp(logits_hr - OUTSIDE_BOX_LOGODDS, min=0.0), boxes_orig) + OUTSIDE_BOX_LOGODDS
            self.batch_logodds.append(logits_hr.detach().cpu().numpy())
        else:
            self.batch_logodds.append(None)
        return super().construct_result(pred, img, orig_img, img_path, proto)

def clean_ring(ring: np.ndarray) -> np.ndarray | None:
    if len(ring) < 3:
        return None
    keep = np.ones(len(ring), dtype=bool)
    keep[1:] = np.linalg.norm(ring[1:] - ring[:-1], axis=1) >= ZERO_EDGE_EPS
    ring = ring[keep]
    if len(ring) >= 2 and np.linalg.norm(ring[0] - ring[-1]) < ZERO_EDGE_EPS:
        ring = ring[:-1]
    return ring.astype(np.float32) if len(ring) >= 3 else None

def logodds_to_polygons(lo_2d: np.ndarray, level: float=LOGODDS_LEVEL):
    field = np.pad(lo_2d.astype(np.float64), 1, mode='constant', constant_values=PAD_LOGODDS)
    xs = np.arange(-1, lo_2d.shape[1] + 1, dtype=np.float64)
    ys = np.arange(-1, lo_2d.shape[0] + 1, dtype=np.float64)
    pts_list, offs_list = contour_generator(x=xs, y=ys, z=field, fill_type=FillType.OuterOffset).filled(level, np.inf)
    outers, holes_per_outer = ([], [])
    for pts, offs in zip(pts_list, offs_list):
        outer = clean_ring(pts[offs[0]:offs[1]])
        if outer is None:
            continue
        holes = [h for k in range(1, len(offs) - 1) if (h := clean_ring(pts[offs[k]:offs[k + 1]])) is not None]
        outers.append(outer)
        holes_per_outer.append(holes)
    return (outers, holes_per_outer)
