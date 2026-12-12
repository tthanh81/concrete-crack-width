"""Original contour conversion definitions; no model import."""
import numpy as np
from contourpy import FillType,contour_generator
ZERO_EDGE_EPS=1e-6
PAD_LOGODDS=-20.0
LOGODDS_LEVEL=0.0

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
