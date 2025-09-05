import numpy as np
import cv2
from dataclasses import dataclass

# Parameters
HAZARD_MAX_DIST_M = 2.0     # max distance to consider hazards (meters)
H_UP_M            = 0.08    # step/curb height threshold (above plane)
H_DOWN_M          = 0.08    # dropoff threshold (below plane)
GAP_MARGIN_M      = 0.12    # required depth gap beyond plane to call drop
EDGE_TH           = 15
MIN_BLOB_PX       = 120
MIN_THICK_PX      = 8       # reject thin halos
D_MIN_M           = 0.3

@dataclass
class Hazard:
    kind: str           # "dropoff" | "stepup"
    dist_m: float
    width_m: float
    height_m: float
    mask: np.ndarray

def build_walk_roi(shape, mode="narrow"):
    # Trapezoid shape to only compute within
    H, W = shape
    mask = np.zeros((H, W), np.uint8)
    top_w = int(0.6 * W) if mode != "wide" else int(0.8 * W)
    bot_w = int(0.9 * W)
    top_y = int(0.45 * H)
    bot_y = H - 1
    top_x0 = (W - top_w)//2; top_x1 = top_x0 + top_w
    bot_x0 = (W - bot_w)//2; bot_x1 = bot_x0 + bot_w
    poly = np.array([[bot_x0, bot_y],[bot_x1, bot_y],[top_x1, top_y],[top_x0, top_y]], dtype=np.int32)
    cv2.fillConvexPoly(mask, poly, 1)
    return mask.astype(bool)

def depth_edge_mask(depth_u16, alpha=0.03, edge_th=EDGE_TH):
    img8 = cv2.convertScaleAbs(depth_u16, alpha=alpha)
    gx = cv2.Sobel(img8, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(img8, cv2.CV_16S, 0, 1, ksize=3)
    g = cv2.convertScaleAbs(gx) + cv2.convertScaleAbs(gy)
    return g >= edge_th

def _connected_components(mask_bool, min_px=MIN_BLOB_PX):
    mask_u8 = mask_bool.astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    return [(labels == i) for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] >= min_px]

def _width_m_from_blob(blob, fx, dist_m):
    ys, xs = np.where(blob)
    if xs.size == 0: return 0.0
    return float((xs.max() - xs.min()) / fx * dist_m)

def _filter_min_thickness(blobs):
    out = []
    for b in blobs:
        y, x = np.where(b)
        if x.size == 0: continue
        h = (y.max() - y.min()) + 1
        w = (x.max() - x.min()) + 1
        if h >= MIN_THICK_PX and w >= MIN_THICK_PX:
            out.append(b)
    return out

def detect_dropoffs(depth_m, plane_depth_m, height_m, roi_mask, edge_mask, fx, ignore_mask=None):
    # Dropoff requires negative height. Ignores halos near objects
    valid_pd = np.isfinite(plane_depth_m) & (plane_depth_m >= D_MIN_M) & (plane_depth_m <= HAZARD_MAX_DIST_M)
    valid_d  = np.isfinite(depth_m)      & (depth_m      >= D_MIN_M) & (depth_m      <= HAZARD_MAX_DIST_M)

    gap   = (valid_pd & valid_d) & ((depth_m - plane_depth_m) > max(GAP_MARGIN_M, H_DOWN_M))
    below = np.isfinite(height_m) & (height_m < -H_DOWN_M)

    candidate = (gap | below) & roi_mask & edge_mask
    if ignore_mask is not None:
        candidate &= ~ignore_mask

    k3 = np.ones((3,3), np.uint8)
    candidate = cv2.erode(candidate.astype(np.uint8), k3, 1).astype(bool)
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN, k3, 1).astype(bool)

    blobs = _connected_components(candidate, min_px=int(MIN_BLOB_PX * 0.8))
    blobs = _filter_min_thickness(blobs)

    hazards = []
    for b in blobs:
        pd_blob = plane_depth_m[b]
        pd_blob = pd_blob[np.isfinite(pd_blob)]
        if pd_blob.size == 0:
            continue
        dist = float(np.nanmedian(pd_blob))
        if dist < D_MIN_M or dist > HAZARD_MAX_DIST_M:
            continue
        width_m = _width_m_from_blob(b, fx, dist)
        hazards.append(Hazard(kind="dropoff", dist_m=dist, width_m=abs(width_m), height_m=0.0, mask=b))
    return hazards

