from __future__ import annotations
import numpy as np
from collections import deque
from typing import Deque, Optional, Dict, List, Tuple
import cv2

# Track depth history
class DepthHistory:
    def __init__(self, maxlen: int = 3):
        self.buf: Deque[Tuple[np.ndarray, Optional[float]]] = deque(maxlen=maxlen)

    def push(self, depth_mm: np.ndarray, ts_s: Optional[float] = None):
        self.buf.append((depth_mm, ts_s))

    def has_enough(self) -> bool:
        return len(self.buf) > 0

    def temporal_median(self) -> np.ndarray:
        #Return per-pixel median across buffered frames as float32 mm.
        if not self.buf:
            raise ValueError("DepthHistory empty")
        stack = np.stack([d for (d, _) in self.buf], axis=0)  # (T,H,W)
        med = np.median(stack, axis=0)
        return med.astype(np.float32)

    def last_k(self, k: int) -> List[Tuple[np.ndarray, Optional[float]]]:
        if k <= 0:
            return []
        k = min(k, len(self.buf))
        return list(self.buf)[-k:]


def _resize_mask_to_depth(mask_rgb: np.ndarray, depth_shape: Tuple[int,int]) -> np.ndarray:
    H_d, W_d = depth_shape
    Hm, Wm = mask_rgb.shape[:2]
    if (Hm, Wm) == (H_d, W_d):
        return mask_rgb.astype(bool)
    return cv2.resize(mask_rgb.astype(np.uint8), (W_d, H_d), interpolation=cv2.INTER_NEAREST).astype(bool)


def _build_background_mask(depth_shape: Tuple[int,int],
                           masks_rgb: List[np.ndarray],
                           dilate_px: int = 0) -> np.ndarray:
    H_d, W_d = depth_shape
    if not masks_rgb:
        return np.ones((H_d, W_d), dtype=bool)
    union = np.zeros((H_d, W_d), dtype=bool)
    for m_rgb in masks_rgb:
        try:
            union |= _resize_mask_to_depth(m_rgb, (H_d, W_d))
        except Exception:
            continue
    if dilate_px > 0:
        k = 2 * max(1, int(dilate_px)) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        union = cv2.dilate(union.astype(np.uint8), kernel, iterations=1).astype(bool)
    return ~union

def estimate_ego_rdot_background(depth_hist: DepthHistory,
                                 masks_rgb: List[np.ndarray],
                                 depth_shape: Tuple[int,int],
                                 dt_s: float,
                                 mad_k: float = 1.5,
                                 mad_floor: float = 0.05,
                                 min_bg_px: int = 5000,
                                 dilate_px: int = 0) -> Optional[Tuple[float, int, float, float]]:

    # Two-frame ego radial speed from background pixels not covered by YOLO masks
    if len(depth_hist.buf) < 2 or dt_s <= 0:
        return None

    d1_mm, _ = depth_hist.buf[-2]
    d2_mm, _ = depth_hist.buf[-1]
    H_d, W_d = d2_mm.shape[:2]

    bg = _build_background_mask((H_d, W_d), masks_rgb, dilate_px=dilate_px)

    valid = (d1_mm > 0) & (d2_mm > 0) & np.isfinite(d1_mm) & np.isfinite(d2_mm) & bg
    if valid.sum() < min_bg_px:
        return None

    dr_m = (d2_mm.astype(np.float32) - d1_mm.astype(np.float32)) * 0.001
    rr = dr_m[valid] / float(max(1e-3, dt_s))  # m/s
    rr = np.clip(rr, -5.0, 5.0)

    med = float(np.median(rr))
    mad = float(np.median(np.abs(rr - med)))
    bw = max(mad_floor, mad_k * mad)
    band = rr[np.abs(rr - med) <= bw]

    if band.size < min_bg_px:
        # If still small but non-zero, return estimate
        if band.size < 500:
            return None

    ego = float(np.median(band)) if band.size > 0 else med
    return ego, int(band.size), float(np.median(band) if band.size > 0 else med), mad


def mask_depth_stats_temporal(mask: np.ndarray,
                              depth_hist: DepthHistory,
                              fx: float, fy: float, cx: float, cy: float) -> Optional[Dict]:
    # Compute robust depth stats + 3D centroid using the temporal-median depth
    if not depth_hist.has_enough():
        return None

    depth_med = depth_hist.temporal_median()  # float32 (mm), shape (Hd, Wd)
    Hd, Wd = depth_med.shape[:2]
    Hm, Wm = mask.shape[:2]

    # If mask doesn't match depth size, resize with nearest
    if (Hm, Wm) != (Hd, Wd):
        mask_d = cv2.resize(mask.astype(np.uint8), (Wd, Hd), interpolation=cv2.INTER_NEAREST).astype(bool)
        # scale intrinsics to depth resolution
        sx = Wd / float(Wm)
        sy = Hd / float(Hm)
        fx_d = fx * sx
        fy_d = fy * sy
        cx_d = cx * sx
        cy_d = cy * sy
    else:
        mask_d = mask.astype(bool)
        fx_d, fy_d, cx_d, cy_d = fx, fy, cx, cy

    ys, xs = np.where(mask_d)
    if ys.size < 8:
        return None

    d_vals_mm = depth_med[ys, xs]
    # Filter invalid
    valid = np.isfinite(d_vals_mm) & (d_vals_mm > 0)
    if valid.sum() < 8:
        return None
    d_vals_mm = d_vals_mm[valid]
    ys = ys[valid]; xs = xs[valid]

    # Stats in meters
    d_vals_m = d_vals_mm * 0.001
    med = float(np.median(d_vals_m))
    p10 = float(np.percentile(d_vals_m, 10.0))

    # 2D centroid in depth pixel coordinates (mean of inliers)
    cx_pix = float(xs.mean())
    cy_pix = float(ys.mean())

    # Back-project centroid with intrinsics aligned to depth resolution
    z = med
    X = (cx_pix - cx_d) * z / fx_d
    Y = (cy_pix - cy_d) * z / fy_d

    centroid = dict(cx3=float(X), cy3=float(Y), cz3=float(z))
    return dict(centroid=centroid, median_m=med, p10_m=p10, area=int(xs.size))
