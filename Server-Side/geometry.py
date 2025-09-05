from __future__ import annotations
import numpy as np
import cv2
import math
from typing import Dict, Tuple, Optional

from config import FX, FY, CX, CY, DEPTH_SCALE, DEPTH_MIN_M, DEPTH_MAX_M

def project_point_rgb(x_m: float, y_m: float, z_m: float):
    # Project a 3D camera-frame point on rgb image using camera intrinsics
    # Returns (u,v) pixels or None if invalid.

    if z_m is None or z_m <= 1e-6 or not np.isfinite(z_m):
        return None
    u = (x_m * FX) / z_m + CX
    v = (y_m * FY) / z_m + CY
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return int(round(u)), int(round(v))

def resize_mask_to_depth(mask_rgb: np.ndarray, depth_shape: Tuple[int,int]) -> np.ndarray:
    H_rgb, W_rgb = mask_rgb.shape[:2]
    H_d, W_d = depth_shape
    if (H_rgb, W_rgb) == (H_d, W_d):
        return mask_rgb.astype(bool)
    return cv2.resize(mask_rgb.astype(np.uint8), (W_d, H_d), interpolation=cv2.INTER_NEAREST).astype(bool)

def azimuth_from_centroid(cx_px: float, img_w: int) -> float:
    return float(math.degrees(math.atan2(cx_px - CX, FX)))
