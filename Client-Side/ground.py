import math
import numpy as np
import cv2
import open3d as o3d

# Configuration
VOXEL_SIZE = 0.02
RANSAC_DIST_TH = 0.08
RANSAC_N = 3
RANSAC_ITERS = 1000
ORI_ANGLE_THRESH = 15.0  # Degree difference between gravity and plane normal plane
DOWNSAMPLE_SCALE = 0.5   # Internal downscale for plane fitting

def unit(v, eps=1e-9):
    n = np.linalg.norm(v)
    return v / (n + eps)

def angle_deg_between(u, v):
    u = unit(u); v = unit(v)
    dot = np.clip(np.dot(u, v), -1.0, 1.0)
    return math.degrees(math.acos(dot))

def intrinsics_to_tuple(intr):
    return float(intr.fx), float(intr.fy), float(intr.ppx), float(intr.ppy)

# Choose how much of the frame to run RANSAC on
def region_start_row(h, mode:str):
    m = mode.lower()
    if m == "full": return 0
    if m == "bottom_half": return h // 2
    if m in ("bottom_three_quarters","bottom_3_4","bottom-3/4"): return h // 4
    return 0

def fit_ground_plane(depth_u16, intr, depth_scale, gravity_cam, region_mode="full"):
    assert depth_u16.ndim == 2
    fx, fy, cx, cy = intrinsics_to_tuple(intr)

    small = cv2.resize(depth_u16, None, fx=DOWNSAMPLE_SCALE, fy=DOWNSAMPLE_SCALE,
                       interpolation=cv2.INTER_NEAREST)
    Hs, Ws = small.shape
    start = region_start_row(Hs, region_mode)
    sub = small[start:, :]

    ys, xs = np.where(sub > 0)
    if len(xs) < 50:
        return np.zeros_like(depth_u16, bool), None, None

    ys += start
    z = sub[ys - start, xs].astype(np.float32) * depth_scale
    x = (xs - cx * DOWNSAMPLE_SCALE) * z / (fx * DOWNSAMPLE_SCALE)
    y = (ys - cy * DOWNSAMPLE_SCALE) * z / (fy * DOWNSAMPLE_SCALE)
    pts = np.stack((x, y, z), axis=1)

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    if VOXEL_SIZE > 0:
        pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE)

    up_dir = -unit(gravity_cam) if gravity_cam is not None else None

    selected = None
    remaining = pcd
    tries = 0
    while tries < 3 and len(remaining.points) >= 30:
        plane_model, inliers_idx = remaining.segment_plane(
            distance_threshold=RANSAC_DIST_TH, ransac_n=RANSAC_N, num_iterations=RANSAC_ITERS
        )
        a,b,c,d = plane_model
        n = np.array([a,b,c], dtype=np.float32)
        ok = True
        if up_dir is not None:
            ang = angle_deg_between(n, up_dir)
            ok = ang <= ORI_ANGLE_THRESH
        if ok:
            selected = plane_model
            break
        remaining = remaining.select_by_index(inliers_idx, invert=True)
        tries += 1

    if selected is None:
        return np.zeros_like(depth_u16, bool), None, up_dir

    # Build inlier mask
    a,b,c,d = selected
    denom = np.linalg.norm([a,b,c]) + 1e-9
    dist_vals = np.abs((pts @ np.array([a,b,c])) + d) / denom
    inliers = dist_vals < RANSAC_DIST_TH
    mask_small = np.zeros_like(small, bool)
    mask_small[ys[inliers], xs[inliers]] = True

    mask_full = cv2.resize(mask_small.astype(np.uint8), depth_u16.shape[::-1],
                           interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask_full, selected, up_dir

def height_map_from_plane(depth_u16, intr, depth_scale, plane):
    # Signed height from plane at each pixel
    # If positive then above floor, if negative then below
    fx, fy, cx, cy = intrinsics_to_tuple(intr)
    H, W = depth_u16.shape
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    z = depth_u16.astype(np.float32) * depth_scale
    valid = z > 0
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    p = np.stack((x, y, z), axis=-1)
    a,b,c,d = plane
    n = np.array([a,b,c], dtype=np.float32)
    nn = np.linalg.norm(n) + 1e-9
    h = (p @ n + d) / nn
    h[~valid] = np.nan
    return h

def plane_depth_map(intr, plane, shape):
    fx, fy, cx, cy = intrinsics_to_tuple(intr)
    H, W = shape
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    rx = (us - cx) / fx
    ry = (vs - cy) / fy
    rz = np.ones_like(rx)
    a,b,c,d = plane
    num = -d
    den = a*rx + b*ry + c*rz
    with np.errstate(divide='ignore', invalid='ignore'):
        t = num / den
    t[(den == 0) | (t <= 0)] = np.nan
    return t
