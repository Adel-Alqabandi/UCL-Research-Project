from __future__ import annotations

# Paths
DATA_DIR = "/root/data/my_run"
OUT_DIR  = "./out"              # where results will be saved
YOLO_WEIGHTS = "/root/yolo11x-seg.pt"

# Camera intrinsics
FX = 608.58
FY = 608.48
CX = 325.5
CY = 248.05

# Depth scaling
DEPTH_SCALE = 0.001  # mm to meters
DEPTH_MIN_M = 0.15
DEPTH_MAX_M = 6.0

# Processing & thresholds
FPS_TARGET = 15.0
HEADING_CONE_DEG = 28.0   # +/- degrees to consider "ahead"
AREA_MIN_RGB = 80         # minimum area of mask pixels at rgb resolution to keep

# Warning logic
D_NEAR_M_INDOOR  = 1.5
D_NEAR_M_OUTDOOR = 2.5
MIN_REL_SPEED_WARN_MPS = 0.20

# Approaching objects use a separate distance gate (per your spec)
APPROACH_WARN_DIST_M = 4.0  # meters (configurable)

# Treat tiny range-rate as stationary (meters/second)
RR_DEADBAND = 0.1  # 5 cm/s

RGB_W = 640
RGB_H = 480

# Depth-only scene classifier knobs
SCENE_SMOOTH_SEC = 2.0
SCENE_MIN_FRAMES = 5
SCENE_MIN_SWITCH_SEC = 3.0
SCENE_VALID_MIN_M = 0.15
SCENE_VALID_MAX_M = 50.0
SCENE_FAR_GATE_M = 6.0
SCENE_FAR_FRAC_THR = 0.20

MASK_ERODE_PX = 1            # erode object mask in RGB px before depth sampling

FAST_VELOCITY_THRESH = 2.0   # m/s that counts as a fast approach in risk scoring
