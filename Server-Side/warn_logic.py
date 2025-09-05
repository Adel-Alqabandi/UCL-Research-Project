import math

from config import (
    D_NEAR_M_INDOOR, D_NEAR_M_OUTDOOR,
    HEADING_CONE_DEG, FAST_VELOCITY_THRESH, RR_DEADBAND,
    APPROACH_WARN_DIST_M, MIN_REL_SPEED_WARN_MPS,
)

VEHICLE_CLASSES = {"car", "bus", "truck", "train", "motorcycle", "bicycle"}

def is_vehicle(cls: str) -> bool:
    return str(cls) in VEHICLE_CLASSES

# Risk levels mapping
LEVELS = {
    "low":      1,
    "moderate": 2,
    "high":     3,
}

def level_code(name):
    return LEVELS.get(name, 1)

def risk_score(cls, dist_m, radial_velocity, outdoor, ego_mps=None):
    # Rules:
    # All classes assigned base risk score 1
    # If vehicle is approaching +2.
    # If user moving towards stationary vehicle with ego speed <= -0.10 m/s, then +1
    # If object is approaching +1.
    # If user moving towards stationary object with ego speed <= -0.10 m/s, then +1

    score = 1.0
    mot = motion_label(radial_velocity)
    user_approaching = (ego_mps is not None) and (float(ego_mps) <= -0.10)

    # Risk scoring for vehicles
    if is_vehicle(cls):
        if mot == "approaching":
            score += 2.0
        elif mot == "stationary" and user_approaching:
            score += 1.0

    # Risk scoring for all classes
    if mot == "approaching":
        score += 1.0
    elif mot == "stationary" and user_approaching:
        score += 1.0

    return float(score)

def in_heading_cone(azimuth_deg, cone_deg=HEADING_CONE_DEG):
    return abs(float(azimuth_deg)) <= float(cone_deg) * 0.5

def classify_direction(azimuth_deg):
    az = float(azimuth_deg)
    if az < -8.0: return "left"
    if az >  8.0: return "right"
    return "center"

def motion_label(radial_velocity):
    # Motion classes for warnings with elevated thresholds:
    # Approaching if v_rel <= -max(RR_DEADBAND, MIN_REL_SPEED_WARN_MPS)
    # Receding   if v_rel >=  +max(RR_DEADBAND, MIN_REL_SPEED_WARN_MPS)
    # Otherwise stationary

    thr = max(RR_DEADBAND, MIN_REL_SPEED_WARN_MPS)
    if radial_velocity < -thr: return "approaching"
    if radial_velocity >  thr: return "receding"
    return "stationary"

# Choosing risk score based on previous rules
def choose_level(cls, dist_m, radial_velocity, outdoor, ego_mps):
    near_thresh = D_NEAR_M_OUTDOOR if outdoor else D_NEAR_M_INDOOR
    motion = motion_label(radial_velocity)
    risk = risk_score(cls, dist_m, radial_velocity, outdoor=outdoor, ego_mps=ego_mps)

    if motion == "approaching":
        if dist_m <= APPROACH_WARN_DIST_M:
            if (radial_velocity < -0.60) or (risk >= 3.0):
                return "high"
            if (radial_velocity < -0.20) or (risk >= 2.0):
                return "moderate"
            return "low"
        return "low"

    if motion == "stationary":
        # If user is moving toward the object increase level by 1
        if ego_mps is not None and float(ego_mps) <= -0.10:
            return "high" if is_vehicle(cls) and dist_m <= near_thresh else "moderate"
        # Otherwise keep as level 1
        return "low"

    # If receding keep as level 1
    return "low"

def should_warn(current_time, track, dist_m, radial_velocity, outdoor, ego_mps):
    level = choose_level(track.cls, dist_m, radial_velocity, outdoor=outdoor, ego_mps=ego_mps)
    return True, level

