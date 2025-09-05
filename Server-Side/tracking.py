import numpy as np
import cv2
from pathlib import Path
from scipy.optimize import linear_sum_assignment

def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = max(1.0, float(a_area + b_area - inter))
    return float(inter) / union

def to_xyxy(xyxy):
    x1, y1, x2, y2 = xyxy
    return int(x1), int(y1), int(x2), int(y2)

class Track:
    def __init__(self, tid, cls, xyxy, mask, t_last_us):
        self.tid = int(tid)
        self.cls = str(cls) if cls is not None else "object"
        self.last_xyxy = to_xyxy(xyxy)
        self.last_mask = mask.copy() if mask is not None else None
        self.t_last_us = int(t_last_us)
        self.app = None
        self.lost = 0
        self.last_warn_s = -1e9

class HybridTracker:
    # Uses StrongSort to track objects and assign IDs
    def __init__(self, use_boxmot=True, device=0, half=False, ecc=False, max_unmatched_preds=None):
        try:
            from boxmot import StrongSort
        except Exception as e:
            raise RuntimeError(
                "BoxMOT not available"
            ) from e

        weights = Path("weights/osnet_x1_0_msmt17_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip.pt")

        ss = None
        if max_unmatched_preds is not None:
            try:
                ss = StrongSort(reid_weights=weights, device=device, half=half,
                                max_unmatched_preds=int(max_unmatched_preds))
            except TypeError:
                # Fallback
                ss = StrongSort(reid_weights=weights, device=device, half=half)
                try:
                    if hasattr(ss, "tracker"):
                        ss.tracker.max_unmatched_preds = int(max_unmatched_preds)
                except Exception:
                    pass
        else:
            ss = StrongSort(reid_weights=weights, device=device, half=half)

        self.ss = ss
        self.tracks = {}
        self.max_lost = 30
        self.ss.tracker.max_iou_distance = 0.85   # IoU larger than or equal to 0.15

        # ecc flag and previous frame buffer for camera motion compensation
        self.use_ecc = bool(ecc)
        self.prev_bgr = None

    def step(self, bgr, ts_us, dt_s, dets):
        # Camera motion compensation update
        if self.use_ecc and self.prev_bgr is not None:
            try:
                if hasattr(self.ss, "tracker") and hasattr(self.ss.tracker, "camera_update"):
                    self.ss.tracker.camera_update(self.prev_bgr, bgr)
            except Exception:
                pass
        self.prev_bgr = bgr.copy()

        # Age all known tracks
        for tr in self.tracks.values():
            tr.lost += 1

        # Prepare detections for StrongSORT: [x1,y1,x2,y2,conf,cls_id]
        if dets:
            arr = np.zeros((len(dets), 6), dtype=np.float32)
            for i, d in enumerate(dets):
                x1, y1, x2, y2 = d["xyxy"]
                conf = float(d.get("conf", 1.0))
                cls_id = 0.0
                arr[i] = [x1, y1, x2, y2, conf, cls_id]
        else:
            arr = np.zeros((0, 6), dtype=np.float32)

        # Run StrongSORT
        out = self.ss.update(arr, bgr)

        active_ids = []
        track_boxes = []
        if out is not None and len(out):
            out = np.asarray(out)
            for row in out:
                x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                tid = int(row[4])
                active_ids.append(tid)
                track_boxes.append((x1, y1, x2, y2))

        # Pair frames with StrongSORT boxes detections to recover mask & class
        matches = []
        u_dets = list(range(len(dets)))
        u_trks = []

        if track_boxes and dets:
            M = len(track_boxes)
            N = len(dets)
            C = np.zeros((M, N), dtype=np.float32)
            for i in range(M):
                tb = track_boxes[i]
                for j in range(N):
                    C[i, j] = 1.0 - bbox_iou(tb, dets[j]["xyxy"])
            row, col = linear_sum_assignment(C)
            used_det = set()
            used_row = set()
            for r, c in zip(row, col):
                if 1.0 - C[r, c] >= 0.01:
                    tid = active_ids[r]
                    matches.append((tid, c))
                    used_row.add(r)
                    used_det.add(c)
            u_dets = [j for j in range(N) if j not in used_det]
            u_trks = [active_ids[r] for r in range(M) if r not in used_row]
        else:
            u_trks = active_ids[:]

        # Update/create track objects for active IDs
        tid_to_row = {tid: i for i, tid in enumerate(active_ids)}
        for tid in active_ids:
            box = track_boxes[tid_to_row[tid]]
            if tid not in self.tracks:
                self.tracks[tid] = Track(tid=tid, cls="object", xyxy=box, mask=None, t_last_us=ts_us)
            tr = self.tracks[tid]
            tr.lost = 0
            tr.last_xyxy = to_xyxy(box)
            tr.t_last_us = ts_us

        # Apply detection fields to matched tracks
        for tid, j in matches:
            d = dets[j]
            tr = self.tracks[tid]
            tr.last_xyxy = to_xyxy(d["xyxy"])
            try:
                tr.last_mask = d["mask"].copy()
            except Exception:
                tr.last_mask = d["mask"]
            tr.cls = d.get("cls", tr.cls)

        # Drop stale tracks
        to_drop = [tid for tid, tr in self.tracks.items() if tr.lost > self.max_lost]
        for tid in to_drop:
            del self.tracks[tid]

        return matches, u_dets, u_trks
