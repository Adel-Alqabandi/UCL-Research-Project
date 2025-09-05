import os, csv, time, argparse, json, socket
import threading, queue
from collections import deque
import numpy as np
import cv2

from config import DATA_DIR, OUT_DIR, DEPTH_SCALE, FPS_TARGET, AREA_MIN_RGB
P10_MEDIAN_MAX_GAP_M = 0.5
from config import (FX, FY, CX, CY)
from config import (
    SCENE_SMOOTH_SEC, SCENE_MIN_FRAMES, SCENE_MIN_SWITCH_SEC,
    SCENE_VALID_MIN_M, SCENE_VALID_MAX_M, SCENE_FAR_GATE_M, SCENE_FAR_FRAC_THR
)

from detection import YOLOSegDetector
from live_iter import frame_iterator_live
from geometry import azimuth_from_centroid, project_point_rgb
from depth_utils import DepthHistory, mask_depth_stats_temporal, estimate_ego_rdot_background
from tracking import HybridTracker
from scene_mode_depth import DepthSceneDetector, DepthSceneConfig, Scene
from warn_logic import (
    in_heading_cone, classify_direction,
    should_warn, motion_label, risk_score
)

# KF1D per object for radial speed prediction
class KF1D:
    def __init__(self, r0, v0=0.0, sigma_r=0.03, sigma_v=0.30):
        self.x = np.array([[float(r0)], [float(v0)]], dtype=np.float32)
        self.P = np.diag([0.10**2, 0.8**2]).astype(np.float32)
        self.sigma_r = float(sigma_r)
        self.sigma_v = float(sigma_v)

    def predict(self, dt, u_ego):
        dt = float(max(1e-4, dt))
        F = np.array([[1.0, dt],
                      [0.0, 1.0]], dtype=np.float32)
        B = np.array([[dt],
                      [0.0]], dtype=np.float32)
        q_r = (self.sigma_r**2) * dt
        q_v = (self.sigma_v**2) * dt
        Q = np.array([[q_r, 0.0],
                      [0.0, q_v]], dtype=np.float32)

        self.x = F @ self.x + B * float(u_ego)
        self.P = F @ self.P @ F.T + Q

    def update(self, r_meas, R_meas):
        H = np.array([[1.0, 0.0]], dtype=np.float32)
        z = np.array([[float(r_meas)]], dtype=np.float32)
        S = H @ self.P @ H.T + float(R_meas)
        K = (self.P @ H.T) / S
        y = z - H @ self.x
        self.x = self.x + K @ y
        I = np.eye(2, dtype=np.float32)
        self.P = (I - K @ H) @ self.P

    @property
    def r(self):
        return float(self.x[0,0])

    @property
    def v_rel(self):
        return float(self.x[1,0])

# Pi client warn address autodiscovery
PI_ADDR_PATH = "/tmp/pi_warn_addr.json"
PI_WARN_PORT = 61000
sock_tx = None
pi_addr_v6 = None
pi_addr_mtime = 0.0

def maybe_load_pi_addr():
    global pi_addr_v6, pi_addr_mtime, sock_tx
    try:
        st = os.stat(PI_ADDR_PATH)
    except FileNotFoundError:
        return None
    if st.st_mtime <= pi_addr_mtime and pi_addr_v6 is not None:
        return pi_addr_v6
    pi_addr_mtime = st.st_mtime
    try:
        with open(PI_ADDR_PATH, "r") as f:
            j = json.load(f)
        ip = j.get("ip")
        pi_addr_v6 = (ip, PI_WARN_PORT, 0, 0) if ip else None
        if sock_tx is None:
            sock_tx = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        if ip:
            print(f"[WARN-TX] Updated Pi IPv6: {ip} (port {PI_WARN_PORT})")
        return pi_addr_v6
    except Exception:
        pi_addr_v6 = None
        return None

# Async frame deletion
class AsyncTrashDeleter:
    def __init__(self, base_dir, maxsize=8192, delete_interval=0.0):
        self.base_dir = base_dir
        self.trash_root = os.path.join(base_dir, ".trash")
        self.trash_rgb  = os.path.join(self.trash_root, "rgb")
        self.trash_dep  = os.path.join(self.trash_root, "depth")
        os.makedirs(self.trash_rgb, exist_ok=True)
        os.makedirs(self.trash_dep, exist_ok=True)
        self.q = queue.Queue(maxsize=maxsize)
        self.stop_event = threading.Event()
        self.delete_interval = delete_interval
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self):
        while not self.stop_event.is_set() or not self.q.empty():
            try:
                path = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except Exception as e:
                print(f"[DEL] could not remove {path}: {e}")
            finally:
                self.q.task_done()
                if self.delete_interval > 0:
                    time.sleep(self.delete_interval)

    def safe_rename(self, src_path, dst_dir):
        try:
            if os.path.exists(src_path):
                dst_path = os.path.join(dst_dir, os.path.basename(src_path))
                os.rename(src_path, dst_path)
                try:
                    self.q.put_nowait(dst_path)
                except queue.Full:
                    try: os.remove(dst_path)
                    except Exception: pass
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"[DEL] rename failed {src_path}: {e}")

    def submit_frame(self, data_dir, index, purge_backlog=False):
        base = f"{index:06d}"
        rgb_src   = os.path.join(data_dir, "rgb",   base + ".jpg")
        depth_src = os.path.join(data_dir, "depth", base + ".png")
        self.safe_rename(rgb_src,   self.trash_rgb)
        self.safe_rename(depth_src, self.trash_dep)

    def close(self, wait=True, timeout=2.0):
        self.stop_event.set()
        if wait:
            try: self.q.join()
            except Exception: pass
        try: self.th.join(timeout=timeout)
        except Exception: pass
        for p in (self.trash_rgb, self.trash_dep):
            try: os.rmdir(p)
            except Exception: pass
        try: os.rmdir(self.trash_root)
        except Exception: pass

def ensure_out_dirs(root):
    os.makedirs(root, exist_ok=True)
    os.makedirs(os.path.join(root, "overlays"), exist_ok=True)

def draw_overlay(bgr, dets, tracks, ego_vr_mps, scene_name):
    # Show detection distances
    for d in dets:
        x1,y1,x2,y2 = d["xyxy"]
        cv2.rectangle(bgr, (x1,y1), (x2,y2), (0,255,0), 2)
        c = d.get("centroid")
        if c:
            uv = project_point_rgb(c["cx3"], c["cy3"], c["cz3"])
            if uv is not None:
                cv2.circle(bgr, uv, 3, (0,255,255), -1)
                dm = d.get("median_m", c["cz3"])
                cv2.putText(bgr, f"{dm:.1f}m", (uv[0]+6, uv[1]-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 1, cv2.LINE_AA)

    # Tracks with ID + KF1D velocity
    for tid, tr in tracks.items():
        x1,y1,x2,y2 = tr.last_xyxy
        cv2.rectangle(bgr, (x1,y1), (x2,y2), (255,0,0), 2)
        cv2.putText(bgr, f"ID {tid}", (x1, y1+14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1, cv2.LINE_AA)

        if hasattr(tr, "kf1") and getattr(tr, "warm_ready", False):
            v = tr.kf1.v_rel
            motion = "approaching" if v < -0.1 else ("receding" if v > 0.1 else "stationary")
            glyph = {"approaching":"\u2193", "receding":"\u2191", "stationary":"\u00b7"}[motion]
            s_txt = f"{v:+.2f} m/s {glyph}"
            cv2.putText(bgr, s_txt, (x1, y1+32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50,220,255), 1, cv2.LINE_AA)
        else:
            cv2.putText(bgr, "—", (x1, y1+32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80,200,255), 1, cv2.LINE_AA)

    # Scene and ego radial speed
    hud1 = f"{scene_name}"
    (tw1, _), _ = cv2.getTextSize(hud1, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    x1 = bgr.shape[1] - tw1 - 10
    cv2.putText(bgr, hud1, (x1, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(bgr, hud1, (x1, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,0), 1, cv2.LINE_AA)

    hud2 = f"ego v_r: {ego_vr_mps:+.2f} m/s"
    cv2.putText(bgr, hud2, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(bgr, hud2, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 1, cv2.LINE_AA)

def main():
    depth_hist = DepthHistory(maxlen=6)
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--preview", action="store_true", help="Show a live window with overlays (default OFF)")
    parser.add_argument("--print-tx", action="store_true", help="Print each warning payload sent to Pi (default OFF)")
    parser.add_argument("--latency", action="store_true",
                        help="Include frame ts_us in warn payload for end-to-end latency measurement")
    args = parser.parse_args()

    deleter = AsyncTrashDeleter(DATA_DIR)
    ensure_out_dirs(OUT_DIR)

    detector = YOLOSegDetector()
    tracker = HybridTracker(use_boxmot=True)

    scene_cfg = DepthSceneConfig(
        valid_min_m=SCENE_VALID_MIN_M,
        valid_max_m=SCENE_VALID_MAX_M,
        far_gate_m=SCENE_FAR_GATE_M,
        far_frac_thr=SCENE_FAR_FRAC_THR,
        smooth_seconds=SCENE_SMOOTH_SEC,
        min_switch_seconds=SCENE_MIN_SWITCH_SEC,
        min_frames=SCENE_MIN_FRAMES,
    )

    scene_detector = DepthSceneDetector(scene_cfg)
    current_scene = Scene.UNKNOWN

    tracks_csv = open(os.path.join(OUT_DIR, "tracks.csv"), "w", newline="")
    trw = csv.writer(tracks_csv)
    trw.writerow(["frame","ts_us","track_id","class","r_meas_m","R_meas","ego_mps","v_rel_kf","warm"])

    events_csv = open(os.path.join(OUT_DIR, "events.csv"), "w", newline="")
    evw = csv.writer(events_csv)
    evw.writerow(["frame","ts_us","track_id","class","direction","dist_m","az_deg","level","motion","risk","v_rel"])

    vw = None
    win_name = 'Live Feed' if args.preview else None
    if args.preview:
        try:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        except Exception:
            print("[WARN] Preview unavailable")
            win_name = None

    iterator = frame_iterator_live(DATA_DIR)
    print(f"[LIVE] Watching {DATA_DIR}")
    maybe_load_pi_addr()

    prev_ts_us = None
    fps_ui = 0.0
    last_ui_t = time.time()

    BOOT_K = 5
    WARM_MIN_SPAN_S = 0.25
    MASK_ERODE_PX = 1
    REACQ_IOU_THR = 0.30
    WARM_MASK_IOU_THR = 0.50
    DET_CONF = 0.25  # detector confidence threshold

    ego_filt = 0.0

    def ensure_track_fields(tr):
        if not hasattr(tr, "range_hist"):
            tr.range_hist = deque(maxlen=16)  # (t,r) pairs
        if not hasattr(tr, "kf1"):
            tr.kf1 = None
        if not hasattr(tr, "warm_ready"):
            tr.warm_ready = False
        if not hasattr(tr, "first_ts"):
            tr.first_ts = None
        if not hasattr(tr, "mask_stable_cnt"):
            tr.mask_stable_cnt = 0
        if not hasattr(tr, "prev_mask_main"):
            tr.prev_mask_main = None

    def theil_sen_slope(tr_hist):
        if len(tr_hist) < 3:
            return None
        t0 = tr_hist[0][0]
        t = np.array([h[0] - t0 for h in tr_hist], dtype=float)
        r = np.array([h[1] for h in tr_hist], dtype=float)
        n = len(t)
        if n < 3:
            return None
        I, J = np.triu_indices(n, k=1)
        dtp = t[J] - t[I]
        valid = np.abs(dtp) > 1e-6
        if not np.any(valid):
            return None
        slopes = (r[J][valid] - r[I][valid]) / dtp[valid]
        med = np.median(slopes)
        mad = np.median(np.abs(slopes - med)) + 1e-9
        dev = np.abs(slopes - med)
        if slopes.size >= 5:
            worst = np.argmax(dev)
            if dev[worst] > 3.0 * mad:
                slopes = np.delete(slopes, worst)
        return float(np.median(slopes))

    for f in iterator:
        # Delta t from timestamps with clamp
        dt_fallback = 1.0 / max(1.0, FPS_TARGET)
        if prev_ts_us is None:
            dt_s = dt_fallback
        else:
            dt_s = (f.ts_us - prev_ts_us) * 1e-6
            dt_s = float(np.clip(dt_s, 1.0/90.0, 0.20))
        prev_ts_us = f.ts_us
        ts_s = f.ts_us * 1e-6

        # Update depth history
        depth_hist.push(f.depth_mm)

        # Scene classifier
        depth_m = f.depth_mm * DEPTH_SCALE
        current_scene, _ = scene_detector.update(depth_m, now=ts_s, fps_hint=FPS_TARGET)

        # Detect
        dets_raw = detector.infer(f.rgb, conf_thres=DET_CONF)

        # Build list with depth stats
        dets = []
        ksz = 2*max(1, MASK_ERODE_PX)+1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        for det in dets_raw:
            m = det.mask.astype(np.uint8)
            me = cv2.erode(m, kernel, iterations=1).astype(bool)
            use_mask = me if (me.sum() >= max(AREA_MIN_RGB, int(0.5 * m.sum()))) else det.mask
            stats = mask_depth_stats_temporal(use_mask, depth_hist, FX, FY, CX, CY)
            if stats is None:
                continue
            if (stats["median_m"] - stats["p10_m"]) > P10_MEDIAN_MAX_GAP_M:
                continue
            dets.append({
                "cls": det.cls, "conf": det.conf, "xyxy": det.xyxy, "mask": use_mask,
                "centroid": stats["centroid"], "median_m": stats["median_m"], "p10_m": stats["p10_m"],
                "area": int(use_mask.sum())
            })

        # Track
        step_out = tracker.step(f.rgb, ts_us=f.ts_us, dt_s=dt_s, dets=dets)
        matches = step_out[0]
        tid_to_det = {tid: j for (tid, j) in matches}

        # Ego radial speed from background
        masks_list = [d["mask"] for d in dets] if dets else []
        ego_est = estimate_ego_rdot_background(
            depth_hist, masks_list, f.depth_mm.shape[:2], dt_s,
            mad_k=1.5, mad_floor=0.05, min_bg_px=5000
        )
        if ego_est is not None:
            try:
                if isinstance(ego_est, dict):
                    ego_raw = float(ego_est.get("ego", ego_est.get("ego_mps", 0.0)))
                elif isinstance(ego_est, (tuple, list)):
                    ego_raw = float(ego_est[0])
                else:
                    ego_raw = float(ego_est)
            except Exception:
                ego_raw = float(ego_est)
            ego_filt = 0.25 * ego_raw + 0.75 * ego_filt

        # Per object track KF1D
        candidates = []
        for tid, tr in list(tracker.tracks.items()):
            ensure_track_fields(tr)

            # Range measurement
            if tid in tid_to_det:
                j = tid_to_det[tid]
                r_meas = float(dets[j]["median_m"])
                spread = float(max(0.0, dets[j]["median_m"] - dets[j]["p10_m"]))
                area_ok = dets[j]["area"] >= AREA_MIN_RGB

                # Mask stability using IoU
                prev_mask = getattr(tr, "prev_mask_main", None)
                cur_mask = getattr(tr, "last_mask", None)
                iou = None
                if prev_mask is not None and cur_mask is not None and prev_mask.shape == cur_mask.shape:
                    inter = np.logical_and(prev_mask, cur_mask).sum()
                    union = np.logical_or(prev_mask, cur_mask).sum()
                    if union > 0:
                        iou = float(inter) / float(union)

                if iou is not None and iou >= WARM_MASK_IOU_THR:
                    tr.mask_stable_cnt = min(getattr(tr, "mask_stable_cnt", 0) + 1, 1000)
                else:
                    tr.mask_stable_cnt = 0

                if iou is not None and iou < REACQ_IOU_THR:
                    tr.kf1 = None
                    tr.range_hist.clear()
                    tr.warm_ready = False
                    tr.first_ts = None
            else:
                r_meas = None
                spread = 0.0
                area_ok = False

            # Range history
            if r_meas is not None:
                tr.range_hist.append((ts_s, r_meas))
                if tr.first_ts is None:
                    tr.first_ts = ts_s

            if tr.kf1 is None:
                if len(tr.range_hist) >= BOOT_K and (ts_s - (tr.first_ts or ts_s)) >= WARM_MIN_SPAN_S:
                    slope = theil_sen_slope(tr.range_hist)
                    if slope is None:
                        v0 = 0.0
                    else:
                        v0 = float(slope - ego_filt)  # v_rel = r_dot - ego
                    r0 = tr.range_hist[-1][1]
                    tr.kf1 = KF1D(r0=r0, v0=v0, sigma_r=0.03, sigma_v=0.30)
                    tr.warm_ready = True

            # Predict/update KF
            if tr.kf1 is not None:
                tr.kf1.predict(dt_s, ego_filt)
                if r_meas is not None and area_ok:
                    sigma_meas = float(np.clip(1.5 * spread, 0.02, 0.50))
                    R_meas = sigma_meas**2
                    tr.kf1.update(r_meas, R_meas)

                v_rel = tr.kf1.v_rel
                r_est = tr.kf1.r

                # CSV log
                trw.writerow([f.index, f.ts_us, tr.tid, tr.cls,
                              r_meas if r_meas is not None else np.nan,
                              (sigma_meas**2 if r_meas is not None and area_ok else np.nan),
                              ego_filt, v_rel, int(tr.warm_ready)])

                # Heading & warn
                x1,y1,x2,y2 = tr.last_xyxy
                az = azimuth_from_centroid((x1+x2)/2.0, f.rgb.shape[1])

                if not in_heading_cone(az):
                    continue
                direction = classify_direction(az)

                if tid not in tid_to_det:
                    continue

                if tr.warm_ready:
                    warn, level = should_warn(ts_s, tr, r_est, v_rel, outdoor=(current_scene == Scene.OUTDOOR), ego_mps=ego_filt)
                    if warn:
                        mot = motion_label(v_rel)
                    # Only transmit as stationary when user is moving toward it fast enough
                    # Ego radial speed is negative when moving forward toward the scene
                    if mot == "stationary" and float(ego_filt) > -0.10:
                        # Skip if not moving towards stationary object
                        continue
                    else:
                        r_out   = round(risk_score(tr.cls, r_est, v_rel, outdoor=(current_scene == Scene.OUTDOOR), ego_mps=ego_filt), 2)
                        dist_out= round(r_est, 2)
                        az_out  = round(az, 2)
                        lvl_code= {"low":1,"moderate":2,"high":3}[level]

                    tr.last_warn_s = ts_s

                    # If sending stationary object warning, make it level 2
                    if mot == "stationary" and lvl_code < 2:
                        lvl_code = 2
                        level = "moderate"

                    candidates.append({
                        "frame": f.index, "ts_us": f.ts_us, "track_id": tr.tid,
                        "cls": tr.cls, "dir": direction,
                        "dist_m": dist_out, "az_deg": az_out,
                        "level": level, "level_code": lvl_code,
                        "motion": mot, "risk": r_out,
                        "v_rel": v_rel, "dist": r_est
                    })
                    evw.writerow([f.index, f.ts_us, tr.tid, tr.cls, direction, dist_out, az_out, level, mot, r_out, v_rel])

        # Send warnings
        if candidates:
            candidates.sort(key=lambda c: (c['dist'], -c['risk'], c['v_rel']))
            for ev in candidates:
                payload = {
                    "cls":    ev["cls"],
                    "dir":    ev["dir"],
                    "dist_m": float(ev["dist_m"]),
                    "az_deg": float(ev["az_deg"]),
                    "level":  int(ev["level_code"]),
                    "motion": str(ev["motion"])
                }

                # Include the originating frame's ts_us when --latency is on
                if args.latency:
                    payload["ts_us"] = int(ev["ts_us"])

                try:
                    wire = json.dumps(payload, separators=(',',':')).encode('utf-8')
                    dst = maybe_load_pi_addr()
                    if dst is not None and sock_tx is not None:
                        sock_tx.sendto(wire, dst)
                        if args.print_tx:
                            ip, port = dst[0], dst[1]
                            print(f"[WARN-TX] -> [{ip}]:{port} {wire.decode('utf-8')}")
                except Exception as e:
                    if args.print_tx:
                        print(f"[WARN-TX][ERROR] {e}")

        # For preview
        vis = f.rgb.copy()
        draw_overlay(vis, dets, tracker.tracks, ego_filt, current_scene.name)

        # fps overlay
        now_ui = time.time()
        inst_fps = 1.0 / max(1e-6, now_ui - last_ui_t)
        last_ui_t = now_ui
        fps_ui = 0.9*fps_ui + 0.1*inst_fps if fps_ui > 0 else inst_fps
        cv2.putText(vis, f"FPS: {fps_ui:.1f}", (10, vis.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2, cv2.LINE_AA)

        cv2.imwrite(os.path.join(OUT_DIR, "overlays", f"{f.index:06d}.jpg"), vis)

        if win_name is not None:
            try:
                cv2.imshow(win_name, vis)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break
            except Exception:
                pass

        if args.save_video:
            if 'vw' not in locals() or vw is None:
                h,w = vis.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                vw = cv2.VideoWriter(os.path.join(OUT_DIR, "video.mp4"), fourcc, 15.0, (w,h))
            vw.write(vis)

        # Delete processed files
        deleter.submit_frame(DATA_DIR, f.index, purge_backlog=False)

        # Persist current masks for next-frame IoU
        for tid, tr in list(tracker.tracks.items()):
            try:
                tr.prev_mask_main = tr.last_mask.copy()
            except Exception:
                tr.prev_mask_main = tr.last_mask

    if 'vw' in locals() and vw is not None:
        vw.release()
    if win_name is not None:
        try: cv2.destroyWindow(win_name)
        except Exception: pass
    if deleter is not None:
        deleter.close(wait=True, timeout=2.0)
    tracks_csv.close()
    events_csv.close()
    print("[DONE] Results saved to", OUT_DIR)

if __name__ == "__main__":
    main()
