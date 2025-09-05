import os, time, socket, struct, random, threading, argparse, json, errno
from typing import Optional
import cv2, numpy as np, pyrealsense2 as rs
import subprocess, shutil

import client_config as C

from ground import fit_ground_plane, height_map_from_plane, plane_depth_map, intrinsics_to_tuple
from hazards import build_walk_roi, detect_dropoffs, depth_edge_mask, Hazard, HAZARD_MAX_DIST_M
from warn_rx import WarnHandler, _phrase_for

# Network constants
DEST = ('rtp.adelcloud.co.uk', 60000, 0, 0)
MTU = 1200
IPV6_HDR, UDP_HDR, RTP_HDR = 40, 8, 12
PAY_MAX = MTU - (IPV6_HDR + UDP_HDR + RTP_HDR)  # 1200 - 60 = 1140 bytes per RTP fragment
PT_RGB, PT_DEPTH = 96, 97
SSRC_RGB, SSRC_DEPTH = [random.randint(0, 0xFFFFFFFF) for _ in range(2)]
CLOCK = 90000
TX_FPS_MAX = 15
TS_STEP = CLOCK // TX_FPS_MAX
IPV6_TCLASS_EF = 46 << 2

# Get IP address based on hostname
DEFAULT_DEST_HOST = os.environ.get("DEST_HOST", DEST[0] if isinstance(DEST[0], str) else "rtp.adelcloud.co.uk")
DEFAULT_DEST_PORT = int(os.environ.get("DEST_PORT", DEST[1] if isinstance(DEST[1], int) else 60000))

TX_DEST6 = {"addr": None}         # will hold resolved (addr, port, flowinfo, scopeid)
TX_DEST_LOCK = threading.Lock()

# Processing parameters
TH2 = 15
RGB_Q = 15
DEPTH_SIZE_STAGE1 = (320, 240)
DEPTH_SIZE_FINAL  = (160, 120)
TX_FPS_DEPTH = TX_FPS_MAX  # send depth every frame by default

os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')

# JPEG (TurboJPEG if available)
try:
    from turbojpeg import TurboJPEG, TJPF_BGR
    _jpeg = TurboJPEG()
    def encode_jpeg(img, quality): return _jpeg.encode(img, quality=quality, pixel_format=TJPF_BGR)
    USING_TURBOJPEG = True
except Exception:
    def encode_jpeg(img, quality):
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return jpg.tobytes() if ok else None
    USING_TURBOJPEG = False

def _resolve_ipv6(host: str, port: int):
    # Return IPv6 sockaddr tuple
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET6, socket.SOCK_DGRAM)
        return infos[0][4] if infos else None
    except Exception:
        return None

def _dns_watch(host: str, port: int, interval_s: float, stop_event: threading.Event):
    # Refresh IP address from hostname every interval
    while not stop_event.is_set():
        addr = _resolve_ipv6(host, port)
        with TX_DEST_LOCK:
            if addr is not None and addr != TX_DEST6["addr"]:
                TX_DEST6["addr"] = addr
                print(f"[DNS] {host} → [{addr[0]}]:{addr[1]}")
        time.sleep(interval_s if TX_DEST6["addr"] is not None else 3.0)

def _speak(text: str):
    # Speak text using espeak-ng if available, otherwise no-op
    try:
        if shutil.which("espeak-ng"):
            subprocess.run(["espeak-ng", "-s", "175", "-v", "en", text], check=False)
    except Exception:
        pass

def _wifi_status(interface: str = "wlan0"):
    # Check if wifi connected
    try:
        if shutil.which("iwgetid"):
            ssid = subprocess.check_output(
                ["iwgetid", "-r"], stderr=subprocess.DEVNULL, text=True, timeout=1.5
            ).strip()
            if ssid:
                return True, ssid
    except Exception:
        pass

    try:
        if shutil.which("iw"):
            out = subprocess.check_output(
                ["iw", "dev", interface, "link"],
                stderr=subprocess.DEVNULL, text=True, timeout=1.5
            )
            if "Connected to" in out:
                ssid = None
                for ln in out.splitlines():
                    ln = ln.strip()
                    if ln.startswith("SSID:"):
                        ssid = ln.split(":", 1)[1].strip()
                        break
                return True, ssid or ""
    except Exception:
        pass

    try:
        if shutil.which("ip"):
            out = subprocess.check_output(
                ["ip", "-br", "addr", "show", "dev", interface],
                stderr=subprocess.DEVNULL, text=True, timeout=1.5
            )
            if "UP" in out and ("inet " in out or "inet6 " in out):
                return True, ""  # connected but SSID unknown
    except Exception:
        pass

    return False, None

def _wait_for_wifi_and_announce(interface: str = "wlan0", interval_s: float = 10.0):
    # Block until wifi is connected. Speak every 10s while not connected
    ok, ssid = _wifi_status(interface)
    if ok:
        name = ssid if (ssid and ssid.strip()) else "Wi-Fi"
        _speak(f"Wi-Fi connected to {name}.")
        return ssid or ""

    _speak("Wi-Fi not connected. Please connect to a network.")
    while True:
        time.sleep(max(1.0, float(interval_s)))
        ok, ssid = _wifi_status(interface)
        if ok:
            name = ssid if (ssid and ssid.strip()) else "Wi-Fi"
            _speak(f"Wi-Fi connected to {name}.")
            return ssid or ""
        else:
            _speak("Wi-Fi not connected.")

def denoise_depth(depth, k=(5,5)):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, k)
    return cv2.morphologyEx(depth, cv2.MORPH_CLOSE, kernel)

def filter_depth_edges(depth, th2=TH2):
    img8 = cv2.convertScaleAbs(depth, alpha=0.03)
    gx = cv2.Sobel(img8, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(img8, cv2.CV_16S, 0, 1, ksize=3)
    g8 = cv2.convertScaleAbs(gx) + cv2.convertScaleAbs(gy)
    out = depth.copy()
    out[g8 >= th2] = 0
    return out

def init_realsense():
    pipe = rs.pipeline(); cfg  = rs.config()
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    try: cfg.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 200)
    except Exception: cfg.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 250)
    cfg.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, 200)
    prof  = pipe.start(cfg)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    intr  = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    align = rs.align(rs.stream.color)
    return pipe, cfg, intr, scale, align

def send_rtp(sock, payload, pt, ssrc, seq, ts):
    off = 0
    bytes_sent = 0
    plen = len(payload)

    while off < plen:
        end = min(off + PAY_MAX, plen)
        marker = 1 if end == plen else 0
        b0 = 0x80
        b1 = (marker << 7) | (pt & 0x7F)
        hdr = struct.pack('!BBHII', b0, b1, seq, ts, ssrc)

        with TX_DEST_LOCK:
            dest = TX_DEST6["addr"]
        if dest is None:
            return seq, bytes_sent

        try:
            sock.sendto(hdr + payload[off:end], dest)
        except (BlockingIOError, OSError) as e:
            if isinstance(e, BlockingIOError) or getattr(e, "errno", None) in (errno.EWOULDBLOCK, errno.EAGAIN, 11):
                return seq, bytes_sent
            raise

        bytes_sent += (end - off)
        seq = (seq + 1) & 0xFFFF
        off = end

    return seq, bytes_sent

class _OverlayTap:
    # Record recent warnings and most recent speech phrase for saved video overlays
    def __init__(self):
        import threading, time
        self._lock = threading.Lock()
        self._last_dir_ts = {"left": 0.0, "center": 0.0, "right": 0.0}
        self._last_phrase = ("", 0.0)

    def record(self, payload: dict):
        import time
        now = time.monotonic()
        try:
            d = str(payload.get("dir", "center")).lower()
            if d in self._last_dir_ts:
                with self._lock:
                    self._last_dir_ts[d] = now
            phrase = _phrase_for(payload)
            if phrase:
                with self._lock:
                    self._last_phrase = (phrase, now)
        except Exception:
            pass

    def active_dirs(self, ttl_s: float = 0.75):
        import time
        now = time.monotonic()
        with self._lock:
            return {d for d, t in self._last_dir_ts.items() if now - t <= float(ttl_s)}

    def last_phrase_text(self, ttl_s: float = 1.5):
        import time
        now = time.monotonic()
        with self._lock:
            text, t = self._last_phrase
            return text if (text and (now - t <= float(ttl_s))) else None

class _CompositeHandler:
     # Wraps a real WarnHandler and mirrors events into _OverlayTap to draw
     # the same information in the saved video

    def __init__(self, real_handler: WarnHandler, overlay: _OverlayTap):
        self._real = real_handler
        self._overlay = overlay

    def handle_event(self, payload: dict):
        try:
            self._overlay.record(payload)
        except Exception:
            pass
        try:
            self._real.handle_event(payload)
        except Exception:
            pass

class _WarnBackend:
    def __init__(self, mode: str, addr: str, port: int):
        self.mode = mode
        self.addr = addr
        self.port = port
        self.sock = None
        self.overlay = _OverlayTap()

        self.local_handler = None
        if mode == "udp":
            self.sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        elif mode == "local":
            self.local_handler = WarnHandler()

    def send(self, payload: dict):
        try:
            self.overlay.record(payload)
        except Exception:
            pass

        if self.mode == "off":
            return
        if self.mode == "udp":
            try:
                data = json.dumps(payload).encode('utf-8')
                self.sock.sendto(data, (self.addr, self.port))
            except Exception:
                pass
        elif self.mode == "local":
            try:
                self.local_handler.handle_event(payload)
            except Exception:
                pass

class WarnReceiver:
    def __init__(self, addr: str, port: int, handler: WarnHandler, enable_latency: bool = False,
                 latency_map: Optional[dict] = None,
                 latency_lock: Optional[threading.Lock] = None):
        self.addr = addr
        self.port = port
        self.handler = handler
        self.enable_latency = bool(enable_latency)
        self.latency_map = latency_map
        self.latency_lock = latency_lock

        self._sock = None
        self._stop = False
        self._thread = None

    def start(self):
        self._sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.addr, self.port))
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[WARN-RX] Listening on [{self.addr}]:{self.port} (IPv6 UDP)")

    def stop(self):
        self._stop = True
        try:
            self._sock.close()
        except Exception:
            pass
        print("[WARN-RX] Stopped")

    def _loop(self):
        while not self._stop:
            try:
                data, _ = self._sock.recvfrom(4096)
            except OSError:
                break
            try:
                if data.startswith(b"[TX] "):
                    data = data[5:]
                payload = json.loads(data.decode('utf-8', errors='ignore'))
            except Exception:
                continue

            if self.enable_latency and isinstance(payload, dict) and ("ts_us" in payload):
                try:
                    ts_us = int(payload.get("ts_us"))
                    t0_ns = None
                    if self.latency_map is not None and self.latency_lock is not None:
                        with self.latency_lock:
                            t0_ns = self.latency_map.pop(ts_us, None)
                    if t0_ns is not None:
                        dt_ms = (time.perf_counter_ns() - t0_ns) / 1e6
                        payload["latency_ms"] = float(round(dt_ms, 1))
                        print(f"[LAT] ts_us={ts_us}  latency={payload['latency_ms']:.1f} ms")
                except Exception:
                    pass

            try:
                self.handler.handle_event(payload)
            except Exception:
                pass

def _hazard_to_event(hz: Hazard):
    cls = "dropoff" if hz.kind == "dropoff" else "stepup"
    direction = "center"
    dist = float(max(0.0, hz.dist_m))
    az = 0.0
    motion = "stationary"
    risk = 0.0
    if hz.kind == "dropoff":
        level = 3 if dist < 0.8 else (2 if dist < 1.5 else 1)
    else:
        level = 2 if (hz.height_m >= 0.12 or dist < 1.0) else 1
    return {"cls": cls, "dir": direction, "dist_m": dist, "az_deg": az,
            "level": level, "motion": motion, "risk": risk}

# Sector occupancy proximity object detector
def _sector_occupancy(depth_small_u16: np.ndarray, depth_scale: float):
    """
    Returns: (counts[3], min_dists[3], active[3], mask_bool)
    """
    depth_u16 = depth_small_u16
    depth_m = depth_u16.astype(np.float32) * float(depth_scale)

    thr_min = float(getattr(C, "HAZARD_MIN_DIST_M", 0.30))
    thr_max = float(getattr(C, "HAZARD_THRESH_DIST_M",
                            getattr(C, "HAZARD_OBS_DIST_M", 1.50)))

    valid = (depth_u16 > 0) & np.isfinite(depth_m)
    within = valid & (depth_m >= thr_min) & (depth_m <= thr_max)

    mask = within.copy()
    open_sz  = int(getattr(C, "MORPH_OPEN", 0) or 0)
    close_sz = int(getattr(C, "MORPH_CLOSE", 0) or 0)
    if open_sz > 0:
        k = np.ones((open_sz, open_sz), np.uint8)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k, 1).astype(bool)
    if close_sz > 0:
        k = np.ones((close_sz, close_sz), np.uint8)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k, 1).astype(bool)

    mask &= within

    H, W = mask.shape
    third = W // 3
    slices = [(0, third), (third, 2 * third), (2 * third, W)]

    min_px = int(getattr(C, "HAZARD_MIN_PX", 220))
    counts, min_d, active = [], [], []
    for x0, x1 in slices:
        m = mask[:, x0:x1]
        counts.append(int(m.sum()))
        if counts[-1] > 0:
            v = depth_m[:, x0:x1][m]
            md = float(np.min(v)) if v.size > 0 else float('inf')
        else:
            md = float('inf')
        min_d.append(md)
        active.append(counts[-1] >= min_px)

    return counts, min_d, active, mask

def _sector_to_dir(idx: int) -> str:
    if C.CAMERA_UPSIDE_DOWN:
        return ("left", "center", "right")[idx]
    else:
        return ("right", "center", "left")[idx]

def _sector_az(idx: int) -> float:
    return (-15.0, 0.0, 15.0)[idx]

def _draw_sector_overlay(overlay_bgr: np.ndarray, counts, min_dists, active):
    if not C.DRAW_SECTORS:
        return
    H, W = overlay_bgr.shape[:2]
    third = W // 3

    def blend_rect(img, x0, y0, x1, y1, color_bgr, alpha):
        roi = img[y0:y1, x0:x1]
        if roi.size == 0: return
        col = np.full_like(roi, color_bgr, dtype=np.uint8)
        cv2.addWeighted(col, float(alpha), roi, 1.0 - float(alpha), 0, dst=roi)

    for i in range(3):
        x0 = i * third
        x1 = (i + 1) * third if i < 2 else W
        col = (100, 100, 100) if not active[i] else (0, 0, 230)
        blend_rect(overlay_bgr, x0, 0, x1, H, col, C.SECTOR_ALPHA)

        md = min_dists[i]
        txt = "—" if not np.isfinite(md) else f"{md:.2f}m"
        cv2.putText(
            overlay_bgr, txt, (x0 + 6, 22),
            cv2.FONT_HERSHEY_SIMPLEX, C.SECTOR_TEXT_SCALE,
            (255, 255, 255), C.SECTOR_TEXT_THICKNESS, cv2.LINE_AA
        )
        cv2.putText(
            overlay_bgr, str(counts[i]), (x0 + 6, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA
        )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ransac-region", choices=["full","bottom_half","bottom_three_quarters"],
                    default="bottom_half")
    ap.add_argument("--hazard-max-dist", type=float, default=HAZARD_MAX_DIST_M)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--preview-rate", type=float, default=4.0)
    ap.add_argument("--net-stats", action="store_true")

    # Warning controls
    ap.add_argument("--warn", choices=["local","udp","off"], default="local",
                    help="Where to emit hazard warnings: local handler, UDP, or off.")
    ap.add_argument("--no-local-warn", action="store_true",
                    help="Force local warnings off")
    ap.add_argument("--no-warn-prints", action="store_true",
                    help="Suppress console prints for hazards.")
    ap.add_argument("--warn-addr", type=str, default="::1")
    ap.add_argument("--warn-port", type=int, default=61000)
    ap.add_argument("--warn-self-test", action="store_true")

    # Local warning listener (for server-sent warnings)
    ap.add_argument("--listen-warn", action="store_true")
    ap.add_argument("--listen-addr", type=str, default="::")
    ap.add_argument("--listen-port", type=int, default=61000)

    # Video saving
    ap.add_argument("--save-video", nargs="?", const="capture.avi", default=None,
                    help="Save side by side rgb and depth. Default path 'capture.avi'.")
    ap.add_argument("--save-rx", action="store_true",
                    help="Include TTS phrases at bottom-centre of RGB in the saved video.")
    ap.add_argument("--save-fps", type=float, default=15.0, help="Output MJPG FPS (default 15).")
    ap.add_argument("--save-size", type=str, default="")

    # Latency measurement
    ap.add_argument("--latency", action="store_true",
                    help="Compute warn latency when server includes ts_us")
    args = ap.parse_args()

    # Shared latest frames + stop event for threads
    latest = {'depth': None, 'rgb': None, 'ts_us': None}
    lock = threading.Lock()
    stop_event = threading.Event()

    # For latency calculation. Map device ts_us to local capture perf_counter_ns
    latency_map = {}
    latency_lock = threading.Lock()

    # Initial DNS resolve + start refresher
    dest_host = DEFAULT_DEST_HOST
    dest_port = DEFAULT_DEST_PORT
    addr0 = _resolve_ipv6(dest_host, dest_port)
    with TX_DEST_LOCK:
        TX_DEST6["addr"] = addr0
    print(f"[DNS] waiting for address of {dest_host}…" if addr0 is None else
          f"[DNS] {dest_host}: [{addr0[0]}]:{addr0[1]}")

    threading.Thread(target=_dns_watch, args=(dest_host, dest_port, 30.0, stop_event),
                     daemon=True).start()

    import hazards as _hz
    _hz.HAZARD_MAX_DIST_M = float(args.hazard_max_dist)

    # Listen for server warnings if config says so
    if C.LISTEN_WARN_DEFAULT and not getattr(args, "listen_warn", False):
        args.listen_warn = True

    # Resolve final warning mode
    warn_mode = "off" if args.no_local_warn else args.warn
    warn = _WarnBackend(warn_mode, args.warn_addr, args.warn_port)
    print(f"[WARN] backend mode = {warn_mode} -> {args.warn_addr}:{args.warn_port}")

    # Local receiver for server-sent warnings
    rx = None
    if args.listen_warn and warn_mode != "off":
        handler_base = warn.local_handler if warn.local_handler is not None else WarnHandler()
        rx_handler = _CompositeHandler(handler_base, warn.overlay)
        rx = WarnReceiver(addr=args.listen_addr,
                          port=args.listen_port,
                          handler=rx_handler,
                          enable_latency=args.latency,
                          latency_map=latency_map,
                          latency_lock=latency_lock)
        rx.start()

    if args.warn_self_test and warn_mode != "off":
        warn.send({"cls":"dropoff","dir":"center","dist_m":0.9,"az_deg":0.0,"level":3,"motion":"stationary","risk":0.0})

    # Check wifi
    try:
        _wait_for_wifi_and_announce(interface="wlan0", interval_s=10.0)
    except KeyboardInterrupt:
        print("\nStopped before Wi-Fi connection.")
        return

    pipe, cfg, intr, scale, align = init_realsense()
    fx, fy, cx, cy = intrinsics_to_tuple(intr)

    sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)

    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024 * 1024)
    except OSError:
        pass
    sock.setblocking(False)
    try:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_TCLASS, IPV6_TCLASS_EF)
    except (AttributeError, OSError):
        pass

    # Shared latest frames + stop event for threads
    latest = {'depth': None, 'rgb': None, 'ts_us': None}
    lock = threading.Lock()
    stop_event = threading.Event()

    # RTP timestamps
    rtp_ts = random.getrandbits(32)

    last_accel = (0.0, 0.0, 0.0)
    gravity_cam = None

    def imu_lowpass(prev, new, alpha=0.1):
        if prev is None: return np.array(new, dtype=np.float32)
        return (1 - alpha) * prev + alpha * np.array(new, dtype=np.float32)

    def demux_loop():
        nonlocal last_accel, gravity_cam
        while not stop_event.is_set():
            # Poll RealSense frames (motion + video)
            try:
                fs = pipe.poll_for_frames()
            except Exception:
                time.sleep(0.005)
                continue

            if not fs:
                time.sleep(0.001); continue

            # IMU
            try:
                for f in fs:
                    if not f or not f.is_motion_frame(): continue
                    st = f.get_profile().stream_type()
                    md = f.as_motion_frame().get_motion_data()
                    if st == rs.stream.accel:
                        last_accel = (md.x, md.y, md.z)
                        gravity_cam = imu_lowpass(gravity_cam, last_accel, alpha=0.1)
                    elif st == rs.stream.gyro:
                        # Gyro sampled but unused for now
                        _ = (md.x, md.y, md.z)
            except Exception:
                pass

            # Get video frames and align
            try:
                d = fs.get_depth_frame(); c = fs.get_color_frame()
                if d and c:
                    fs_al = align.process(fs)
                    d_al = fs_al.get_depth_frame(); c_al = fs_al.get_color_frame()
                    if d_al and c_al:
                        ts_us = int(c_al.get_timestamp() * 1000.0)
                        now_ns_local = time.perf_counter_ns()
                        with lock:
                            # flip vertically because camera mounted upside down
                            depth_arr = cv2.flip(np.asanyarray(d_al.get_data()), -1)
                            rgb_arr   = cv2.flip(np.asanyarray(c_al.get_data()), -1)
                            latest['depth'] = depth_arr
                            latest['rgb']   = rgb_arr
                            latest['ts_us'] = ts_us
                        # for latency calculation (server will echo ts_us)
                        with latency_lock:
                            latency_map[ts_us] = now_ns_local
                            cutoff = now_ns_local - int(10e9)
                            old_keys = [k for k, t0 in latency_map.items() if t0 < cutoff]
                            for k in old_keys:
                                latency_map.pop(k, None)
            except Exception:
                pass

    thr_demux = threading.Thread(target=demux_loop, daemon=True)
    thr_demux.start()

    # Video/depth RTP
    seq_r = random.randint(0, 0xFFFF); seq_d = random.randint(0, 0xFFFF)
    frame_interval_ns = int(1e9 / TX_FPS_MAX)
    next_send_ns = time.perf_counter_ns()

    frames = 0
    bytes_r = 0
    bytes_d = 0
    last_log_ns = next_send_ns

    if args.preview:
        try: cv2.namedWindow("preview", cv2.WINDOW_AUTOSIZE)
        except Exception:
            print("[preview] No display")
            args.preview = False
    next_preview_ns = 0

    send_depth_every = max(1, TX_FPS_MAX // TX_FPS_DEPTH)
    depth_frame_counter = 0

    print(f"[TX] <={TX_FPS_MAX} fps | {'TurboJPEG' if USING_TURBOJPEG else 'OpenCV JPEG'} | "
          f"PAY_MAX={PAY_MAX} | RGB_Q={RGB_Q} | Depth {DEPTH_SIZE_STAGE1} to {DEPTH_SIZE_FINAL} @ {TX_FPS_DEPTH} fps | "
          f"Net stats: {'on' if args.net_stats else 'off'} | Warn={warn_mode}")

    # MJPG writer state
    out_path = args.save_video
    out_fps  = float(args.save_fps)
    out_size = None

    def _parse_wh(s):
        if not s: return None
        if "x" in s.lower():
            try:
                w, h = s.lower().split("x", 1)
                return (int(w), int(h))
            except Exception:
                return None
        return None

    user_size = _parse_wh(args.save_size or "")
    writer = None

    try:
        local_sector_counts = None
        local_sector_min_d  = None
        local_sector_active = None

        while True:
            now_ns = time.perf_counter_ns()
            if now_ns < next_send_ns:
                time.sleep(max(0.0, (next_send_ns - now_ns) / 1e9))
                now_ns = time.perf_counter_ns()

            with lock:
                depth = latest['depth']; rgb = latest['rgb']; color_ts_us = latest['ts_us']
                g_cam = None if gravity_cam is None else gravity_cam.copy()
            if depth is None or rgb is None or color_ts_us is None:
                next_send_ns += frame_interval_ns
                if args.preview and cv2.waitKey(1) & 0xFF == ord('q'): break
                continue

            # Hazards (compute on raw depth)
            raw_depth = depth
            d_for_fit = denoise_depth(raw_depth)
            # Make imu gravity consistent with vertically flipped depth image
            g_for_fit = None if g_cam is None else g_cam.copy()
            if C.CAMERA_UPSIDE_DOWN and g_for_fit is not None:
                g_for_fit[1] *= -1.0

            ground_mask, plane, _ = fit_ground_plane(
                d_for_fit, intr, scale, gravity_cam=g_for_fit, region_mode=args.ransac_region
            )
            hazards_list = []
            if plane is not None:
                H, W = raw_depth.shape
                hmap   = height_map_from_plane(raw_depth, intr, scale, plane)
                pdmap  = plane_depth_map(intr, plane, (H, W))
                depth_m_raw = np.where(raw_depth > 0, raw_depth.astype(np.float32) * scale, np.nan)
                roi       = build_walk_roi((H, W), mode="narrow")
                edge_mask = depth_edge_mask(raw_depth)
                pos_h = np.isfinite(hmap) & (hmap > (0.5 * 0.08))
                ignore_mask = cv2.dilate(pos_h.astype(np.uint8), np.ones((5,5), np.uint8), 1).astype(bool)
                hazards_list += detect_dropoffs(depth_m=depth_m_raw, plane_depth_m=pdmap,
                                                height_m=hmap, roi_mask=roi, edge_mask=edge_mask,
                                                fx=float(intr.fx), ignore_mask=ignore_mask)

            # Ground zeroing and depth tranmission path
            dproc = denoise_depth(raw_depth)
            if ground_mask is not None:
                dproc[ground_mask] = 0
            dproc = filter_depth_edges(dproc)
            dproc_stage1 = cv2.resize(dproc, DEPTH_SIZE_STAGE1, interpolation=cv2.INTER_NEAREST)
            dproc_small  = cv2.resize(dproc_stage1, DEPTH_SIZE_FINAL,  interpolation=cv2.INTER_NEAREST)

            # Increase RTP ts
            rtp_ts = (rtp_ts + TS_STEP) & 0xFFFFFFFF

            # Send RGB (with device ts header)
            jpg = encode_jpeg(rgb, RGB_Q)
            if jpg is None:
                next_send_ns += frame_interval_ns
                if args.preview and cv2.waitKey(1) & 0xFF == ord('q'): break
                continue
            rgb_payload = struct.pack('!Q', int(color_ts_us)) + jpg
            seq_r, by_r = send_rtp(sock, rgb_payload, PT_RGB, SSRC_RGB, seq_r, rtp_ts)
            if args.net_stats: bytes_r += by_r

            # Send depth with same device ts header
            if (depth_frame_counter % send_depth_every) == 0:
                ok2, png = cv2.imencode('.png', dproc_small, [cv2.IMWRITE_PNG_COMPRESSION, 9])
                if ok2:
                    dep_payload = struct.pack('!Q', int(color_ts_us)) + png.tobytes()
                    seq_d, by_d = send_rtp(sock, dep_payload, PT_DEPTH, SSRC_DEPTH, seq_d, rtp_ts)
                    if args.net_stats: bytes_d += by_d
            depth_frame_counter += 1

            # Emit terrain hazard warnings + optional prints
            for hz in hazards_list:
                if not args.no_warn_prints:
                    if hz.kind == "dropoff":
                        print(f"[HAZARD] Drop-off ~{hz.dist_m:.2f} m ahead, width ~{hz.width_m:.2f} m")
                    elif hz.kind == "stepup":
                        print(f"[HAZARD] Step-up ~{hz.dist_m:.2f} m ahead, height ~{hz.height_m:.2f} m, width ~{hz.width_m:.2f} m")
                if warn_mode != "off":
                    warn.send(_hazard_to_event(hz))

            # Local proximity hazards via sector occupancy
            local_sector_counts = local_sector_min_d = local_sector_active = None
            if C.LOCAL_OBS_WARN and C.LOCAL_OBS_METHOD == "sectors":
                try:
                    counts, min_dists, active, _mask = _sector_occupancy(dproc_small, scale)

                    # Emit to all active sectors
                    for idx, (a, md) in enumerate(zip(active, min_dists)):
                        if not a or not np.isfinite(md):
                            continue
                        direction = _sector_to_dir(idx)
                        az = _sector_az(idx)
                        payload = {
                            "cls": "obstacle",
                            "dir": direction,
                            "dist_m": float(md),
                            "az_deg": float(az),
                            "level": 1,
                            "motion": "stationary",
                            "risk": 0.0
                        }
                        if warn_mode != "off":
                            warn.send(payload)

                    local_sector_counts = counts
                    local_sector_min_d  = min_dists
                    local_sector_active = active
                except Exception:
                    pass

            # Save side by side frames with overlays
            if out_path:
                H, W = raw_depth.shape
                depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(dproc, alpha=0.03), cv2.COLORMAP_JET)
                rgb_vis = rgb.copy()

                dir_active = set()
                if local_sector_active is not None:
                    for idx, a in enumerate(local_sector_active):
                        if a:
                            dir_active.add(_sector_to_dir(idx))
                dir_active |= warn.overlay.active_dirs(ttl_s=0.75)

                def _draw_word(img, text, anchor_x, anchor_y):
                    fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.9
                    cv2.putText(img, text, (anchor_x, anchor_y), fs, 0.9, (0,0,0), 4, cv2.LINE_AA)
                    cv2.putText(img, text, (anchor_x, anchor_y), fs, 0.9, (255,255,255), 2, cv2.LINE_AA)

                show_left   = ("left"   in dir_active)
                show_center = ("center" in dir_active)
                show_right  = ("right"  in dir_active)

                if show_left:   _draw_word(rgb_vis, "left",   10, 26)
                if show_center:
                    (tw, thh), _ = cv2.getTextSize("centre", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    _draw_word(rgb_vis, "centre", max(10, (W - tw)//2), 26)
                if show_right:
                    (tw, thh), _ = cv2.getTextSize("right", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    _draw_word(rgb_vis, "right", W - tw - 10, 26)

                if args.save_rx:
                    phrase = warn.overlay.last_phrase_text(ttl_s=1.5)
                    if phrase:
                        fs, sc, th = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                        (tw, thh), _ = cv2.getTextSize(phrase, fs, sc, th)
                        x = max(10, (W - tw)//2)
                        y = H - 12
                        pad = 6
                        x0, y0, x1, y1 = x - pad, y - thh - pad, x + tw + pad, y + pad//2
                        x0 = max(0, x0); y0 = max(0, y0); x1 = min(W-1, x1); y1 = min(H-1, y1)
                        cv2.rectangle(rgb_vis, (x0, y0), (x1, y1), (0,0,0), -1)
                        cv2.putText(rgb_vis, phrase, (x, y), fs, sc, (255,255,255), th, cv2.LINE_AA)

                side_by_side = np.hstack([rgb_vis, depth_vis])

                if writer is None:
                    out_w, out_h = side_by_side.shape[1], side_by_side.shape[0]
                    out_size = user_size if user_size is not None else (out_w, out_h)
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    writer = cv2.VideoWriter(out_path, fourcc, out_fps, out_size)
                    if not writer.isOpened():
                        print(f"[SAVE] Failed to open '{out_path}' for MJPG; disabling save.")
                        writer = None

                if writer is not None:
                    if (side_by_side.shape[1], side_by_side.shape[0]) != out_size:
                        frame_out = cv2.resize(side_by_side, out_size, interpolation=cv2.INTER_AREA)
                    else:
                        frame_out = side_by_side
                    writer.write(frame_out)

            # Preview overlay
            if args.preview and now_ns >= next_preview_ns:
                H, W = raw_depth.shape
                tx_vis = cv2.applyColorMap(cv2.convertScaleAbs(dproc, alpha=0.03), cv2.COLORMAP_JET)
                try:
                    _ = cv2.COLORMAP_JET
                except AttributeError:
                    pass

                overlay = tx_vis.copy()
                roi = build_walk_roi((H, W), mode="narrow")
                overlay[roi] = cv2.addWeighted(overlay[roi], 0.6, np.full_like(overlay[roi], (0,0,0)), 0.4, 0)

                for hz in hazards_list:
                    col = (0, 0, 255) if hz.kind == "dropoff" else (0, 255, 255)
                    mask_u8 = (hz.mask.astype(np.uint8) * 255)
                    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay, cnts, -1, col, 2)
                    label = f"{'DROP' if hz.kind=='dropoff' else 'STEP'} {hz.dist_m:.1f}m"
                    x,y,w,h = cv2.boundingRect(mask_u8)
                    cv2.putText(overlay, label, (x, max(20, y-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)

                if local_sector_counts is not None:
                    _draw_sector_overlay(overlay, local_sector_counts, local_sector_min_d, local_sector_active)

                rgb_small = cv2.resize(rgb, (W, H))
                ground_pct = 100.0 * float(np.count_nonzero(ground_mask)) / float(raw_depth.size)
                cv2.putText(tx_vis, f"Ground removed: {ground_pct:.1f}%", (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

                combo = np.hstack([rgb_small, tx_vis, overlay])
                cv2.putText(combo, f"RANSAC: {args.ransac_region} | Max {float(args.hazard_max_dist):.1f}m | Warn={warn_mode}",
                            (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.imshow("preview", combo)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    raise KeyboardInterrupt
                next_preview_ns = now_ns + int(1e9 / max(0.1, args.preview_rate))

            if args.net_stats:
                now_ns2 = time.perf_counter_ns()
                if now_ns2 - last_log_ns >= 1_000_000_000:
                    sec = (now_ns2 - last_log_ns) / 1e9
                    mbps_r = (bytes_r * 8.0) / 1e6 / sec
                    mbps_d = (bytes_d * 8.0) / 1e6 / sec
                    total  = mbps_r + mbps_d
                    print(f"[TX] {frames:2d} fps | RGB {mbps_r:4.1f} Mb/s | Depth {mbps_d:4.1f} Mb/s | Total {total:4.1f} Mb/s")
                    frames = 0; bytes_r = 0; bytes_d = 0
                    last_log_ns = now_ns2

            frames += 1
            next_send_ns += frame_interval_ns

    except KeyboardInterrupt:
        pass
    finally:
        # stop threads before stopping the pipeline
        try:
            stop_event.set()
            thr_demux.join(timeout=1.0)
        except Exception:
            pass
        try:
            if rx is not None: rx.stop()
        except Exception:
            pass
        try:
            pipe.stop()
        except Exception:
            pass
        try:
            sock.close()
        except Exception:
            pass
        try:
            if writer is not None:
                writer.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print("\nStopped")

if __name__ == "__main__":
    main()
