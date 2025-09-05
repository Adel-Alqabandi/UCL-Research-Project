import argparse
import socket
import struct
import time
import os
import glob
import cv2
import numpy as np
import json
import shutil

# Basic config
PT_RGB = 96
PT_DEPTH = 97
CLOCK = 90000

# Idle thresholds (seconds)
IDLE_RESET_SEC = 20.0     # restart if no packets for this long
FRAME_IDLE_SEC = 15.0     # restart if no paired frames for this lon

# Listen address/port and output directory
HOST = "::"
PORT = 60000
DATA_DIR = "/root/data/my_run"
PI_ADDR_PATH = "/tmp/pi_warn_addr.json"

# Helpers
def save_pi_addr(ip, port):
    # Save last sender IPv6 for warning transmission
    payload = {"ip": ip, "port": port, "ts": time.time()}
    tmp = PI_ADDR_PATH + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, PI_ADDR_PATH)
    except Exception:
        pass

def clear_data(data_dir):
    # Create rgb/ and depth/ folders and remove old times.txt
    for sd in ["rgb", "depth"]:
        p = os.path.join(data_dir, sd)
        if os.path.exists(p):
            shutil.rmtree(p)
        os.makedirs(p, exist_ok=True)
    times_path = os.path.join(data_dir, "times.txt")
    if os.path.exists(times_path):
        try:
            os.remove(times_path)
        except Exception:
            pass

def make_socket(host, port, timeout_sec=1.0):
    # Create an IPv6 UDP socket with a small timeout
    s = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))
    try:
        s.settimeout(float(timeout_sec))
    except Exception:
        pass
    return s

class RTPPacket:
    def __init__(self, version, marker, pt, seq, ts, ssrc, payload):
        self.version = version
        self.marker = marker
        self.pt = pt
        self.seq = seq
        self.ts = ts
        self.ssrc = ssrc
        self.payload = payload

    @staticmethod
    def parse(data):
        if len(data) < 12:
            return None
        b0, b1, seq, ts, ssrc = struct.unpack("!BBHII", data[:12])
        version = b0 >> 6
        if version != 2:
            return None
        marker = (b1 >> 7) & 1
        pt = b1 & 0x7F
        return RTPPacket(version, marker, pt, seq, ts, ssrc, data[12:])

class FrameReassembler:
    # Collect fragments that share the same RTP timestamp and output a full frame
    # once the marker bit is seen
    def __init__(self, payload_type):
        self.pt = payload_type
        self.frames = {}
        self.ssrc = None

    def push(self, pkt):
        if pkt.pt != self.pt:
            return None

        if self.ssrc is None:
            self.ssrc = pkt.ssrc
        elif pkt.ssrc != self.ssrc:
            # ignore packets from a different stream until reset
            return None

        entry = self.frames.get(pkt.ts)
        if entry is None:
            entry = {"frags": []}
            self.frames[pkt.ts] = entry

        entry["frags"].append((pkt.seq, pkt.payload))

        if pkt.marker:
            # sort by sequence and check continuity
            frags = entry["frags"]
            frags.sort(key=lambda x: x[0])
            seqs = [s for (s, _) in frags]
            if len(seqs) > 0:
                if (seqs[-1] - seqs[0] + 1) != len(seqs):
                    # If missing fragment drop frame
                    del self.frames[pkt.ts]
                    return None

            payload = b"".join(p for (_, p) in frags)
            del self.frames[pkt.ts]
            return (pkt.ts, payload)

        return None

# Writes frames to disk for the other scripts
class FrameWriter:
    def __init__(self, data_dir):
        self.root = data_dir
        self.rgb_dir = os.path.join(self.root, "rgb")
        self.depth_dir = os.path.join(self.root, "depth")
        self.times_path = os.path.join(self.root, "times.txt")

        os.makedirs(self.rgb_dir, exist_ok=True)
        os.makedirs(self.depth_dir, exist_ok=True)
        os.makedirs(self.root, exist_ok=True)

        existing = sorted(glob.glob(os.path.join(self.rgb_dir, "*.jpg")))
        if existing:
            last = os.path.splitext(os.path.basename(existing[-1]))[0]
            try:
                self.idx = int(last) + 1
            except Exception:
                self.idx = len(existing)
        else:
            self.idx = 0

        self.times_file = open(self.times_path, "a", buffering=1)
        self.jpg_params = [cv2.IMWRITE_JPEG_QUALITY, 90]
        self.png_params = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    def make_name(self, i):
        return f"{i:06d}"

    def write_pair(self, rgb_bgr, depth_u16, ts_us):
        name = self.make_name(self.idx)
        rgb_path = os.path.join(self.rgb_dir, name + ".jpg")
        dep_path = os.path.join(self.depth_dir, name + ".png")

        cv2.imwrite(rgb_path, rgb_bgr, self.jpg_params)

        if depth_u16.dtype != np.uint16:
            depth_u16 = depth_u16.astype(np.uint16)
        cv2.imwrite(dep_path, depth_u16, self.png_params)

        try:
            self.times_file.write(str(int(ts_us)) + "\n")
            self.times_file.flush()
        except Exception:
            pass

        self.idx += 1

    def close(self):
        try:
            self.times_file.close()
        except Exception:
            pass

# Payload header strip
JPEG_SOI = b"\xff\xd8"
PNG_SIG = b"\x89PNG\r\n\x1a\n"

def maybe_strip_devts(payload):

    # If the payload starts with an 8-byte device timestamp header for big-endian,
    # return (dev_ts_us, image_bytes). Otherwise return (None, payload)
    if len(payload) < 8:
        return (None, payload)

    if payload[:2] == JPEG_SOI or payload[:8] == PNG_SIG:
        return (None, payload)

    img_after = payload[8:]
    if len(img_after) >= 2 and (img_after[:2] == JPEG_SOI or img_after[:8] == PNG_SIG):
        try:
            dev_ts_us = struct.unpack("!Q", payload[:8])[0]
        except Exception:
            dev_ts_us = None
        return (dev_ts_us, img_after)

    return (None, payload)

# Pair frames and preview window for testing
class SyncAndDisplay:
    def __init__(self, writer, enable_preview=False):
        self.enable_preview = bool(enable_preview)
        self.writer = writer
        self.rgb_cache = {}
        self.dep_cache = {}

        self.win_name = "Server Preview"
        if self.enable_preview:
            try:
                cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
            except Exception:
                print("[WARN] Could not create preview window.")

        # Count of paired frames emitted for fps
        self.pairs_total = 0
        self.current_fps = 0.0

    def pick_ts_us(self, dev_ts_rgb, dev_ts_dep):
        if dev_ts_rgb is not None:
            return int(dev_ts_rgb)
        if dev_ts_dep is not None:
            return int(dev_ts_dep)
        return int(time.time() * 1e6)

    def show_preview(self, rgb_bgr, depth_u16):
        try:
            # Make both images the same height
            target_h = max(rgb_bgr.shape[0], depth_u16.shape[0])

            # Depth upsampled with nearest
            target_w_d = int(depth_u16.shape[1] * target_h / float(depth_u16.shape[0]))
            depth_up = cv2.resize(depth_u16, (target_w_d, target_h), interpolation=cv2.INTER_NEAREST)

            d = depth_up.astype(np.float32)
            valid = (d > 0) & np.isfinite(d)
            if np.any(valid):
                dmin = float(np.percentile(d[valid], 5))
                dmax = float(np.percentile(d[valid], 95))
                if dmax <= dmin:
                    dmin = float(np.min(d[valid]))
                    dmax = float(np.max(d[valid]))
                d8 = np.clip((d - dmin) / max(1e-3, (dmax - dmin)), 0, 1)
                d8 = (d8 * 255.0).astype(np.uint8)
            else:
                d8 = np.zeros_like(depth_up, dtype=np.uint8)

            depth_color = cv2.applyColorMap(d8, cv2.COLORMAP_JET)

            # Resize rgb to target height
            if rgb_bgr.shape[0] != target_h:
                target_w_rgb = int(rgb_bgr.shape[1] * target_h / float(rgb_bgr.shape[0]))
                if target_h < rgb_bgr.shape[0]:
                    interp = cv2.INTER_AREA
                else:
                    interp = cv2.INTER_LINEAR
                rgb_resized = cv2.resize(rgb_bgr, (target_w_rgb, target_h), interpolation=interp)
            else:
                rgb_resized = rgb_bgr

            canvas = np.hstack([rgb_resized, depth_color])

            # Draw the shared fps value on every frame so it persists
            fps_text = f"{self.current_fps:.1f} fps"
            cv2.putText(canvas, fps_text, (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, fps_text, (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 1, cv2.LINE_AA)

            cv2.imshow(self.win_name, canvas)
            cv2.waitKey(1)
        except Exception as e:
            print("[PREVIEW] Error:", e)

    def submit_rgb(self, ts, img_bgr, dev_ts_us):
        self.rgb_cache[ts] = (img_bgr, dev_ts_us)
        self.try_emit(ts)

    def submit_depth(self, ts, depth_u16, dev_ts_us):
        self.dep_cache[ts] = (depth_u16, dev_ts_us)
        self.try_emit(ts)

    def try_emit(self, ts):
        if (ts not in self.rgb_cache) or (ts not in self.dep_cache):
            return
        rgb_bgr, dev_ts_rgb = self.rgb_cache.pop(ts)
        depth_u16, dev_ts_dep = self.dep_cache.pop(ts)

        ts_us = self.pick_ts_us(dev_ts_rgb, dev_ts_dep)
        self.writer.write_pair(rgb_bgr, depth_u16, ts_us)

        # Count emitted pairs for fps
        self.pairs_total += 1

        if self.enable_preview:
            self.show_preview(rgb_bgr, depth_u16)

# Receiver loop
def run_receiver(host, port, data_dir, enable_preview, print_fps):
    # Build the socket and state
    sock = make_socket(host, port, timeout_sec=1.0)
    re_rgb = FrameReassembler(PT_RGB)
    re_dep = FrameReassembler(PT_DEPTH)
    writer = FrameWriter(data_dir)
    sync = SyncAndDisplay(writer, enable_preview=enable_preview)

    last_pkt_time = time.time()
    last_pairs_seen = 0
    last_pair_time = time.time()

    # Shared fps computation for both overlay and console
    last_fps_pairs = 0
    last_fps_time = time.time()

    print(f"[RX] Listening on [{host}]:{port} (preview={'ON' if enable_preview else 'OFF'})")

    try:
        while True:
            # Try to receive one packet
            try:
                data, addr = sock.recvfrom(65535)
                last_pkt_time = time.time()
                ip = addr[0]
                save_pi_addr(ip, addr[1])

                pkt = RTPPacket.parse(data)
                if pkt is None:
                    pass
                elif pkt.pt == PT_RGB:
                    out = re_rgb.push(pkt)
                    if out:
                        rtp_ts, payload = out
                        dev_ts_us, img_bytes = maybe_strip_devts(payload)
                        arr = np.frombuffer(img_bytes, dtype=np.uint8)
                        rgb = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if rgb is not None:
                            sync.submit_rgb(rtp_ts, rgb, dev_ts_us)
                elif pkt.pt == PT_DEPTH:
                    out = re_dep.push(pkt)
                    if out:
                        rtp_ts, payload = out
                        dev_ts_us, img_bytes = maybe_strip_devts(payload)
                        arr = np.frombuffer(img_bytes, dtype=np.uint8)
                        depth = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
                        if depth is not None:
                            if depth.dtype != np.uint16:
                                try:
                                    depth = depth.astype(np.uint16)
                                except Exception:
                                    depth = None
                            if depth is not None:
                                sync.submit_depth(rtp_ts, depth, dev_ts_us)
            except socket.timeout:
                pass
            except KeyboardInterrupt:
                print("\n[RX] KeyboardInterrupt... exiting.")
                break

            # Update last_pair_time when new pairs appear
            if sync.pairs_total > last_pairs_seen:
                last_pairs_seen = sync.pairs_total
                last_pair_time = time.time()

            now = time.time()

            # Update shared fps once per second, draw it every frame
            if (now - last_fps_time) >= 1.0:
                delta_pairs = sync.pairs_total - last_fps_pairs
                delta_t = now - last_fps_time
                if delta_t > 0:
                    sync.current_fps = delta_pairs / delta_t
                    if print_fps:
                        print(f"[RX] {sync.current_fps:.1f} fps (paired RGB+Depth)")
                last_fps_pairs = sync.pairs_total
                last_fps_time = now

            # Restart if idle (rebind socket and reset state)
            if (now - last_pkt_time) >= IDLE_RESET_SEC:
                print(f"[RX] No packets for {IDLE_RESET_SEC:.0f}s... restarting.")
                try:
                    sock.close()
                except Exception:
                    pass
                sock = make_socket(host, port, timeout_sec=1.0)
                re_rgb = FrameReassembler(PT_RGB)
                re_dep = FrameReassembler(PT_DEPTH)
                sync.rgb_cache.clear()
                sync.dep_cache.clear()
                # Reset timers and fps counters
                now2 = time.time()
                last_pkt_time = now2
                last_pairs_seen = sync.pairs_total
                last_pair_time = now2
                last_fps_pairs = sync.pairs_total
                last_fps_time = now2
                continue

            if (now - last_pair_time) >= FRAME_IDLE_SEC:
                print(f"[RX] No paired frames for {FRAME_IDLE_SEC:.0f}s... restarting.")
                try:
                    sock.close()
                except Exception:
                    pass
                sock = make_socket(host, port, timeout_sec=1.0)
                re_rgb = FrameReassembler(PT_RGB)
                re_dep = FrameReassembler(PT_DEPTH)
                sync.rgb_cache.clear()
                sync.dep_cache.clear()
                # Reset timers and fps counters
                now2 = time.time()
                last_pkt_time = now2
                last_pairs_seen = sync.pairs_total
                last_pair_time = now2
                last_fps_pairs = sync.pairs_total
                last_fps_time = now2
                continue

    finally:
        writer.close()
        if enable_preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        try:
            sock.close()
        except Exception:
            pass

def main():
    parser = argparse.ArgumentParser(description="RTP RGB+Depth receiver")
    parser.add_argument("--preview", action="store_true", help="Enable RGB and depth preview window (default OFF)")
    parser.add_argument("--print-fps", action="store_true", help="Print FPS of paired frames (default OFF)")
    args = parser.parse_args()

    clear_data(DATA_DIR)
    run_receiver(HOST, PORT, DATA_DIR, enable_preview=args.preview, print_fps=args.print_fps)

if __name__ == "__main__":
    main()
