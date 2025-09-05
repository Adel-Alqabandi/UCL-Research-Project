import os, time, glob
from dataclasses import dataclass
import cv2
import numpy as np

from config import FX, FY, CX, CY, DEPTH_SCALE, DEPTH_MIN_M, DEPTH_MAX_M  # kept for compatibility if imported elsewhere


@dataclass
class FrameItem:
    index: int
    ts_us: int
    rgb: np.ndarray
    depth_mm: np.ndarray


def _safe_imread(path, flags):
    for _ in range(3):
        img = cv2.imread(path, flags)
        if img is not None:
            return img
        time.sleep(0.005)
    return None


def frame_iterator_live(data_dir, poll_hz=60):
    # Live file-watcher that always yields the most recent synchronized RGB/depth pair.
    # Picks the newest rgb/depth pair by numeric stem.
    # Looks up its timestamp in times.txt by line index.
    # Skips backlog (always jumps to newest).
    # Yields frames as soon as both rgb and depth exist and have a timestamp.

    rgb_dir = os.path.join(data_dir, "rgb")
    depth_dir = os.path.join(data_dir, "depth")
    times_path = os.path.join(data_dir, "times.txt")

    # Wait for minimal structure
    warned = False
    while not (os.path.isdir(rgb_dir) and os.path.isdir(depth_dir) and os.path.isfile(times_path)):
        if not warned:
            print(f"[LIVE] Waiting for data dir at {data_dir} "
                  f"(rgb:{os.path.isdir(rgb_dir)} depth:{os.path.isdir(depth_dir)} times:{os.path.isfile(times_path)})")
            warned = True
        time.sleep(0.2)

    sleep_s = 1.0 / max(1.0, poll_hz)
    last_stem = -1
    verbose = os.environ.get("NAV_LIVE_VERBOSE", "0") == "1"

    def newest_complete_after(last_seen):
        try:
            rgb_files = glob.glob(os.path.join(rgb_dir, "*.jpg"))
            depth_files = glob.glob(os.path.join(depth_dir, "*.png"))
            if not rgb_files or not depth_files:
                return None

            def stems(files):
                out = []
                for p in files:
                    s = os.path.splitext(os.path.basename(p))[0]
                    if s.isdigit():
                        out.append(int(s))
                return set(out)

            common = stems(rgb_files) & stems(depth_files)
            newer = [s for s in common if s > last_seen]
            if not newer:
                return None

            stem = max(newer)
            rp = os.path.join(rgb_dir, f"{stem:06d}.jpg")
            dp = os.path.join(depth_dir, f"{stem:06d}.png")
            mt = max(os.path.getmtime(rp), os.path.getmtime(dp))
            return stem, rp, dp, mt
        except Exception:
            return None

    def read_ts_for_index(idx):
        try:
            with open(times_path, "r") as f:
                for i, ln in enumerate(f):
                    if i == idx:
                        ln = ln.strip()
                        if ln:
                            return int(ln)
                        return None
        except Exception:
            return None
        return None

    while True:
        picked = newest_complete_after(last_stem)
        if picked is None:
            time.sleep(sleep_s)
            continue

        stem, rgb_path, depth_path, _ = picked

        if stem == last_stem:
            time.sleep(sleep_s)
            continue

        ts_us = read_ts_for_index(stem)
        if ts_us is None:
            time.sleep(sleep_s)
            continue

        rgb = _safe_imread(rgb_path, cv2.IMREAD_COLOR)
        depth = _safe_imread(depth_path, cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            time.sleep(sleep_s)
            continue

        if verbose:
            try:
                print(f"[LIVE] stem={stem:06d} ts_us={ts_us} "
                      f"rgb='{os.path.basename(rgb_path)}' depth='{os.path.basename(depth_path)}'")
            except Exception:
                pass

        last_stem = stem
        yield FrameItem(index=stem, ts_us=ts_us, rgb=rgb, depth_mm=depth)
