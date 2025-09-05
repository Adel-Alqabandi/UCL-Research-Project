import shutil, subprocess, threading, time
from typing import Callable, Optional, Tuple

from haptics import get_haptics
from audio_feedback import AudioFeedback
import client_config as C

LEVEL_NAMES = {3: "high", 2: "moderate", 1: "low", 0: "harmless"}
VEHICLES = {"car","vehicle","bus","truck","motorbike","motorcycle", "van"}
PERSONS  = {"person","runner","pedestrian"}

def _classify(payload: dict) -> str:
    """Category strictly from numeric level."""
    lvl = int(payload.get("level", 0))
    if lvl >= 3: return "high"
    if lvl == 2: return "moderate"
    if lvl == 1: return "low"
    return "harmless"
def _phrase_for(payload: dict) -> Optional[str]:
    # Rules:
    # If level 3 or 2 then speak
    # If approaching: "Approaching {cls} {direction} {distance} meters"
    # If stationary: "{cls} {direction} {distance} meters"

    # If level 1 then no speech
    try:
        lvl = int(payload.get("level", 0))
    except Exception:
        lvl = 0
    if lvl < 2:
        return None  # only level 3/2 speak

    cls_in = str(payload.get("cls", "object")).lower()
    if cls_in in VEHICLES:
        noun = "Vehicle"
    elif cls_in in PERSONS:
        noun = "Person"
    else:
        noun = cls_in.capitalize() if cls_in else "Object"

    direction = str(payload.get("dir", "center"))
    try:
        dist = float(payload.get("dist_m", 0.0))
    except Exception:
        dist = 0.0

    motion = str(payload.get("motion", "")).lower()
    prefix = "Approaching " if motion == "approaching" else ""

    return f"{prefix}{noun} {direction} {dist:.2f} meters"

class _Limiter:
    # Warning limiter based on repeated category, class, dir cooldown
    def __init__(self):
        self.last = {}

    def allow(self, key: Tuple[str,str,str], cooldown_s: float) -> bool:
        now = time.monotonic()
        t0 = self.last.get(key, 0.0)
        if now - t0 >= cooldown_s:
            self.last[key] = now
            return True
        return False

class WarnHandler:
    def __init__(self,
                 use_speech: bool = C.USE_SPEECH_WHEN_AVAILABLE,
                 dist_hysteresis_m: float = C.DIST_HYSTERESIS_M):
        self.hp = get_haptics()
        self.au = AudioFeedback()
        self.limiter = _Limiter()

        self.use_speech = bool(use_speech)

        # Always derive cooldowns from per-level haptic rates (Hz)
        r_high = float(getattr(C, "HAPTIC_RATE_HIGH_HZ", 0.0))
        r_mod  = float(getattr(C, "HAPTIC_RATE_MODERATE_HZ", 0.0))
        r_low  = float(getattr(C, "HAPTIC_RATE_LOW_HZ", 0.0))
        # If rate <= 0, treat as no repeat
        self.cool_high = (1.0 / r_high) if r_high > 0 else float('inf')
        self.cool_mod  = (1.0 / r_mod)  if r_mod  > 0 else float('inf')
        self.cool_low  = (1.0 / r_low)  if r_low  > 0 else float('inf')

        self.last_audio_dist = {}
        self.dist_hyst = float(dist_hysteresis_m)

        self._audio_busy = threading.Lock()
        self._have_espeak = shutil.which("espeak-ng") is not None

    def _should_play_audio(self, cat: str, cls_lower: str, direction: str, dist_m: float) -> bool:
        try:
            d = float(dist_m)
        except Exception:
            d = None
        if d is None or not (d == d):
            return True
        key = (cat, cls_lower, direction)
        last = self.last_audio_dist.get(key)
        if last is None or abs(d - last) >= self.dist_hyst:
            self.last_audio_dist[key] = d
            return True
        return False

    def _with_audio_gate(self, play_fn):
        if not self._audio_busy.acquire(blocking=False):
            return  # audio in progress
        try:
            play_fn()
        finally:
            self._audio_busy.release()

    def _speak_blocking(self, text: str):
        if not text or not self.use_speech or not self._have_espeak:
            return
        subprocess.run(
            ["espeak-ng", "-v", "en", "-s", "175", "-a", "140", "-p", "40", text],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
        )

    def handle_event(self, payload: dict):
        try:
            cls       = str(payload.get("cls", "object"))
            direction = str(payload.get("dir", "center")).lower()
            dist_m    = float(payload.get("dist_m", 0.0))
            az_deg    = float(payload.get("az_deg", 0.0))  # not using this for now
            level     = int(payload.get("level", 0))
            motion    = str(payload.get("motion", ""))
            # if risk not given, put default 0
            risk      = float(payload.get("risk", 0.0))
        except Exception:
            return
        cls_lower = cls.lower()
        if cls_lower in VEHICLES:
            cls = "Vehicle"
            payload["cls"] = cls
        elif cls_lower in PERSONS:
            cls = "Person"
            payload["cls"] = cls
        else:
            cls = cls.capitalize() if cls else "Object"
            payload["cls"] = cls

        cat = _classify(payload)  # strictly by numeric level
        key = (cat, cls.lower(), direction)
        dir3 = direction if direction in ("left","center","right") else "center"

        print(f"[WARN] {cls.lower()} {direction} {dist_m:.2f}m "
              f"lvl={LEVEL_NAMES.get(level, level)} (cat={cat})")

        # Level 3: strong haptic + speech
        if level >= 3:
            if self.limiter.allow(key, self.cool_high):
                self.hp.high_triple_click(dir3)
                if self.use_speech and self._have_espeak and self._should_play_audio("high", cls.lower(), direction, dist_m):
                    phrase = _phrase_for(payload)
                    if phrase:
                        self._with_audio_gate(lambda: self._speak_blocking(phrase))

        # Level 2: moderate haptic + speech
        elif level == 2:
            if self.limiter.allow(key, self.cool_mod):
                self.hp.moderate_double(dir3)
                if self.use_speech and self._have_espeak and self._should_play_audio("moderate", cls.lower(), direction, dist_m):
                    phrase = _phrase_for(payload)
                    if phrase:
                        self._with_audio_gate(lambda: self._speak_blocking(phrase))

        # Level 1: low haptic no speech
        elif level == 1:
            if self.limiter.allow(key, self.cool_low):
                try:
                    self.hp.low_soft_buzz_dir(dir3)
                except Exception:
                    self.hp.low_soft_buzz()
