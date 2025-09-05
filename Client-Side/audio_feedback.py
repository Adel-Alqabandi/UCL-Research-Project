import math, shutil, subprocess, os
from typing import Literal, Optional, Tuple
import numpy as np

Direction = Literal["left","center","right"]

def _has_cmd(name: str) -> bool:
    return shutil.which(name) is not None

def _guess_alsa_device() -> Optional[str]:
    #Try to find an I2S DAC card

    if not _has_cmd("aplay"):
        return None
    try:
        out = subprocess.check_output(["aplay", "-l"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return None

    preferred_keywords = ("hifiberry", "sndrpihifiberry", "i2s", "pcm510", "pcm512")
    for line in out.splitlines():
        low = line.lower()
        if any(k in low for k in preferred_keywords) and "card" in low:
            parts = low.split()
            try:
                idx = parts.index("card")
                cardnum = parts[idx+1].rstrip(":")
                return f"plughw:CARD={cardnum},DEV=0"
            except Exception:
                continue
    return None

class AudioFeedback:
    # Audio backend. Plays speech with espeak-ng

    def __init__(self, alsa_device: Optional[str] = None, sample_rate: int = 48000):
        self.sample_rate = int(sample_rate)
        env_dev = os.environ.get("ALSA_DEVICE")
        auto_dev = _guess_alsa_device()
        self.alsa_device = alsa_device or env_dev or auto_dev or "default"

        self.have_espeak = _has_cmd("espeak-ng")
        self.have_aplay  = _has_cmd("aplay")

        print(f"[AUDIO] ALSA device = {self.alsa_device}"
              f" | espeak-ng={'yes' if self.have_espeak else 'no'}"
              f" | aplay={'yes' if self.have_aplay else 'no'}")

    # Speech
    def speak(self, text: str):
        if not text:
            return
        if self.have_espeak:
            subprocess.Popen(
                ["espeak-ng", "-v", "en", "-s", "175", "-a", "140", "-p", "40", text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

    # Tones (decided not to use for now)
    def _tone(self, freq_hz: float, dur_ms: int, volume: float = 0.45) -> np.ndarray:
        n = int(self.sample_rate * (dur_ms / 1000.0))
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        wave = np.sin(2.0 * math.pi * float(freq_hz) * t) * float(volume)
        return np.clip((wave * 32767.0), -32768, 32767).astype(np.int16)

    def _silence(self, dur_ms: int) -> np.ndarray:
        n = int(self.sample_rate * (dur_ms / 1000.0))
        return np.zeros(n, dtype=np.int16)

    def _play_pcm_stereo(self, left: np.ndarray, right: np.ndarray):
        if not self.have_aplay:
            return
        n = max(len(left), len(right))
        if len(left)  < n: left  = np.pad(left,  (0, n - len(left)),  mode="constant")
        if len(right) < n: right = np.pad(right, (0, n - len(right)), mode="constant")
        interleaved = np.empty((n * 2,), dtype=np.int16)
        interleaved[0::2] = left
        interleaved[1::2] = right
        try:
            subprocess.run(
                ["aplay", "-q", "-D", self.alsa_device, "-f", "S16_LE", "-r", str(self.sample_rate), "-c", "2"],
                input=interleaved.tobytes(),
                check=False
            )
        except Exception:
            # Don't crash program if audio fails
            pass

    def _pan(self, mono: np.ndarray, direction: Direction) -> Tuple[np.ndarray, np.ndarray]:
        if direction == "left":
            return mono, np.zeros_like(mono)
        if direction == "right":
            return np.zeros_like(mono), mono
        return mono, mono  # center

    # Tone patterns
    def high_risk_tone(self, direction: Direction):
        b1 = self._tone(900, 120, 0.50)
        gap = self._silence(100)
        b2 = self._tone(1200, 180, 0.60)
        mono = np.concatenate([b1, gap, b2])
        L, R = self._pan(mono, direction)
        self._play_pcm_stereo(L, R)

    def moderate_risk_tone(self, direction: Direction):
        mono = self._tone(800, 150, 0.50)
        L, R = self._pan(mono, direction)
        self._play_pcm_stereo(L, R)
