import os
from typing import Literal, Optional

try:
    import board
    import busio
    from adafruit_tca9548a import TCA9548A
    import adafruit_drv2605
    _HARDWARE_OK = True
except Exception:
    _HARDWARE_OK = False

Direction = Literal["left","center","right"]

EFFECT_STRONG = 1  # Strong click 
EFFECT_MEDIUM = 2  # Strong click 
EFFECT_SOFT   = 7  # Soft click 

def _parse_channels_env(default=(0,1,7)):
    s = os.environ.get("HAPTICS_CHANNELS", "")
    if not s:
        return default
    try:
        parts = [int(x.strip()) for x in s.split(",")]
        if len(parts) != 3: return default
        if any(ch < 0 or ch > 7 for ch in parts): return default
        return tuple(parts)
    except Exception:
        return default

class Haptics:
    def __init__(self, tca_addr: int = 0x70):
        self.ready = False
        self.drvL = self.drvC = self.drvR = None

        # Vibration disc multiplexer channel map: left=0, center=1, right=7
        self.ch_left, self.ch_center, self.ch_right = _parse_channels_env((0,1,7))

        if not _HARDWARE_OK:
            return
        try:
            i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)
            self._tca = TCA9548A(i2c, address=tca_addr)

            self.drvL = adafruit_drv2605.DRV2605(self._tca[self.ch_left])
            self.drvC = adafruit_drv2605.DRV2605(self._tca[self.ch_center])
            self.drvR = adafruit_drv2605.DRV2605(self._tca[self.ch_right])

            self._clear_all()
            self.ready = True
            print(f"[HAPTIC] TCA @0x{tca_addr:02X} | channels L/C/R = "
                  f"{self.ch_left}/{self.ch_center}/{self.ch_right}")
        except Exception as e:
            print(f"[HAPTIC] Init failed: {e}")

    def _dev_for(self, direction: Direction):
        return {"left": self.drvL, "center": self.drvC, "right": self.drvR}[direction]

    def _clear(self, drv):
        for i in range(8):
            drv.sequence[i] = adafruit_drv2605.Effect(0)

    def _clear_all(self):
        for drv in (self.drvL, self.drvC, self.drvR):
            if drv is not None:
                self._clear(drv)

    def _play_effects(self, drv, effects):
        if drv is None:
            return
        self._clear(drv)
        for i, eff in enumerate(effects[:8]):
            drv.sequence[i] = adafruit_drv2605.Effect(eff)
        drv.play()

    def high_triple_click(self, direction: Direction):
        if not self.ready:
            print(f"[HAPTIC] {direction}: STRONG triple-click (simulated)")
            return
        self._play_effects(self._dev_for(direction), [EFFECT_STRONG, EFFECT_STRONG, EFFECT_STRONG])

    def moderate_double(self, direction: Direction):
        if not self.ready:
            print(f"[HAPTIC] {direction}: MEDIUM double-click (simulated)")
            return
        self._play_effects(self._dev_for(direction), [EFFECT_MEDIUM, EFFECT_MEDIUM])

    def low_soft_buzz(self):
        if not self.ready:
            print(f"[HAPTIC] center: SOFT buzz (simulated)")
            return
        self._play_effects(self.drvC, [EFFECT_SOFT])

    def low_soft_buzz_dir(self, direction: Direction):
        # Low intensity soft buzz on specific direction
        if not self.ready:
            print(f"[HAPTIC] {direction}: SOFT buzz (simulated)")
            return
        self._play_effects(self._dev_for(direction), [EFFECT_SOFT])


    def strong_pulse(self, direction: Direction):
        # Single strong click
        if not self.ready:
            print(f"[HAPTIC] {direction}: STRONG pulse (simulated)")
            return
        self._play_effects(self._dev_for(direction), [EFFECT_STRONG])

_h: Optional[Haptics] = None
def get_haptics() -> Haptics:
    global _h
    if _h is None:
        _h = Haptics()
        if not _HARDWARE_OK:
            print("[HAPTIC] Libraries not available; prints only.")
        elif not _h.ready:
            print("[HAPTIC] Init failed; prints only.")
    return _h
