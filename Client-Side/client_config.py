# Local obstacle proximity
LOCAL_OBS_WARN   = True           # enable local proximity warnings
LOCAL_OBS_METHOD = "sectors"      # for future selection of obstacle detection method

# Local proximity detector
HAZARD_MIN_DIST_M      = 0.30   # ignore anything closer than this
HAZARD_THRESH_DIST_M   = 1.50   # distance threshold for obstacle detection

# Minimum number of close pixels in a sector to trigger local warning
HAZARD_MIN_PX = 220

# Morphological cleanup to suppress speckle noise
MORPH_OPEN  = 3                   # 0 disables, 3 is a small open
MORPH_CLOSE = 3                   # 0 disables, 3 is a small close

# Camera orientation
CAMERA_UPSIDE_DOWN = True         # flips left/right mapping for warnings

# Parameters to draw sector bars and minimum distance text in preview
DRAW_SECTORS          = True
SECTOR_ALPHA          = 0.25      # translucency of sector bars
SECTOR_TEXT_SCALE     = 0.6
SECTOR_TEXT_THICKNESS = 2

# Haptics and speech rate limiting and behaviour
USE_SPEECH_WHEN_AVAILABLE = True   # use espeak-ng if present
DIST_HYSTERESIS_M         = 0.5    # minimum time to speak again for same class/direction

# Set haptic pulse rates in Hz
HAPTIC_RATE_HIGH_HZ     = 5.0
HAPTIC_RATE_MODERATE_HZ = 3.0
HAPTIC_RATE_LOW_HZ      = 1.5

LISTEN_WARN_DEFAULT = True
