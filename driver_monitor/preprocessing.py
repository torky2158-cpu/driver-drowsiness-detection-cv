import math

import cv2
import numpy as np

from . import config
from .geometry import LEFT_EYE, RIGHT_EYE, region


# Keep the eye ROI contrast settings independent of night enhancement.
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_NIGHT_CLAHE = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
_LEVELS = np.arange(256, dtype=np.float32) / 255
_GAMMA_TABLES = np.stack([
    np.rint(255 * _LEVELS ** (g / 100)).astype(np.uint8) for g in range(50, 101)
])


class NightMode:
    """Track raw brightness over time, independently for each video stream."""

    def __init__(self):
        self.level = None
        self.last_time = None
        self.active = False

    def update(self, light, now):
        if self.last_time is None or now < self.last_time or light < config.MIN_LIGHT:
            self.level = light
        else:
            # A 250 ms time constant gives similar behavior across frame rates.
            alpha = 1 - math.exp(-(now - self.last_time) / 0.25)
            self.level += alpha * (light - self.level)
        self.last_time = now
        threshold = config.NIGHT_EXIT if self.active else config.NIGHT_ENTER
        self.active = self.level < threshold
        return self.active


def brightness(frame, box=None):
    if box is not None:
        x1, y1, x2, y2 = box
        frame = frame[y1:y2, x1:x2]
    return float(cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY).mean())


def enhance_night(frame, level=None):
    """Lift shadows on luminance only, tapering the effect near daylight."""
    if level is None:
        level = brightness(frame)
    strength = min(1.0, max(0.0, (config.NIGHT_EXIT - level) / 55))
    table = _GAMMA_TABLES[round(50 * (1 - strength))]
    y, cr, cb = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb))
    # Reduce sensor noise before contrast enhancement, preserving strong edges.
    smooth = cv2.bilateralFilter(y, 5, 16, 2)
    lifted = cv2.LUT(smooth, table)
    weight = 0.4 * strength
    enhanced = cv2.addWeighted(lifted, 1 - weight, _NIGHT_CLAHE.apply(lifted), weight, 0)
    return cv2.cvtColor(cv2.merge((enhanced, cr, cb)), cv2.COLOR_YCrCb2BGR)


def glare_mask(roi):
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (0, 0, 240), (180, 40, 255))
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def remove_glare(frame, points):
    for indices in (RIGHT_EYE, LEFT_EYE):
        roi, _ = region(frame, points, indices)
        if roi.size:
            mask = glare_mask(roi)
            if 0.005 < cv2.countNonZero(mask) / mask.size < 0.3:
                roi[:] = cv2.inpaint(roi, mask, 3, cv2.INPAINT_TELEA)
