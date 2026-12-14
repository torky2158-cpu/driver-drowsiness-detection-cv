import cv2
import numpy as np

from .geometry import INNER_LIPS, distance, region

_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
# Relative to mouth width squared, below the 0.02 yawn decision threshold.
_MIN_CONTOUR_RATIO = 0.01


def mar(points):
    vertical = sum(distance(points, a, b) for a, b in ((81, 178), (13, 14), (311, 402)))
    return vertical / (3 * distance(points, 78, 308) + 1e-6)


def chain_code(contour):
    directions = {(1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3,
                  (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7}
    path = contour[:, 0, :]
    steps = np.roll(path, -1, axis=0) - path
    return [directions[(int(x), int(y))] for x, y in steps if (int(x), int(y)) in directions]


def segment_mouth(gray, hull, width):
    """Return a filled opening mask, its outer boundary and normalized area."""
    clean = np.zeros_like(gray)
    if width <= 0:
        return clean, None, 0.0
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    limit = min(otsu, blurred.mean() * 0.7)
    _, binary = cv2.threshold(blurred, limit, 255, cv2.THRESH_BINARY_INV)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, hull, 255)
    binary = cv2.morphologyEx(cv2.bitwise_and(binary, mask), cv2.MORPH_OPEN, _KERNEL)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _KERNEL)
    binary = cv2.bitwise_and(binary, mask)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return clean, None, 0.0
    contour = max(contours, key=cv2.contourArea)
    opening = cv2.contourArea(contour) / width ** 2
    if opening < _MIN_CONTOUR_RATIO:
        return clean, None, 0.0

    # Show only the contour used for area and chain code, filling internal holes.
    cv2.drawContours(clean, [contour], -1, 255, cv2.FILLED)
    return clean, contour, opening


def mouth_analysis(frame, points):
    roi, hull = region(frame, points, INNER_LIPS, 0.15)
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    binary, contour, opening = segment_mouth(gray, hull, distance(points, 78, 308))
    return {"gray": gray, "binary": binary, "contour": contour, "opening": float(opening)}
