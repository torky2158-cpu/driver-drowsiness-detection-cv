import cv2
import numpy as np

from .geometry import LEFT_EYE, RIGHT_EYE, distance, region
from .preprocessing import CLAHE, glare_mask

_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def eye_ratio(points, eye):
    p1, p2, p3, p4, p5, p6 = eye
    return (distance(points, p2, p6) + distance(points, p3, p5)) / (2 * distance(points, p1, p4) + 1e-6)


def ear(points):
    return (eye_ratio(points, RIGHT_EYE) + eye_ratio(points, LEFT_EYE)) / 2


def segment_eye(gray, mask):
    """Highlight the dominant dark region for debug display, independently of EAR."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    # Estimate Otsu's threshold from inside the eyelids only.
    inside = mask != 0
    pixels = blurred[inside]
    binary = np.zeros_like(gray)
    if pixels.size == 0 or pixels.min() == pixels.max():
        return binary
    _, dark = cv2.threshold(pixels.reshape(-1, 1), 0, 255,
                            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    binary[inside] = dark.ravel()

    # A centered kernel removes speckles without shifting the mask.
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN_KERNEL)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if count <= 1:
        return opened
    # Label zero is background. Keep off-center regions when looking sideways.
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def eye_analysis(frame, points, indices):
    roi, hull = region(frame, points, indices)
    if roi.size == 0:
        return None
    gray = CLAHE.apply(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, hull, 255)
    binary = segment_eye(gray, mask)
    covered = cv2.countNonZero(cv2.bitwise_and(glare_mask(roi), mask))
    glare = covered / max(cv2.countNonZero(mask), 1)
    return {"gray": gray, "binary": binary, "glare": glare}
