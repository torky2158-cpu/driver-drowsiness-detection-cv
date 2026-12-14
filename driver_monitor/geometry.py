import cv2
import numpy as np


RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
INNER_LIPS = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)


def face_box(points, shape):
    height, width = shape[:2]
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    half = (high - low).max() * 0.575
    x1, y1 = np.clip(center - half, 0, (width, height)).astype(int)
    x2, y2 = np.clip(center + half, 0, (width, height)).astype(int)
    return int(x1), int(y1), int(x2), int(y2)


def crop_face(frame, points, size=192):
    x1, y1, x2, y2 = face_box(points, frame.shape)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return cv2.resize(frame[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


def distance(points, a, b):
    return float(np.linalg.norm(points[a] - points[b]))


def region(frame, points, indices, padding=0.35):
    selected = points[list(indices)]
    low, high = selected.min(axis=0), selected.max(axis=0)
    pad = (high[0] - low[0]) * padding
    height, width = frame.shape[:2]
    x1, y1 = np.clip(low - pad, 0, (width, height)).astype(int)
    x2, y2 = np.clip(high + pad, 0, (width, height)).astype(int)
    hull = cv2.convexHull((selected - (x1, y1)).astype(np.int32))
    return frame[y1:y2, x1:x2], hull
