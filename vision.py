import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
LANDMARKER = ROOT / "models" / "face_landmarker.task"
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
INNER_LIPS = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)

GAMMA_TABLE = np.array([255 * (i / 255) ** 0.6 for i in range(256)], dtype=np.uint8)
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# Mean gray level of the frame (or of the face box), used to detect dark cabins
def brightness(frame, box=None):
    if box is not None:
        x1, y1, x2, y2 = box
        frame = frame[y1:y2, x1:x2]
    return float(cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY).mean())


# Night mode: gamma correction brightens dark areas, CLAHE restores local contrast on the L channel
def enhance_night(frame):
    lab = cv2.cvtColor(cv2.LUT(frame, GAMMA_TABLE), cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# Wrapper around the MediaPipe Face Landmarker (478 landmarks, returned in pixel coordinates)
class FaceMesh:
    def __init__(self, video=False):
        if not LANDMARKER.exists():
            LANDMARKER.parent.mkdir(parents=True, exist_ok=True)
            print("Downloading face landmarker model...")
            partial = LANDMARKER.with_suffix(".part")
            urllib.request.urlretrieve(LANDMARKER_URL, partial)
            partial.replace(LANDMARKER)
        self.video = video
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_buffer=LANDMARKER.read_bytes()),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_faces=1,
        ))

    def detect(self, frame, timestamp_ms=None):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if self.video:
            result = self.landmarker.detect_for_video(image, timestamp_ms)
        else:
            result = self.landmarker.detect(image)
        if not result.face_landmarks:
            return None
        height, width = frame.shape[:2]
        return np.array([(p.x * width, p.y * height) for p in result.face_landmarks[0]], dtype=np.float32)


# Square box around the face, computed from the landmarks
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


# Eye Aspect Ratio: eye height divided by eye width (small value = closed eye)
def eye_ratio(points, eye):
    p1, p2, p3, p4, p5, p6 = eye
    return (distance(points, p2, p6) + distance(points, p3, p5)) / (2 * distance(points, p1, p4) + 1e-6)


def ear(points):
    return (eye_ratio(points, RIGHT_EYE) + eye_ratio(points, LEFT_EYE)) / 2


# Mouth Aspect Ratio: mouth opening divided by mouth width (large value = yawn)
def mar(points):
    vertical = sum(distance(points, a, b) for a, b in ((81, 178), (13, 14), (311, 402)))
    return vertical / (3 * distance(points, 78, 308) + 1e-6)


# Cuts a padded box around some landmarks and builds their Convex Hull in the box coordinates
def region(frame, points, indices, padding=0.35):
    selected = points[list(indices)]
    low, high = selected.min(axis=0), selected.max(axis=0)
    pad = (high[0] - low[0]) * padding
    height, width = frame.shape[:2]
    x1, y1 = np.clip(low - pad, 0, (width, height)).astype(int)
    x2, y2 = np.clip(high + pad, 0, (width, height)).astype(int)
    hull = cv2.convexHull((selected - (x1, y1)).astype(np.int32))
    return frame[y1:y2, x1:x2], hull


# Reflections on glasses are almost white and unsaturated, so a high-value, low-saturation range finds them
def glare_mask(roi):
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (0, 0, 240), (180, 40, 255))
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


# Fills small reflections around the eyes (inpainting) before the landmarks are detected
def remove_glare(frame, points):
    for indices in (RIGHT_EYE, LEFT_EYE):
        roi, _ = region(frame, points, indices)
        if roi.size:
            mask = glare_mask(roi)
            if 0.005 < cv2.countNonZero(mask) / mask.size < 0.3:
                roi[:] = cv2.inpaint(roi, mask, 3, cv2.INPAINT_TELEA)


# Eye region: CLAHE + Otsu threshold + morphology inside the convex hull, plus the glare ratio
def eye_analysis(frame, points, indices):
    roi, hull = region(frame, points, indices)
    if roi.size == 0:
        return None
    gray = CLAHE.apply(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, hull, 255)
    binary = cv2.morphologyEx(cv2.bitwise_and(binary, mask), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    covered = cv2.countNonZero(cv2.bitwise_and(glare_mask(roi), mask))
    glare = covered / max(cv2.countNonZero(mask), 1)
    return {"gray": gray, "binary": binary, "glare": glare}


# Freeman 8-direction chain code of a contour (shown in the debug view)
def chain_code(contour):
    directions = {(1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3,
                  (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7}
    path = contour[:, 0, :]
    steps = np.roll(path, -1, axis=0) - path
    return [directions[(int(x), int(y))] for x, y in steps if (int(x), int(y)) in directions]


# Mouth opening: threshold the dark cavity inside the inner-lip hull, clean it, and measure its contour area
def mouth_analysis(frame, points):
    roi, hull = region(frame, points, INNER_LIPS, 0.15)
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # The limit also depends on the local mean so that Otsu is not fooled in uniform regions
    limit = min(otsu, gray.mean() * 0.7)
    _, binary = cv2.threshold(gray, limit, 255, cv2.THRESH_BINARY_INV)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, hull, 255)
    binary = cv2.morphologyEx(cv2.bitwise_and(binary, mask), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    width = distance(points, 78, 308) + 1e-6
    opening = cv2.contourArea(contour) / width ** 2 if contour is not None else 0.0
    return {"gray": gray, "binary": binary, "contour": contour, "opening": float(opening)}
