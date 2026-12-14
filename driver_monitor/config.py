"""Project paths and detection settings."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LANDMARKER = ROOT / "models" / "face_landmarker.task"
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
OUTPUT = ROOT / "outputs"
CALIBRATION_SECONDS = 4
CLOSURE_SECONDS = 1.5
YAWN_SECONDS = 1.2
YAWN_WINDOW = 120
YAWN_COUNT = 3
PERCLOS_WINDOW = 60
MIN_HISTORY = 20
PERCLOS_LIMIT = 0.25
PERCLOS_EXIT = 0.20
MIN_CLOSED_SECONDS = 0.30
MAX_TRACKING_GAP = 0.50
MIN_OPENING = 0.02
GLARE_LIMIT = 0.3
NIGHT_ENTER = 70
NIGHT_EXIT = 85
MIN_LIGHT = 12


def load_mar_limit():
    thresholds = OUTPUT / "thresholds.json"
    mar_limit = 0.5
    if thresholds.exists():
        mar_limit = min(max(json.loads(thresholds.read_text(encoding="utf-8"))["mar"], 0.45), 0.7)
    return mar_limit
