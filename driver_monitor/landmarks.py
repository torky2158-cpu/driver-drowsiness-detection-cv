import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .config import LANDMARKER, LANDMARKER_URL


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
