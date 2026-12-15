import sys

sys.dont_write_bytecode = True

import argparse
from collections import deque

import cv2
import numpy as np
import torch
from PIL import Image

import main
import vision as cv
from train import CHECKPOINT, build_model, build_transform


class CnnExtension:
    # Adds the trained CNN to the Computer Vision pipeline.
    # The CNN score is calibrated per driver during the same 4 seconds used for the EAR calibration,
    # so a normal posture (for example looking down at a laptop) is not mistaken for drowsiness.
    def __init__(self, checkpoint, threshold, stride):
        torch.set_num_threads(4)
        self.model = build_model(False)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.eval()
        self.transform = build_transform()
        self.threshold = threshold
        self.stride = stride
        self.reset()

    def reset(self):
        self.baseline_samples, self.baseline = [], None
        self.window = deque()
        self.probability = 0.0
        self.frames = 0

    def lost(self):
        self.window.clear()

    def predict(self, crop):
        image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            return torch.sigmoid(self.model(self.transform(image).unsqueeze(0))).item()

    def update(self, now, frame, points, state, alarming):
        # The CNN runs every few frames to save time
        self.frames += 1
        if self.frames % self.stride == 1 or self.stride == 1:
            crop = cv.crop_face(frame, points)
            if crop is not None:
                self.probability = self.predict(crop)

        if state == "CALIBRATING":
            self.baseline_samples.append(self.probability)
            return state, alarming, ["CNN calibrating"]
        if self.baseline is None:
            self.baseline = min(float(np.median(self.baseline_samples)) if self.baseline_samples else 0.0, 0.9)

        # Score above the driver's own baseline, rescaled to 0..1
        adjusted = min(max((self.probability - self.baseline) / (1 - self.baseline), 0.0), 1.0)
        self.window.append((now, adjusted))
        while now - self.window[0][0] > 3:
            self.window.popleft()
        average = float(np.mean([p for _, p in self.window]))

        # The CNN raises DROWSY on its own only after 2 seconds of a high average score
        if now - self.window[0][0] >= 2 and average >= self.threshold:
            state, alarming = "DROWSY", True
        return state, alarming, [f"CNN raw {self.probability:.0%}  base {self.baseline:.0%}  adjusted {average:.0%}"]


def parse():
    parser = argparse.ArgumentParser()
    main.add_arguments(parser)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--cnn-threshold", type=float, default=0.6)
    parser.add_argument("--cnn-every", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse()
    main.run(args, CnnExtension(args.checkpoint, args.cnn_threshold, args.cnn_every))
