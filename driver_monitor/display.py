import cv2
import numpy as np

from . import config
from .geometry import INNER_LIPS, LEFT_EYE, RIGHT_EYE
from .debug_view import debug_view


COLORS = {"ALERT": (0, 200, 0), "CALIBRATING": (255, 200, 0), "YAWNING": (0, 200, 255),
          "FATIGUE": (0, 140, 255), "DROWSY": (0, 0, 255), "NO FACE": (160, 160, 160),
          "LOW LIGHT": (160, 160, 160)}


def write(frame, text, row, color=(255, 255, 255)):
    position = (12, 28 + row * 26)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def annotate(frame, points, box, state, debug, ear, mar, mouth, monitor, probability, visible):
    perclos = (f"{monitor.perclos:.0%}" if monitor.valid_seconds >= config.MIN_HISTORY
               else f"{int(monitor.valid_seconds)}/{config.MIN_HISTORY}s")
    lines = [f"EAR {ear:.2f}  MAR {mar:.2f}  Mouth area {mouth['opening']:.2f}",
             f"Closed {monitor.closed_for:.1f}s  PERCLOS {perclos}  Yawns {len(monitor.yawns)}"]
    if probability is not None:
        lines.append(f"CNN drowsy {probability:.0%}")
    if not visible:
        lines.append("GLARE: eyes not visible")
    if debug:
        for indices in (RIGHT_EYE, LEFT_EYE, INNER_LIPS):
            hull = cv2.convexHull(points[list(indices)].astype(np.int32))
            cv2.polylines(frame, [hull], True, (0, 255, 255), 1)
    cv2.rectangle(frame, box[:2], box[2:], COLORS[state], 2)
    return lines


def show(frame, video, state, night, lines, fps, raw, points, mouth, eyes, monitor, light):
    shown = frame if video else cv2.flip(frame, 1)
    write(shown, state + ("  [NIGHT MODE]" if night else ""), 0, COLORS[state])
    for row, text in enumerate(lines, 1):
        write(shown, text, row)
    write(shown, f"FPS {fps:.0f}  q quit  c calibrate  d debug", (shown.shape[0] - 40) // 26)
    cv2.imshow("Driver Monitor", shown)
    if raw is not None:
        cv2.imshow("CV steps", debug_view(raw, points, eyes, mouth, monitor, state, night, light))
