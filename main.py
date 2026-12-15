import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
import struct
import time
import wave
from collections import deque

import cv2
import numpy as np

import vision as cv

OUTPUT = cv.ROOT / "outputs"
COLORS = {"ALERT": (0, 200, 0), "CALIBRATING": (255, 200, 0), "YAWNING": (0, 200, 255),
          "FATIGUE": (0, 140, 255), "DROWSY": (0, 0, 255), "NO FACE": (160, 160, 160),
          "LOW LIGHT": (160, 160, 160)}


class Alarm:
    # Non-blocking alarm: a looping tone played asynchronously with winsound
    def __init__(self):
        OUTPUT.mkdir(exist_ok=True)
        self.path = OUTPUT / "alarm.wav"
        self.playing = False
        samples = (int(28000 * math.sin(2 * math.pi * (1000 if (i // 5500) % 2 == 0 else 1500) * i / 22050))
                   for i in range(22050))
        with wave.open(str(self.path), "wb") as handle:
            handle.setparams((1, 2, 22050, 0, "NONE", "none"))
            handle.writeframes(b"".join(struct.pack("<h", s) for s in samples))

    def set(self, active):
        if active == self.playing:
            return
        self.playing = active
        if sys.platform == "win32":
            import winsound
            flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP
            winsound.PlaySound(str(self.path) if active else None, flags if active else 0)
        elif active:
            print("\a", end="", flush=True)


class Monitor:
    # Turns the per-frame measurements into a driver state using time-based rules
    def __init__(self, mar_limit):
        self.mar_limit = mar_limit
        self.reset()

    def reset(self):
        self.ear_limit, self.calibration, self.calibration_start = None, [], None
        self.history, self.yawns = deque(), deque()
        self.closed_since = self.yawn_since = None
        self.counted = self.fatigued = False
        self.alarm_until = 0.0
        self.perclos = self.closed_for = 0.0

    def lost(self):
        self.closed_since = self.yawn_since = None
        self.closed_for = 0.0

    def update(self, now, ear, mar, opening, eyes_visible):
        # First 4 seconds: learn this driver's open-eye EAR and derive a personal closing limit
        if self.ear_limit is None:
            if eyes_visible:
                if self.calibration_start is None:
                    self.calibration_start = now
                self.calibration.append(ear)
                if now - self.calibration_start >= 4:
                    self.ear_limit = min(max(float(np.percentile(self.calibration, 70)) * 0.75, 0.15), 0.27)
            return "CALIBRATING", False

        # Eye closure duration and PERCLOS (share of closed-eye frames in the last minute)
        closed = eyes_visible and ear < self.ear_limit
        self.closed_since = (now if self.closed_since is None else self.closed_since) if closed else None
        self.closed_for = now - self.closed_since if closed else 0.0
        if eyes_visible:
            self.history.append((now, closed))
        while self.history and now - self.history[0][0] > 60:
            self.history.popleft()
        self.perclos = sum(c for _, c in self.history) / max(len(self.history), 1)

        # A yawn is a wide, open mouth that stays open for at least 1.2 seconds
        yawning = False
        if mar > self.mar_limit and opening > 0.02:
            if self.yawn_since is None:
                self.yawn_since, self.counted = now, False
            yawning = now - self.yawn_since >= 1.2
            if yawning and not self.counted:
                self.counted = True
                self.yawns.append(now)
                self.alarm_until = now + 2
        else:
            self.yawn_since = None
        while self.yawns and now - self.yawns[0] > 120:
            self.yawns.popleft()

        # Fatigue: repeated yawns, or a high PERCLOS once enough history exists
        long_history = bool(self.history) and now - self.history[0][0] >= 20
        fatigued = len(self.yawns) >= 3 or (long_history and self.perclos >= 0.25)
        if fatigued and not self.fatigued:
            self.alarm_until = max(self.alarm_until, now + 3)
        self.fatigued = fatigued
        drowsy = self.closed_for >= 1.5
        state = "DROWSY" if drowsy else "YAWNING" if yawning else "FATIGUE" if fatigued else "ALERT"
        return state, drowsy or now < self.alarm_until


def write(frame, text, row, color=(255, 255, 255)):
    position = (12, 28 + row * 26)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def debug_view(eyes, mouth):
    # Shows the gray and thresholded images of both eyes and the mouth, plus the mouth chain code
    tiles = []
    for item in (*eyes, mouth):
        pair = [cv2.resize(item[key], (200, 100), interpolation=cv2.INTER_NEAREST) for key in ("gray", "binary")]
        tiles.append(np.hstack(pair))
    panel = cv2.cvtColor(np.vstack(tiles), cv2.COLOR_GRAY2BGR)
    board = np.zeros((70, panel.shape[1], 3), np.uint8)
    if mouth["contour"] is not None:
        codes = cv.chain_code(mouth["contour"])
        write(board, f"Chain code ({len(codes)} steps)", 0)
        write(board, "".join(map(str, codes[:34])), 1)
    return np.vstack([panel, board])


def add_arguments(parser):
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video")


def run(args, extra=None):
    # "extra" is an optional add-on (used by main_cnn.py) that can adjust the state and alarm
    thresholds = OUTPUT / "thresholds.json"
    mar_limit = 0.5
    if thresholds.exists():
        saved = json.loads(thresholds.read_text(encoding="utf-8"))
        mar_limit = min(max(saved.get("calibrated", saved).get("mar", 0.5), 0.45), 0.7)

    if args.video:
        capture = cv2.VideoCapture(args.video)
    else:
        capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not capture.isOpened():
        raise SystemExit("Could not open the camera or video")

    mesh, monitor, alarm = cv.FaceMesh(video=True), Monitor(mar_limit), Alarm()
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30
    start = previous = time.monotonic()
    index, stamp, fps, box, night, debug = 0, -1, 0.0, None, False, False
    last_points = None

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            now = index / source_fps if args.video else time.monotonic() - start
            index += 1

            # Night mode with hysteresis (on below 70, off above 85)
            light = cv.brightness(frame, box)
            night = light < (85 if night else 70)
            if night:
                frame = cv.enhance_night(frame)
            if last_points is not None:
                cv.remove_glare(frame, last_points)
            stamp = max(int(now * 1000), stamp + 1)
            points = last_points = mesh.detect(frame, stamp)

            eyes = mouth = None
            if points is not None:
                eyes = [cv.eye_analysis(frame, points, e) for e in (cv.RIGHT_EYE, cv.LEFT_EYE)]
                mouth = cv.mouth_analysis(frame, points)

            alarming, lines = False, []
            if light < 12 or points is None or mouth is None or None in eyes:
                monitor.lost()
                if extra:
                    extra.lost()
                box = None
                state = "LOW LIGHT" if night else "NO FACE"
            else:
                box = cv.face_box(points, frame.shape)
                visible = min(e["glare"] for e in eyes) < 0.3
                ear, mar = cv.ear(points), cv.mar(points)
                state, alarming = monitor.update(now, ear, mar, mouth["opening"], visible)
                lines = [f"EAR {ear:.2f}  MAR {mar:.2f}  Mouth area {mouth['opening']:.2f}",
                         f"Closed {monitor.closed_for:.1f}s  PERCLOS {monitor.perclos:.0%}  Yawns {len(monitor.yawns)}"]
                if extra:
                    state, alarming, notes = extra.update(now, frame, points, state, alarming)
                    lines += notes
                if not visible:
                    lines.append("GLARE: eyes not visible")
                if debug:
                    for indices in (cv.RIGHT_EYE, cv.LEFT_EYE, cv.INNER_LIPS):
                        hull = cv2.convexHull(points[list(indices)].astype(np.int32))
                        cv2.polylines(frame, [hull], True, (0, 255, 255), 1)
                cv2.rectangle(frame, box[:2], box[2:], COLORS[state], 2)
            alarm.set(alarming)

            current = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(current - previous, 1e-6)
            previous = current
            shown = frame if args.video else cv2.flip(frame, 1)
            write(shown, state + ("  [NIGHT MODE]" if night else ""), 0, COLORS[state])
            for row, text in enumerate(lines, 1):
                write(shown, text, row)
            write(shown, f"FPS {fps:.0f}  q quit  c calibrate  d debug", (shown.shape[0] - 40) // 26)
            cv2.imshow("Driver Monitor", shown)
            if debug and points is not None and mouth is not None and None not in eyes:
                cv2.imshow("CV steps", debug_view(eyes, mouth))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                monitor.reset()
                if extra:
                    extra.reset()
            if key == ord("d"):
                debug = not debug
                if not debug:
                    cv2.destroyAllWindows()
    finally:
        alarm.set(False)
        capture.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
