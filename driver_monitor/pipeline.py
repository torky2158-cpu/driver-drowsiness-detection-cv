"""Coordinate video capture, frame analysis and feedback."""
import sys
import time

import cv2

from . import config, display
from .alarm import Alarm
from .classifier import load_classifier
from .eyes import ear as eye_ratio, eye_analysis
from .geometry import LEFT_EYE, RIGHT_EYE, crop_face, face_box
from .landmarks import FaceMesh
from .monitor import Monitor
from .mouth import mar as mouth_ratio, mouth_analysis
from .preprocessing import NightMode, brightness, enhance_night, remove_glare


def run(args):
    mar_limit = config.load_mar_limit()
    classifier = load_classifier() if args.cnn else None

    if args.video:
        capture = cv2.VideoCapture(args.video)
    else:
        capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not capture.isOpened():
        raise SystemExit("Could not open the camera or video")

    mesh, monitor, alarm = FaceMesh(video=True), Monitor(mar_limit), Alarm()
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30
    start = previous = time.monotonic()
    index, stamp, fps, box, debug = 0, -1, 0.0, None, False
    lighting = NightMode()
    last_points = None

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            now = index / source_fps if args.video else time.monotonic() - start
            index += 1
            raw = frame.copy() if debug else None
            light = brightness(frame, box)
            night = lighting.update(light, now)
            if night:
                frame = enhance_night(frame, lighting.level)
            if last_points is not None:
                remove_glare(frame, last_points)
            stamp = max(int(now * 1000), stamp + 1)
            points = last_points = mesh.detect(frame, stamp)

            eyes = mouth = None
            if points is not None:
                eyes = [eye_analysis(frame, points, e) for e in (RIGHT_EYE, LEFT_EYE)]
                mouth = mouth_analysis(frame, points)

            alarming, lines, probability = False, [], None
            if light < config.MIN_LIGHT or points is None or mouth is None or None in eyes:
                monitor.lost()
                box = None
                state = "LOW LIGHT" if night else "NO FACE"
            else:
                box = face_box(points, frame.shape)
                visible = min(e["glare"] for e in eyes) < config.GLARE_LIMIT
                ear, mar = eye_ratio(points), mouth_ratio(points)
                state, alarming = monitor.update(now, ear, mar, mouth["opening"], visible)
                if classifier:
                    crop = crop_face(frame, points)
                    probability = None if crop is None else classifier(crop)
                lines = display.annotate(
                    frame, points, box, state, debug, ear, mar, mouth, monitor, probability, visible
                )
            alarm.set(alarming)

            current = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(current - previous, 1e-6)
            previous = current
            display.show(frame, args.video, state, night, lines, fps, raw, points, mouth, eyes,
                         monitor, light)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                monitor.reset()
            if key == ord("d"):
                debug = not debug
                if not debug:
                    if cv2.getWindowProperty("CV steps", cv2.WND_PROP_VISIBLE) > 0:
                        cv2.destroyWindow("CV steps")
    finally:
        alarm.set(False)
        capture.release()
        cv2.destroyAllWindows()
