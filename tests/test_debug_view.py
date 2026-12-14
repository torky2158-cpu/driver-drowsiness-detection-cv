import unittest

import numpy as np

from driver_monitor.debug_view import debug_view
from driver_monitor.geometry import INNER_LIPS, LEFT_EYE, RIGHT_EYE
from driver_monitor.monitor import Monitor


class DebugTests(unittest.TestCase):
    def test_missing_tracking_requires_no_previous_images(self):
        for state in ("NO FACE", "LOW LIGHT"):
            panel = debug_view(None, None, None, None, Monitor(0.5), state, True, 5)
            self.assertEqual(panel.shape, (552, 622, 3))

    def test_calibration_with_mouth_contour_preserves_input(self):
        raw = np.full((100, 100, 3), 125, np.uint8)
        points = np.zeros((478, 2), np.float32)
        for ids, x, y in [(RIGHT_EYE, 25, 30), (LEFT_EYE, 75, 30), (INNER_LIPS, 50, 70)]:
            angles = np.linspace(0, 2 * np.pi, len(ids), endpoint=False)
            points[list(ids)] = np.column_stack((x + 10*np.cos(angles), y + 6*np.sin(angles)))
        gray = np.zeros((12, 20), np.uint8)
        item = dict(gray=gray, binary=gray, glare=0)
        contour = np.array([[[5, 5]], [[6, 5]], [[6, 6]], [[5, 6]]], np.int32)
        mouth = dict(item, contour=contour, opening=0.1)
        panel = debug_view(raw, points, [item, item], mouth, Monitor(0.5),
                           "CALIBRATING", False, 125)
        self.assertEqual(panel.shape, (552, 622, 3))
        self.assertTrue(np.all(raw == 125))
