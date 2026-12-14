import unittest

import cv2
import numpy as np

from driver_monitor.mouth import chain_code, segment_mouth


class MouthTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((80, 100), 180, np.uint8)
        self.hull = np.array([[10, 40], [50, 10], [90, 40], [50, 70]], np.int32)

    def test_closed_lips_with_two_dark_spots(self):
        self.gray[38:43, 22:27] = 10
        self.gray[38:43, 73:78] = 10
        binary, contour, area = segment_mouth(self.gray, self.hull, 80)
        self.assertIsNone(contour)
        self.assertEqual(area, 0)
        self.assertFalse(binary.any())

    def test_open_mouth_with_hole_and_detached_spot(self):
        cv2.ellipse(self.gray, (50, 40), (20, 14), 0, 0, 360, 15, -1)
        cv2.circle(self.gray, (50, 40), 5, 200, -1)
        self.gray[38:43, 20:25] = 5
        for scale in (1, 2):
            image = cv2.resize(self.gray, None, fx=scale, fy=scale)
            binary, contour, area = segment_mouth(image, self.hull * scale, 80 * scale)
            self.assertEqual(binary[40 * scale, 50 * scale], 255)
            self.assertEqual(binary[40 * scale, 22 * scale], 0)
            self.assertAlmostEqual(area, 0.137, delta=0.02)
            self.assertTrue(chain_code(contour))

    def test_dark_pixels_outside_lips(self):
        self.gray[:9] = 0
        binary, contour, area = segment_mouth(self.gray, self.hull, 80)
        self.assertFalse(binary.any())
        self.assertIsNone(contour)
        self.assertEqual(area, 0)
