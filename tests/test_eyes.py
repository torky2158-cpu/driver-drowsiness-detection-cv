import unittest

import cv2
import numpy as np

from driver_monitor.eyes import segment_eye


class EyeSegmentationTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((30, 60), 190, np.uint8)
        self.mask = np.zeros_like(self.gray)
        self.mask[6:24, 5:55] = 255

    def test_side_gaze_keeps_large_region_discards_smaller_blobs(self):
        cv2.circle(self.gray, (43, 15), 6, 25, -1)
        cv2.circle(self.gray, (15, 15), 3, 25, -1)
        self.gray[10, 28] = 0
        self.gray[:4] = 0
        binary = segment_eye(self.gray, self.mask)
        self.assertEqual(binary[15, 43], 255)
        self.assertFalse(binary[:, :30].any())
        self.assertFalse(binary[self.mask == 0].any())

    def test_thin_closed_lid(self):
        self.mask[:] = 0
        self.mask[15, 5:55] = 255
        self.gray[15, 10:40] = 15
        self.assertFalse(segment_eye(self.gray, self.mask).any())

    def test_uniform_or_empty_region(self):
        self.assertFalse(segment_eye(self.gray, self.mask).any())
        self.mask[:] = 0
        self.assertFalse(segment_eye(self.gray, self.mask).any())
