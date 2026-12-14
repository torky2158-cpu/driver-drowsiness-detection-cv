import unittest

import cv2
import numpy as np

from driver_monitor.preprocessing import NightMode, enhance_night


class NightModeTests(unittest.TestCase):
    def test_short_fluctuation_and_sustained_changes(self):
        mode = NightMode()
        self.assertFalse(mode.update(95, 0))
        self.assertFalse(mode.update(40, 0.06))
        self.assertTrue(mode.update(40, 0.5))
        self.assertTrue(mode.update(95, 0.56))
        self.assertFalse(mode.update(95, 1.5))

    def test_extreme_darkness_is_immediate(self):
        mode = NightMode()
        mode.update(130, 0)
        self.assertTrue(mode.update(5, 0.03))

    def test_smoothing_is_time_based(self):
        levels = []
        for fps in (15, 30):
            mode = NightMode()
            mode.update(110, 0)
            for i in range(1, fps + 1):
                mode.update(50, i / fps)
            levels.append(mode.level)
        self.assertAlmostEqual(*levels)

    def test_noisy_shadow_and_edge(self):
        gray = np.random.default_rng(12).normal(45, 7, (120, 160)).astype(np.uint8)
        gray[:, 80:] = 165
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        result = enhance_night(frame, 45)
        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreater(result[:, :70].mean(), gray[:, :70].mean())
        self.assertLess(result[:, :70].std(), gray[:, :70].std())
        self.assertGreater(result[:, 80].mean() - result[:, 79].mean(), 60)
