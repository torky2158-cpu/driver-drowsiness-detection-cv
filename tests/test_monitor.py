"""Deterministic checks for the time rules, without camera or audio."""
import unittest

from driver_monitor.monitor import Monitor


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.monitor = Monitor(0.5)
        for t in range(5):
            self.assertEqual(self.sample(t), ("CALIBRATING", False))
        self.assertAlmostEqual(self.monitor.ear_limit, 0.225)

    def sample(self, t, ear=0.30, mar=0.1, area=0.01, visible=True):
        return self.monitor.update(t, ear, mar, area, visible)

    def test_blink_then_prolonged_closure(self):
        self.assertEqual(self.sample(5, 0.1), ("ALERT", False))
        self.assertEqual(self.sample(5.2), ("ALERT", False))
        self.sample(6, 0.1)
        for t in (6.5, 7):
            self.sample(t, 0.1)
        self.assertEqual(self.sample(7.49, 0.1), ("ALERT", False))
        self.assertEqual(self.sample(7.5, 0.1), ("DROWSY", True))
        self.assertEqual(self.sample(8), ("ALERT", False))

    def test_lost_face_and_glare_interrupt_closure(self):
        self.sample(5, 0.1)
        self.monitor.lost()
        self.assertEqual(self.sample(7, 0.1), ("ALERT", False))
        self.sample(8, 0.1, visible=False)
        self.assertEqual(self.sample(9, 0.1), ("ALERT", False))

    def test_yawn_requires_both_features(self):
        for t in (5, 7):
            self.assertEqual(self.sample(t, mar=0.8), ("ALERT", False))
        for t in (8, 10):
            self.assertEqual(self.sample(t, area=0.1), ("ALERT", False))

    def test_yawn_count_and_expiry(self):
        for count, start in enumerate((5, 10, 15), 1):
            for dt in (0, 1, 1.25, 2):
                state = self.sample(start + dt, mar=0.7, area=0.1)
            self.assertEqual(state, ("YAWNING", True))
            self.assertEqual(len(self.monitor.yawns), count)
            self.sample(start + 2.5)
        self.assertEqual(self.sample(18), ("FATIGUE", True))
        self.assertEqual(self.sample(127), ("ALERT", False))

    def test_perclos_needs_history(self):
        for i in range(80):
            self.assertEqual(self.sample(5 + i / 4, 0.1 if i % 12 < 4 else 0.3),
                             ("ALERT", False))
        self.assertEqual(self.sample(25), ("FATIGUE", True))
        self.assertEqual(self.sample(86), ("ALERT", False))

    def test_short_blinks_and_minimum_closure(self):
        for i in range(200):
            self.sample(5 + i / 10, 0.1 if i % 10 < 2 else 0.3)
        self.sample(25)
        self.assertEqual(self.monitor.perclos, 0)
        self.sample(25.1, 0.1)
        self.sample(25.4)
        self.assertAlmostEqual(self.monitor.perclos, 0.3 / 20.4)

    def test_unequal_sampling_and_hysteresis(self):
        for fps in (5, 15, 30):
            self.setUp()
            for i in range(5 * fps):
                self.sample(5 + i / fps, 0.1)
            for i in range(60):
                self.sample(10 + i / 4)
            self.assertEqual(self.sample(25), ("FATIGUE", True))
            self.assertAlmostEqual(self.monitor.perclos, 0.25)
            for i in range(1, 20):
                self.assertEqual(self.sample(25 + i / 4)[0], "FATIGUE")
            self.assertEqual(self.sample(30), ("ALERT", False))

    def test_tracking_interruptions_do_not_count_as_valid_time(self):
        self.sample(5, 0.1)
        self.sample(5.2, 0.1)
        self.monitor.lost()
        self.sample(5.4, 0.1)
        self.sample(5.6, 0.1, visible=False)
        self.sample(5.8, 0.1)
        self.assertEqual(self.sample(30, 0.1), ("ALERT", False))
        self.assertAlmostEqual(self.monitor.valid_seconds, 0.2)
        self.assertEqual(self.monitor.perclos, 0)

    def test_window_clips_a_qualified_closure(self):
        for i in range(610):
            self.sample(5 + i / 10, 0.1 if i < 10 else 0.3)
        self.assertAlmostEqual(self.monitor.valid_seconds, 60)
        self.assertAlmostEqual(self.monitor.perclos, 0.1 / 60)
        self.sample(66)
        self.assertEqual(self.monitor.perclos, 0)

    def test_recalibration_clears_history(self):
        self.sample(5, 0.1)
        self.monitor.reset()
        self.assertFalse(self.monitor.history)
        self.assertEqual(self.sample(6), ("CALIBRATING", False))


if __name__ == "__main__":
    unittest.main()
