"""State and timing rules independent of camera and display."""
from collections import deque

import numpy as np

from . import config


class Monitor:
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
        self.valid_seconds = 0.0
        self.perclos_fatigued = False
        self.last_visible = None

    def lost(self):
        self.last_visible = None
        self.closed_since = self.yawn_since = None
        self.closed_for = 0.0

    def _update_perclos(self, now, closed, visible):
        """Integrate contiguous runs of the previous eye state over valid time."""
        previous = self.last_visible
        if previous is not None and not 0 <= now - previous <= config.MAX_TRACKING_GAP:
            self.closed_since = None
            previous = None

        if visible and previous is not None and now > previous:
            was_closed = self.closed_since is not None
            start = previous
            if self.history and self.history[-1][1:] == (previous, was_closed):
                start = self.history.pop()[0]
            self.history.append((start, now, was_closed))

        self.last_visible = now if visible else None
        if not closed:
            self.closed_since = None
        elif self.closed_since is None:
            self.closed_since = now
        self.closed_for = now - self.closed_since if closed else 0.0

        cutoff = now - config.PERCLOS_WINDOW
        while self.history and self.history[0][1] <= cutoff:
            self.history.popleft()

        valid = shut = 0.0
        for start, end, was_closed in self.history:
            overlap = end - max(start, cutoff)
            valid += overlap
            # Qualify the entire closure before clipping it to the window.
            if was_closed and end - start + 1e-9 >= config.MIN_CLOSED_SECONDS:
                shut += overlap
        self.valid_seconds = valid
        self.perclos = shut / valid if valid else 0.0
        if valid < config.MIN_HISTORY:
            self.perclos_fatigued = False
        elif self.perclos >= config.PERCLOS_LIMIT:
            self.perclos_fatigued = True
        elif self.perclos <= config.PERCLOS_EXIT:
            self.perclos_fatigued = False

    def update(self, now, ear, mar, opening, eyes_visible):
        if self.ear_limit is None:
            if eyes_visible:
                if self.calibration_start is None:
                    self.calibration_start = now
                self.calibration.append(ear)
                if now - self.calibration_start >= config.CALIBRATION_SECONDS:
                    self.ear_limit = min(max(float(np.percentile(self.calibration, 70)) * 0.75, 0.15), 0.27)
            return "CALIBRATING", False

        closed = eyes_visible and ear < self.ear_limit
        self._update_perclos(now, closed, eyes_visible)

        yawning = False
        if mar > self.mar_limit and opening > config.MIN_OPENING:
            if self.yawn_since is None:
                self.yawn_since, self.counted = now, False
            yawning = now - self.yawn_since >= config.YAWN_SECONDS
            if yawning and not self.counted:
                self.counted = True
                self.yawns.append(now)
                self.alarm_until = now + 2
        else:
            self.yawn_since = None
        while self.yawns and now - self.yawns[0] > config.YAWN_WINDOW:
            self.yawns.popleft()

        fatigued = len(self.yawns) >= config.YAWN_COUNT or self.perclos_fatigued
        if fatigued and not self.fatigued:
            self.alarm_until = max(self.alarm_until, now + 3)
        self.fatigued = fatigued
        drowsy = self.closed_for >= config.CLOSURE_SECONDS
        state = "DROWSY" if drowsy else "YAWNING" if yawning else "FATIGUE" if fatigued else "ALERT"
        return state, drowsy or now < self.alarm_until
