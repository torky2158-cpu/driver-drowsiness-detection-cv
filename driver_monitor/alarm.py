"""Generate and play the local alarm tone."""
import math
import struct
import sys
import wave

from .config import OUTPUT


class Alarm:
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
