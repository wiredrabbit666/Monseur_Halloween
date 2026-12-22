"""The eyes' side of the voice: starts the voice process, feeds it what the
camera sees, and reads back whether Dragon is talking.

Everything here is safe to call when the voice is off or has crashed; the
eyes never wait on it.
"""

import multiprocessing as mp
import queue
import time

from . import control
from .service import IDLE, LOADING, MISSING_MODELS


class VoiceLink:
    MAX_RESTARTS = 3

    def __init__(self, cfg, mode="on"):
        self.cfg = cfg
        ctx = mp.get_context("spawn")
        self._ctx = ctx
        self.level = ctx.Value("d", 0.0, lock=False)
        self._state = ctx.Value("i", IDLE, lock=False)
        self._presence = ctx.Queue(maxsize=8)
        self._proc = None
        self._restarts = 0
        self._next_check = self._next_send = 0.0
        control.write_mode(mode)
        if mode != "off":
            self._start()

    def _start(self):
        from .service import run
        self._state.value = LOADING  # the voice process sets IDLE once it is ready
        self._proc = self._ctx.Process(target=run, name="dragon-voice", daemon=True,
                                       args=(self.cfg, self._presence, self.level, self._state))
        self._proc.start()

    @property
    def alive(self):
        return self._proc is not None and self._proc.is_alive()

    @property
    def state(self):
        return self._state.value if self.alive else IDLE

    def update(self, point, now=None):
        """Call every frame with the main person (a FocusPoint) or None."""
        now = time.monotonic() if now is None else now
        if now >= self._next_send and self.alive:
            self._next_send = now + 0.2
            sample = (False, 0.0, 0.0) if point is None else (
                True, point.distance_m, point.approach_mps)
            try:
                self._presence.put_nowait(sample)
            except queue.Full:
                pass
        if now >= self._next_check:
            self._next_check = now + 1.0
            self._supervise()

    def _supervise(self):
        """Restart the voice when switched back on after `off` or a crash."""
        if self.alive or control.read_mode() == "off":
            return
        if self._proc is not None and self._proc.exitcode == MISSING_MODELS:
            return
        if self._proc is not None and self._proc.exitcode not in (0, None):
            self._restarts += 1
            if self._restarts > self.MAX_RESTARTS:
                if self._restarts == self.MAX_RESTARTS + 1:
                    print("[dragon] voice keeps crashing; leaving it off (eyes carry on)")
                return
        self.level.value = 0.0
        self._start()

    def toggle_mute(self):
        mode = control.read_mode()
        control.write_mode("on" if mode == "mute" else "mute")

    def close(self):
        if self._proc is not None and self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2.0)
