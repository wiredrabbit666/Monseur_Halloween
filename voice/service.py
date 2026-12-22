"""The voice process: reacts to people coming and going, listens, answers.

Runs apart from the eyes (see voice/link.py) so loading models or thinking
never stalls the animation, and so it can be shut off or crash without
taking the eyes with it.
"""

import logging
import queue
import random
import time
import traceback

from . import control
from .config import LOG_DIR
from .dragon import Dragon
from .persona import all_lines

IDLE, LISTENING, THINKING, SPEAKING, LOADING = range(5)
STATE_NAMES = ("idle", "listening", "thinking", "speaking", "loading")
MISSING_MODELS = 2  # exit code: not worth restarting

log = logging.getLogger("dragon")


def setup_logging(cfg):
    log.setLevel(logging.INFO)
    if log.handlers:
        return
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("[dragon] %(message)s"))
    log.addHandler(console)
    if cfg.log_transcripts:
        LOG_DIR.mkdir(exist_ok=True)
        f = logging.FileHandler(LOG_DIR / f"voice-{time.strftime('%Y-%m-%d')}.log", encoding="utf-8")
        f.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        log.addHandler(f)


class Presence:
    """Turns the eyes' view of the main person into events Dragon reacts to."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.present = False
        self.distance = None
        self.seen = self.lost = time.monotonic()
        self.flags = set()  # reactions already used on this visitor

    def update(self, sample, now):
        """sample: (present, distance_m, approach_mps) from the eyes. Returns
        the event names this update triggers."""
        here, distance, approach = sample
        events = []
        if here:
            if not self.present and now - self.seen > self.cfg.leave_after_s:
                self.flags.clear()
                events.append("greet")
            self.present, self.seen, self.distance = True, now, distance
            if distance < self.cfg.close_m and "close" not in self.flags:
                self.flags.add("close")
                events.append("close")
            if approach > self.cfg.rush_mps and distance < 2.5 and "rush" not in self.flags:
                self.flags.add("rush")
                events.append("rush")
        elif self.present and now - self.seen > self.cfg.leave_after_s:
            self.present, self.distance, self.lost = False, None, now
            events.append("leave")
        return events

    @property
    def near(self):
        return self.present and self.distance is not None and self.distance <= self.cfg.listen_max_m


def run(cfg, presence_q=None, level=None, state=None):
    """Entry point of the voice process. presence_q: (present, distance,
    approach) samples from the eyes, or None to act as if someone is always
    there; level / state: shared values the eyes read."""
    setup_logging(cfg)
    try:
        Voice(cfg, presence_q, level, state).loop()
    except FileNotFoundError as e:
        log.error("voice off: %s", e)
        control.write_status(mode=control.read_mode(), state="no models")
        raise SystemExit(MISSING_MODELS)
    except Exception:
        log.error("voice crashed, the eyes carry on:\n%s", traceback.format_exc())
        control.write_status(mode=control.read_mode(), state="crashed")
        raise SystemExit(1)


class Voice:
    def __init__(self, cfg, presence_q, level, state):
        from .ears import Ears
        from .mouth import Mouth

        self.cfg, self.presence_q, self.shared_state = cfg, presence_q, state
        self.mode = control.read_mode()
        self.set_state(LOADING)  # the eyes sleep until she is ready
        log.info("loading voice models...")
        t = time.monotonic()
        self.mouth = Mouth(cfg, level)
        self.mouth.prerender(all_lines())
        brain = None
        try:
            from .brain import Brain
            brain = Brain(cfg)
        except Exception as e:  # no LLM: carry on with scripted lines
            log.error("LLM unavailable, scripted lines only: %s", e)
        self.dragon = Dragon(cfg, brain)
        self.presence = Presence(cfg)
        self.heard = queue.Queue()
        self.quiet_until = 0.0
        self.thinking = False
        self.last_reaction = 0.0
        self.engaged = False  # she has spoken to the current visitor: only then say goodbye
        self.next_idle = time.monotonic() + random.uniform(*cfg.idle_chatter_s)
        self.ears = Ears(cfg, self.heard, self.can_listen, self.on_speech)
        self.ears.start()
        log.info("ready in %.0f s, mode %s", time.monotonic() - t, self.mode)
        self.set_state(IDLE)

    def set_state(self, s, **extra):
        if self.shared_state is not None:
            self.shared_state.value = s
        control.write_status(mode=self.mode, state=STATE_NAMES[s], **extra)

    def can_listen(self):
        if self.mode not in ("on", "scripted") or self.thinking or self.mouth.speaking:
            return False
        if time.monotonic() < self.quiet_until:
            return False
        return self.presence_q is None or not self.cfg.listen_needs_person or self.presence.near

    def on_speech(self, talking):
        if not self.thinking and not self.mouth.speaking:
            self.set_state(LISTENING if talking else IDLE)

    def check_mode(self):
        """Re-reads the control file; True while the voice should keep running."""
        mode = control.read_mode()
        if mode != self.mode:
            log.info("mode %s -> %s", self.mode, mode)
            self.mode = mode
            if mode in ("mute", "off"):
                self.mouth.stop()
            self.set_state(IDLE)
        return mode != "off"

    def say(self, text, why):
        if not text or self.mode not in ("on", "scripted"):
            return
        log.info("said (%s): %s", why, text)
        self.engaged = why not in ("leave", "idle")
        self.set_state(SPEAKING, said=text)
        self.mouth.say(text)

    def loop(self):
        while self.check_mode():
            now = time.monotonic()
            if self.mouth.speaking:
                self.quiet_until = now + self.cfg.echo_tail_s  # don't hear herself
            elif self.shared_state is not None and self.shared_state.value == SPEAKING:
                self.set_state(IDLE)

            for event in self.presence_events(now):
                if event == "greet":
                    self.dragon.new_visitor()
                self.react(event, now)

            try:
                text = self.heard.get_nowait()
            except queue.Empty:
                text = None
            if text is not None and self.mode in ("on", "scripted"):
                self.answer(text)
            elif not self.presence.present and now > self.next_idle:
                self.next_idle = now + random.uniform(*self.cfg.idle_chatter_s)
                self.react("idle", now)
            time.sleep(0.05)

        log.info("voice off")
        self.mouth.stop()
        self.ears.running = False
        control.write_status(mode="off", state="stopped")

    def presence_events(self, now):
        if self.presence_q is None:
            return []
        sample = None
        try:
            while True:
                sample = self.presence_q.get_nowait()
        except queue.Empty:
            pass
        return self.presence.update(sample, now) if sample is not None else []

    def react(self, event, now):
        # an answer in progress beats a reaction, and reactions don't pile up
        if self.mouth.speaking:
            return
        if event == "leave" and not self.engaged:
            return  # the camera lost and found them again: no goodbye for a hello she never said
        if event != "leave" and now - self.last_reaction < self.cfg.reaction_cooldown_s:
            return
        self.last_reaction = now
        self.say(self.dragon.line(event), event)

    def answer(self, text):
        log.info("heard: %s", text)
        self.thinking = True
        self.set_state(THINKING, heard=text)
        mode = self.mode
        filler_started = False
        try:
            def should_stop():
                return control.read_mode() != mode

            if mode == "on" and self.dragon.brain is not None:
                # a quick "hmm" covers the few seconds of thinking
                self.mouth.say(self.dragon.line("thinking"))
                filler_started = True
            reply = self.dragon.respond(text, mode, should_stop)
        finally:
            self.thinking = False
        detail = f" [{reply.reason}]" if reply.reason else ""
        timing = " ".join(f"{k} {v:.1f}s" for k, v in reply.timings.items())
        log.info("route %s%s %s", reply.route, detail, timing)
        if filler_started:
            while self.mouth.speaking and self.check_mode():
                time.sleep(0.02)
        if not self.check_mode():
            return
        self.say(reply.text, reply.route)
