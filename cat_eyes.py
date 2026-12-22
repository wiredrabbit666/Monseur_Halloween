"""Cat eyes that follow the most important person in front of the webcam.

Pupils narrow to a slit as the target's importance rises and open wide
when nobody is in focus; the eyes blink now and then and wander when idle.

Dragon, the voice behind the eyes, talks to visitors (see voice/). Switch
her off or on from any terminal with `python voice_ctl.py off|on|mute`.

Starts fullscreen. Keys: q quit, Esc leave fullscreen (quit when windowed),
f toggle fullscreen, v camera preview, m mirror gaze, n mute/unmute the voice.
"""

import argparse
import math
import random
import threading
import time

import cv2
import numpy as np

from focus import Camera, FocusConfig, FocusTracker
from focus.overlay import draw_points
from voice.config import VoiceConfig
from voice.link import VoiceLink
from voice.service import LOADING, SPEAKING, THINKING

WINDOW = "M. Halloween - D. Hanisko"
# FUR = (18, 16, 22) # dark purple grey background
FUR = (0, 0, 0) # black ground
RIM = (6, 6, 8)
SCLERA = (12, 10, 75)
PUPIL = (6, 6, 6)
CORNER = (8, 6, 34)  # shadowed corners of the eye where the eyeball ends
# IRIS_STOPS: radial iris colors (BGR): yellow around the pupil, green, red, dark rim
# Each entry is a distance from the center (0 is the middle, 1 is the rim) and a color. 
# Note that colors are written blue, green, red, not the usual red, green, blue.
# To make the green and yellow cover more or less of the iris,
# move the distances of the green (0.50) and red (0.72) entrie
IRIS_STOPS = [
    (0.00, (30, 215, 245)),
    (0.30, (35, 205, 200)),
    (0.50, (45, 175, 70)),
    (0.72, (30, 60, 200)),
    (0.92, (20, 20, 170)),
    (1.00, (10, 8, 50)),
]
BLINK_S = 0.18
# iris travel at full gaze, as a fraction of the eye's half-axes; at 1.0 the
# pupil sits on the rim, so ~0.8 puts it right at the edge of the eye
GAZE_RANGE = (0.90, 0.85)
# how far the upper eyelid follows the iris vertically: 0 = lid stays put,
# 1 = lid moves exactly as far as the iris; e.g. 0.5 lowers the lid by half
# of the iris' downward travel (looking up just shows the full eye)
UPPER_LID_FOLLOW = 0.8
# eye opening: lids meet in pointed corners at EYE_WIDTH * rx from the center;
# LID_CURVE < 1 makes the lids fuller, > 1 more pointed
EYE_WIDTH = 1.08
LID_CURVE = 0.8
# open lids' distance above / below center as fractions of ry
EYE_HEIGHT = (0.8, 0.8)
# eyeball half-axes as fractions of (rx, ry); narrower than the opening so a
# dark triangle shows at each corner
EYEBALL = (0.84, 1.05)
# iris radius as a fraction of ry; the pupil slit scales with it
IRIS_SIZE = 1
# pupil half-axes (x, y) relative to the iris radius; x multiplies the slit
# width, which narrows from 0.45 to ~0.08 as focus rises
PUPIL_SIZE = (.9, 0.68)
# pupil outline, pointed at top and bottom: 1 = lens with straight-ish tapering
# sides; < 1 bulges near the tips (gothic arch), > 1 pinches them (spindle)
PUPIL_CURVE = 1.0
# the iris streaks converge on the pupil's outline, so the iris is pre-rendered
# for each pupil width in steps of this fraction of the iris radius
IRIS_STREAK_STEP = 0.01
# Dragon's voice shows in the iris (see VoiceGlow): it dims to THINK_DIM of
# its brightness while she thinks, and while she talks her loudness ripples
# out from the pupil to the rim in RIPPLE_S, brightening by up to SPEAK_GLOW.
# VOICE_LAG_S holds the glow back to line up with the speaker's delay.
THINK_DIM = 0.55
SPEAK_GLOW = 0.9
RIPPLE_S = 0.35
VOICE_LAG_S = 0.1
GLOW_RINGS = 48  # radial steps of the ripple
# asleep (while the voice loads): the lids drift between SLEEP_LID[0] and
# SLEEP_LID[1] of fully open and back every SLEEP_BREATH_S; the eyes follow
# with SLEEP_GAZE_S lag, blink SLEEP_BLINK times slower, and lose most of
# their tilt (SLEEP_TILT), which would make nearly closed eyes look angry.
# LID_S is how quickly lids and tilt settle when she falls asleep or wakes.
SLEEP_LID = (0.01, 0.12)
SLEEP_BREATH_S = 8.0
SLEEP_GAZE_S = 1.5
SLEEP_BLINK = 5.0
SLEEP_TILT = 0.2
LID_S = 0.6
SHIFT = 4  # sub-pixel bits for cv2 drawing, keeps slow gaze motion smooth
ONE = 1 << SHIFT


def smooth(current, target, dt, tau):
    """Exponential approach toward target with time constant tau."""
    return current + (target - current) * (1 - math.exp(-dt / tau))


def streak_angle(xx, yy, r, pw, ph):
    """Angle in [0, 1) around the iris of the streak through each pixel. The
    streak at angle a runs straight from the rim point at a to the pupil outline
    point at height fraction t = a / 90 deg, with the pupil's half-width pw and
    half-height ph; equal arcs of the rim map to equal heights of the pupil."""
    ax = np.abs(xx)
    lo, hi = np.full(xx.shape, -math.pi / 2), np.full(xx.shape, math.pi / 2)
    for _ in range(22):  # bisect on a; height along a streak grows with a
        a = (lo + hi) / 2
        t = a * (2 / math.pi)
        w = pw * (1 - t * t) ** PUPIL_CURVE
        s = (ax - w) / np.maximum(r * np.cos(a) - w, 1e-6)
        above = ph * t + s * (r * np.sin(a) - ph * t) > yy
        hi = np.where(above, a, hi)
        lo = np.where(above, lo, a)
    a = (lo + hi) / 2
    a = np.where(xx < 0, math.pi - a, a)
    return (a + math.pi / 2) / (2 * math.pi)


def make_iris(r, pw, ph, seed=7):
    """Pre-render the iris: radial gradient with fine streaks that converge on
    the pupil outline (see streak_angle)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    rho = np.hypot(xx, yy) / r
    stops = [s for s, _ in IRIS_STOPS]
    img = np.stack(
        [np.interp(rho, stops, [c[ch] for _, c in IRIS_STOPS]) for ch in range(3)], axis=-1
    )
    theta = streak_angle(xx, yy, r, pw, ph)
    noise = rng.uniform(0.82, 1.12, 240)
    streaks = np.interp(theta * len(noise), np.arange(len(noise) + 1), np.append(noise, noise[0]))
    img *= streaks[..., None]
    alpha = np.clip(r - rho * r + 0.5, 0, 1)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8), alpha.astype(np.float32)


def blend(dst, src, alpha, cx, cy):
    """Alpha-blend src (centered at cx, cy) into the uint8 image dst, clipped to bounds."""
    h, w = src.shape[:2]
    x0, y0 = int(round(cx)) - w // 2, int(round(cy)) - h // 2
    dx0, dy0 = max(x0, 0), max(y0, 0)
    dx1, dy1 = min(x0 + w, dst.shape[1]), min(y0 + h, dst.shape[0])
    if dx1 <= dx0 or dy1 <= dy0:
        return
    s = src[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0]
    a = alpha[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0]
    roi = dst[dy0:dy1, dx0:dx1].astype(np.float32)
    dst[dy0:dy1, dx0:dx1] = (roi * (1 - a) + s * a).astype(np.uint8)


class VoiceGlow:
    """Turns Dragon's state and voice loudness into an iris brightness for
    each ring from the pupil (0) to the rim (GLOW_RINGS - 1). Each frame's
    loudness starts at the pupil and moves outward, so the iris shows the
    shape of her voice as waves; a single multiply per iris pixel."""

    def __init__(self):
        self.dim = 1.0
        self.env = 0.0
        self.times, self.levels = [], []
        # how long ago each ring's sound left the pupil: oldest at the rim
        self._delays = VOICE_LAG_S + np.linspace(0, RIPPLE_S, GLOW_RINGS)

    def update(self, thinking, level, now, dt):
        """Returns the brightness per ring, or None when the iris is plain."""
        self.dim = smooth(self.dim, THINK_DIM if thinking else 1.0, dt, 0.25)
        # rise with each syllable, fall a little slower so waves read as bands
        self.env = level if level > self.env else smooth(self.env, level, dt, 0.03)
        self.times.append(now)
        self.levels.append(self.env)
        cutoff = now - VOICE_LAG_S - RIPPLE_S - 0.1
        while self.times[0] < cutoff:
            del self.times[0], self.levels[0]
        if abs(self.dim - 1) < 0.01 and max(self.levels) < 0.01:
            return None
        wave = np.interp(now - self._delays, self.times, self.levels, left=0.0)
        return (self.dim * (1 + SPEAK_GLOW * wave)).astype(np.float32)


class EyeState:
    """How the eyes behave in one of Dragon's states. To add a state,
    subclass this, override what differs, and choose it in pick_state."""
    name = "awake"
    blink_s = BLINK_S  # how long one blink takes
    blink_gap_s = (2.5, 7.0)  # random wait between blinks
    gaze_s = 0.07  # how quickly the eyes catch up with what they look at
    tilt = 1.0  # fraction of the eyes' slant

    def lid(self, now):
        """How far the lids open between blinks: 0 closed, 1 fully open."""
        return 1.0

    def look(self, target, pupil, voice):
        """Where the eyes look and how wide the pupils are, given where they
        would look and how wide they would be when following the visitor."""
        return target, pupil


class Awake(EyeState):
    def look(self, target, pupil, voice):
        if voice.state == THINKING:
            # glances up and to the side while she thinks of an answer
            return np.array([0.45, -0.6]), 0.4
        if voice.state == SPEAKING:
            # pupils open a little with her voice
            return target, min(0.45, pupil + 0.12 * voice.level.value)
        return target, pupil


class Asleep(EyeState):
    """Waiting for the voice to load: drowsy lids that slowly open a little
    and sink again, slow blinks, and eyes that drift after the visitor."""
    name = "asleep"
    blink_s = BLINK_S * SLEEP_BLINK
    gaze_s = SLEEP_GAZE_S
    tilt = SLEEP_TILT

    def lid(self, now):
        lo, hi = SLEEP_LID
        return lo + (hi - lo) * (1 - math.cos(2 * math.pi * now / SLEEP_BREATH_S)) / 2

    def look(self, target, pupil, voice):
        return target, 0.45  # relaxed, wide pupils


AWAKE, ASLEEP = Awake(), Asleep()


def pick_state(voice):
    """Dragon's state for the eyes. With the voice off or crashed she stays
    awake: only a voice that is on its way makes her wait asleep."""
    return ASLEEP if voice.state == LOADING else AWAKE


def fp(x, y):
    return int(round(x * ONE)), int(round(y * ONE))


class CatEyes:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.rx = int(width * 0.16)
        self.ry = int(self.rx * 0.82)
        self.iris_r = int(self.ry * IRIS_SIZE)
        self.pad = 12
        self.eyes = [((int(width * 0.3), int(height * 0.5)), 12),
                     ((int(width * 0.7), int(height * 0.5)), -12)]
        self._irises = {}
        yy, xx = np.mgrid[-self.iris_r:self.iris_r + 1, -self.iris_r:self.iris_r + 1]
        rho = np.minimum(np.hypot(xx, yy) / self.iris_r, 1)
        self._ring = np.round(rho * (GLOW_RINGS - 1)).astype(np.intp)  # VoiceGlow ring per pixel
        # pre-render the slit's full range (0.08..0.45, see main) so pupil
        # changes don't stutter; ~40 ms per width
        for pupil in np.arange(0.08, 0.455, IRIS_STREAK_STEP):
            self._iris(max(2.0, self.iris_r * pupil * PUPIL_SIZE[0]))

    def _iris(self, pw):
        """Iris image whose streaks fit a pupil of half-width pw, cached."""
        r = self.iris_r
        step = r * IRIS_STREAK_STEP
        key = round(pw / step)
        if key not in self._irises:
            self._irises[key] = make_iris(r, key * step, r * PUPIL_SIZE[1])
        return self._irises[key]

    def render(self, gaze, pupil, openness, glow=None, slant=1.0):
        """gaze: (x, y) in [-1, 1]; pupil: slit half-width as a fraction of
        the iris radius; openness: 1 open, 0 closed; glow: iris brightness
        per ring from VoiceGlow, or None; slant: fraction of the eyes' tilt."""
        canvas = np.full((self.h, self.w, 3), FUR, np.uint8)
        pw = max(2.0, self.iris_r * pupil * PUPIL_SIZE[0])
        iris, alpha = self._iris(pw)
        if glow is not None:  # both eyes share one lit iris
            iris = np.minimum(iris * glow[self._ring][..., None], 255)
        for center, tilt in self.eyes:
            self._eye(canvas, center, tilt * slant, gaze, pw, iris, alpha, openness)
        return canvas

    def _lids(self, c, tilt, upper, lower):
        """Upper and lower lid curves as fixed-point polylines (corner to corner);
        upper/lower are the lids' signed offsets from c at the middle of the eye."""
        t = np.linspace(-1, 1, 61)
        prof = (1 - t * t) ** LID_CURVE
        x = t * self.rx * EYE_WIDTH
        a = math.radians(tilt)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        curves = []
        for off in (upper, lower):
            pts = np.stack([x, off * prof], 1) @ rot.T + c
            curves.append(np.round(pts * ONE).astype(np.int32))
        return curves

    def _eye(self, canvas, center, tilt, gaze, pw, iris, alpha, openness):
        rx, ry, r = self.rx, self.ry, self.iris_r
        half = int(rx * EYE_WIDTH) + self.pad
        size = 2 * half
        c = (half, half)

        layer = np.full((size, size, 3), SCLERA, np.uint8)
        ix, iy = c[0] + gaze[0] * rx * GAZE_RANGE[0], c[1] + gaze[1] * ry * GAZE_RANGE[1]
        blend(layer, iris, alpha, ix, iy)
        t = np.linspace(-1, 1, 61)
        side = pw * (1 - t * t) ** PUPIL_CURVE
        outline = np.concatenate([np.stack([ix + side, iy + t * r * PUPIL_SIZE[1]], 1),
                                  np.stack([ix - side, iy + t * r * PUPIL_SIZE[1]], 1)[::-1]])
        cv2.fillPoly(layer, [np.round(outline * ONE).astype(np.int32)], PUPIL, cv2.LINE_AA, SHIFT)
        # the eyeball ends short of the lid corners, leaving dark triangles
        ball = np.zeros((size, size), np.uint8)
        cv2.ellipse(ball, c, (int(rx * EYEBALL[0]), int(ry * EYEBALL[1])), tilt, 0, 360, 255, -1,
                    cv2.LINE_AA)
        b = (ball.astype(np.float32) / 255)[..., None]
        layer = layer * b + np.array(CORNER, np.float32) * (1 - b)

        # lids meet 0.3*ry below center when closed; the upper lid droops with
        # a downward gaze, scaled by openness so a blink still closes there
        lid_follow = UPPER_LID_FOLLOW * max(iy - c[1], 0.0) * openness
        upper = (0.3 - (0.3 + EYE_HEIGHT[0]) * openness) * ry + lid_follow
        lower = (0.3 + (EYE_HEIGHT[1] - 0.3) * openness) * ry
        up, low = self._lids(c, tilt, upper, lower)
        mask = np.zeros((size, size), np.uint8)
        cv2.fillPoly(mask, [np.concatenate([up, low[::-1]])], 255, cv2.LINE_AA, SHIFT)

        x0, y0 = center[0] - half, center[1] - half
        roi = canvas[y0:y0 + size, x0:x0 + size].astype(np.float32)
        a = (mask.astype(np.float32) / 255)[..., None]
        canvas[y0:y0 + size, x0:x0 + size] = (roi * (1 - a) + layer * a).astype(np.uint8)
        offset = np.array([x0, y0], np.int32) * ONE
        cv2.polylines(canvas, [up + offset, low + offset], False, RIM, max(3, rx // 25),
                      cv2.LINE_AA, SHIFT)


class FocusWorker(threading.Thread):
    """Runs detection on its own thread so the eyes animate at full frame rate."""

    def __init__(self, camera, tracker):
        super().__init__(daemon=True)
        self.camera, self.tracker = camera, tracker
        self._lock = threading.Lock()
        self._state = ([], None, None)
        self.running = True

    def run(self):
        seq = 0
        while self.running:
            try:
                seq, t, frame = self.camera.read(seq)
            except TimeoutError:
                continue
            points = self.tracker.process(frame, t)
            with self._lock:
                self._state = (points, self.tracker.primary, frame)

    def snapshot(self):
        with self._lock:
            return self._state


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--model", default="yolo26n-pose.pt")
    # CPU by default: CUDA on the dGPU blacks out the KVM monitor attached to it
    p.add_argument("--device", default="cpu", type=lambda s: "0" if s.lower() == "gpu" else s.lower(),
                   help='"cpu" (default), "gpu" for the first NVIDIA GPU, or a CUDA index such as "1"')
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--vgain", type=float, default=0.8, help="vertical gaze gain")
    p.add_argument("--no-mirror", action="store_true",
                   help="don't flip horizontally (eyes look toward the person by default)")
    p.add_argument("--windowed", action="store_true", help="start in a window, not fullscreen")
    p.add_argument("--voice", choices=["on", "scripted", "mute", "off"], default="on",
                   help="Dragon's voice: on (default), scripted (no LLM), mute, or off")
    p.add_argument("--mic", help="microphone index or part of its name (default: system default)")
    p.add_argument("--speaker", help="speaker index or part of its name (default: system default)")
    return p.parse_args()


def dark_title_bar(title):
    """Make a Windows title bar dark instead of white; no-op elsewhere."""
    try:
        import ctypes
        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        on = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE, and its pre-20H1 id
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, attr, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                break
    except (AttributeError, OSError):
        pass


def set_fullscreen(on):
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def pick_device(device):
    """Fall back to the CPU when the requested CUDA GPU isn't usable."""
    if device == "cpu":
        return device
    import torch
    if device.isdigit() and int(device) < torch.cuda.device_count():
        return device
    print(f'GPU "{device}" not available (no NVIDIA GPU or CPU-only PyTorch); running on CPU')
    return "cpu"


def main():
    args = parse_args()
    args.device = pick_device(args.device)
    cfg = FocusConfig(model=args.model, device=args.device, alpha=args.alpha, beta=args.beta)
    camera = Camera(args.camera)
    worker = FocusWorker(camera, FocusTracker(cfg))
    worker.start()
    eyes = CatEyes(args.width, args.height)
    voice = VoiceLink(VoiceConfig(mic=args.mic, speaker=args.speaker), args.voice)
    glow = VoiceGlow()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    dark_title_bar(WINDOW)
    cv2.resizeWindow(WINDOW, args.width, args.height)

    mirror, show_cam, fullscreen = not args.no_mirror, False, not args.windowed
    set_fullscreen(fullscreen)
    gaze = np.zeros(2)
    pupil = 0.45
    idle_target, next_wander = np.zeros(2), 0.0
    next_blink, blink_start = time.monotonic() + 2.0, None
    mood = pick_state(voice)
    lid, tilt = mood.lid(time.monotonic()), mood.tilt
    blink_s = BLINK_S
    last = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            dt, last = now - last, now
            points, primary, frame = worker.snapshot()
            target_pt = next((p for p in points if p.track_id == primary), None)
            voice.update(target_pt, now)
            state = pick_state(voice)
            if state is not mood:
                print(f"[dragon] {mood.name} -> {state.name}")
                mood = state

            if target_pt is not None:
                x = 1 - target_pt.x if mirror else target_pt.x
                target = np.array([x * 2 - 1, (target_pt.y * 2 - 1) * args.vgain])
                # focusing: the slit narrows as the target's importance rises
                pupil_target = 0.45 - 0.37 * (1 - math.exp(-target_pt.weight))
            else:
                if now >= next_wander:
                    idle_target = np.array([random.uniform(-0.4, 0.4), random.uniform(-0.2, 0.2)])
                    next_wander = now + random.uniform(1.5, 4.0)
                target, pupil_target = idle_target, 0.45
            target, pupil_target = mood.look(target, pupil_target, voice)
            norm = np.linalg.norm(target)
            if norm > 1:
                target = target / norm
            gaze = smooth(gaze, target, dt, mood.gaze_s)
            pupil = smooth(pupil, pupil_target, dt, 0.35)

            lid = smooth(lid, mood.lid(now), dt, LID_S)
            tilt = smooth(tilt, mood.tilt, dt, LID_S)
            openness = lid
            if blink_start is None and now >= next_blink:
                blink_start, blink_s = now, mood.blink_s
            if blink_start is not None:
                phase = (now - blink_start) / blink_s
                if phase >= 1:
                    blink_start, next_blink = None, now + random.uniform(*mood.blink_gap_s)
                else:
                    openness = lid * (1 - math.sin(math.pi * phase))

            level = voice.level.value if voice.alive else 0.0  # a crash can leave it set
            lit = glow.update(voice.state == THINKING, level, now, dt)
            img = eyes.render(gaze, pupil, openness, lit, tilt)
            if show_cam and frame is not None:
                view = frame.copy()
                draw_points(view, points, primary, labels=False)
                pw = args.width // 4
                ph = int(view.shape[0] * pw / view.shape[1])
                img[-ph - 10:-10, -pw - 10:-10] = cv2.resize(view, (pw, ph))
            cv2.imshow(WINDOW, img)

            spent = time.monotonic() - now
            key = cv2.waitKey(max(1, int((1 / 60 - spent) * 1000))) & 0xFF
            if (key == ord("q") or (key == 27 and not fullscreen)
                    or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                break
            if key == 27:
                fullscreen = False
                set_fullscreen(False)
            if key == ord("v"):
                show_cam = not show_cam
            if key == ord("m"):
                mirror = not mirror
            if key == ord("n"):
                voice.toggle_mute()
            if key == ord("f"):
                fullscreen = not fullscreen
                set_fullscreen(fullscreen)
    finally:
        voice.close()
        worker.running = False
        worker.join(timeout=2.0)
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
