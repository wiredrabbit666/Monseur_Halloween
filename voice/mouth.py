"""Dragon's voice: text-to-speech (Chatterbox on the GPU, or Kokoro / Piper
on the CPU), a pedalboard effect chain, and playback that can be cut off at
any moment."""

import hashlib
import json
import logging
import os
import queue
import re
import subprocess
import threading
import time

import numpy as np
import sounddevice as sd
from pedalboard import Chorus, Limiter, LowShelfFilter, Pedalboard, PitchShift, Reverb

from .audio import find_device, resample
from .config import MODELS_DIR, ROOT

log = logging.getLogger("dragon")
CACHE_DIR = MODELS_DIR / "tts_cache"


class ChatterboxTTS:
    """Chatterbox: an LLM-style speech model that copies the delivery of a
    reference recording, not just its sound, so she can be excited or sulky.
    Too slow for the CPU, so it runs on the GPU in its own Python
    (voice/tts_server.py), and this talks to it over a pipe. Every wait on the
    helper has a time limit: if it hangs or dies it is killed, and the Mouth
    switches to Kokoro."""

    def __init__(self, cfg):
        python = ROOT / ".venv-tts" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        ref = MODELS_DIR / cfg.voice_ref
        if not python.exists() or not ref.exists():
            raise FileNotFoundError(f"needs {python} and {ref}; see requirements-tts.txt")
        opts = {"model": cfg.chatterbox_model, "device": cfg.tts_device, "ref": str(ref),
                "exaggeration": cfg.exaggeration, "cfg_weight": cfg.cfg_weight}
        self.key = f"chatterbox-{json.dumps(opts, sort_keys=True)}-{ref.stat().st_mtime_ns}"
        self.timeout = cfg.tts_timeout_s
        self._closed = False
        # stderr is shared, so its progress output shows up in the console
        self.proc = subprocess.Popen([str(python), "-m", "voice.tts_server", json.dumps(opts)],
                                     cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        # pipes can't be read with a timeout on Windows, so a thread reads them
        self._replies = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        hello, _ = self._reply(cfg.tts_start_timeout_s, "loading")
        if "error" in hello:
            self.close()
            raise RuntimeError(f"chatterbox: {hello['error']}")
        self.rate = hello["rate"]
        log.info("chatterbox (%s) ready on %s", cfg.chatterbox_model, hello["device"])

    def _read(self):
        out = self.proc.stdout
        try:
            while True:
                line = out.readline()
                if not line:
                    break
                head, audio = json.loads(line), None
                if "n" in head:
                    data = out.read(head["n"] * 4)
                    if len(data) < head["n"] * 4:
                        break
                    audio = np.frombuffer(data, "<f4")
                self._replies.put((head, audio))
        except Exception as e:
            log.error("chatterbox pipe: %s", e)
        self._replies.put(None)

    def _reply(self, timeout, what):
        try:
            msg = self._replies.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise RuntimeError(f"chatterbox: no answer after {timeout:.0f} s while {what}") from None
        if msg is None:
            self.close()
            raise RuntimeError("chatterbox: the helper exited; see the messages above")
        return msg

    @property
    def alive(self):
        return not self._closed and self.proc.poll() is None

    def close(self):
        self._closed = True  # a killed process can look alive for a moment
        if self.proc.poll() is None:
            self.proc.kill()

    def __call__(self, text):
        if not self.alive:
            raise RuntimeError("chatterbox: the helper is not running")
        try:
            self.proc.stdin.write((json.dumps({"text": text}) + "\n").encode())
            self.proc.stdin.flush()
        except OSError as e:
            self.close()
            raise RuntimeError(f"chatterbox: {e}") from e
        head, audio = self._reply(self.timeout, "speaking")
        if "error" in head:
            raise RuntimeError(f"chatterbox: {head['error']}")
        return audio


class KokoroTTS:
    """Kokoro-82M: natural sounding and quick on the CPU, but reads everything
    in the same even mood."""

    rate = 24000

    def __init__(self, cfg):
        from kokoro_onnx import Kokoro
        self.kokoro = Kokoro(str(MODELS_DIR / "kokoro" / "kokoro-v1.0.onnx"),
                             str(MODELS_DIR / "kokoro" / "voices-v1.0.bin"))
        self.voice, self.speed = cfg.voice, cfg.speed
        self.lang = "en-gb" if cfg.voice.startswith("b") else "en-us"
        self.key = f"kokoro-{self.voice}-{self.speed}"

    def __call__(self, text):
        audio, _ = self.kokoro.create(text, voice=self.voice, speed=self.speed, lang=self.lang)
        return audio


class PiperTTS:
    def __init__(self, cfg):
        from piper import PiperVoice, SynthesisConfig
        self.voice = PiperVoice.load(cfg.model_path(cfg.voice))
        self.syn = SynthesisConfig(length_scale=1 / cfg.speed)
        self.rate = self.voice.config.sample_rate
        self.key = f"piper-{cfg.voice}-{cfg.speed}"

    def __call__(self, text):
        return np.concatenate([c.audio_float_array for c in self.voice.synthesize(text, self.syn)])


def load_tts(cfg):
    if cfg.tts == "chatterbox":
        try:
            return ChatterboxTTS(cfg)
        except Exception as e:  # e.g. no GPU tonight: a plainer voice beats none
            log.error("Chatterbox unavailable, using Kokoro: %s", e)
            return KokoroTTS(cfg)
    return KokoroTTS(cfg) if cfg.tts == "kokoro" else PiperTTS(cfg)


def chunks(text, min_chars=40):
    """Splits a line into sentence groups, so she can start speaking the first
    while the rest renders. Tiny sentences ("Roar.") stay with their
    neighbours; on their own they come out garbled and lose the mood."""
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if out and len(out[-1]) < min_chars:
            out[-1] += " " + sentence
        else:
            out.append(sentence)
    return [c for c in out if c]


class Mouth:
    def __init__(self, cfg, level=None):
        """level: optional shared float (multiprocessing.Value) that follows
        the loudness of what's playing, for the eyes."""
        self.cfg = cfg
        self.tts = load_tts(cfg)
        self.rate = self.tts.rate
        self.volume = cfg.volume
        fx = [PitchShift(semitones=cfg.pitch_semitones)] if cfg.pitch_semitones else []
        self.fx = Pedalboard(fx + [
            LowShelfFilter(cutoff_frequency_hz=250, gain_db=cfg.low_boost_db),
            Chorus(rate_hz=0.6, depth=0.2, centre_delay_ms=7.0, feedback=0.0, mix=cfg.chorus_mix),
            Reverb(room_size=0.3, wet_level=cfg.reverb_wet, dry_level=1.0),
            Limiter(threshold_db=-1.0),
        ])
        self.device = find_device(cfg.speaker, "output")
        speaker = sd.query_devices(self.device, "output")
        self.out_rate = int(speaker["default_samplerate"])
        log.info("speaker: %s", speaker["name"])
        self.level = level
        self._cache = {}
        self._render_lock = threading.Lock()  # one line at a time through the TTS and effects
        self._waiting = 0  # live lines waiting for the TTS; the background renders give way
        self._waiting_lock = threading.Lock()
        self._lock = threading.Lock()
        self._stream = None
        self._audio, self._pos = None, 0
        self._line = 0  # bumped by every say/stop, so a stale render can't append
        self._more = False  # later chunks of this line are still rendering
        self.done = threading.Event()
        self.done.set()

    def _tts(self, text):
        try:
            return self.tts(text)
        except Exception:
            if getattr(self.tts, "alive", True):
                raise  # one bad line; the voice itself is fine
            log.error("Chatterbox stopped working, switching to Kokoro for the rest of the night")
            self.tts = KokoroTTS(self.cfg)
            self.rate = self.tts.rate
            return self.tts(text)

    def _synthesize(self, text):
        """Raw TTS audio, kept on disk: Chatterbox takes a second or more per
        sentence, and the scripted lines never change."""
        def path():
            name = hashlib.sha1((self.tts.key + "\n" + text).encode()).hexdigest()
            return CACHE_DIR / f"{name}.npy"
        if path().exists():
            return np.load(path())
        audio = np.asarray(self._tts(text), np.float32)
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(path(), audio)  # path() again: the voice may have just changed
        return audio

    def render(self, text, background=False):
        """Text -> float32 mono audio at the output device's rate (cached).
        Background renders wait while a live line needs the TTS."""
        if background:
            while self._waiting:
                time.sleep(0.05)
        else:
            with self._waiting_lock:
                self._waiting += 1
        try:
            with self._render_lock:
                if text not in self._cache:
                    audio = self._synthesize(text) * self.volume
                    audio = np.concatenate([audio, np.zeros(int(self.rate * 0.4), np.float32)])  # reverb tail
                    audio = self.fx(audio[None, :].astype(np.float32), self.rate)[0]
                    if len(self._cache) > 300:
                        self._cache.clear()
                    self._cache[text] = resample(audio, self.rate, self.out_rate)
                return self._cache[text]
        finally:
            if not background:
                with self._waiting_lock:
                    self._waiting -= 1

    def prerender(self, lines):
        """Renders the scripted lines in the background, so they play at once."""
        def work():
            failed = 0
            for line in lines:
                for chunk in chunks(line):
                    try:
                        self.render(chunk, background=True)
                    except Exception as e:
                        failed += 1
                        log.error("couldn't pre-render %r: %s", chunk, e)
            log.info("scripted lines ready%s", f" ({failed} failed)" if failed else "")
        threading.Thread(target=work, daemon=True).start()

    def say(self, text):
        """Start speaking in the background and return at once; done is set
        when finished (or if it fails), and stop() cuts it off at any point."""
        parts = chunks(text)
        if not parts:
            return
        self.stop()
        with self._lock:
            self._line += 1
            line = self._line
            self.done.clear()
        threading.Thread(target=self._speak, args=(parts, line), daemon=True).start()

    def _speak(self, parts, line):
        try:
            t0 = time.monotonic()
            first = self.render(parts[0])
            with self._lock:
                if line != self._line:
                    return
                self._audio, self._pos, self._more = first, 0, len(parts) > 1
                stream = sd.OutputStream(samplerate=self.out_rate, channels=1, dtype="float32",
                                         device=self.device, callback=self._callback,
                                         finished_callback=lambda: self._finished(line))
                try:
                    stream.start()
                except Exception:
                    stream.close()
                    raise
                self._stream = stream
            log.info("sound started after %.1fs", time.monotonic() - t0)
            for part in parts[1:]:
                try:
                    audio = self.render(part)
                except Exception as e:  # skip the sentence rather than hang mid-line
                    log.error("couldn't speak %r: %s", part, e)
                    continue
                with self._lock:
                    if line != self._line:
                        return
                    self._audio = np.concatenate([self._audio, audio])
        except Exception as e:
            log.error("couldn't speak %r: %s", parts[0], e)
        finally:
            # whatever happened, the line must end: playback stops once the
            # audio runs out, and with no stream at all she is done now
            with self._lock:
                current = line == self._line
                if current:
                    self._more = False
                no_stream = self._stream is None
            if current and no_stream:
                self._finished(line)

    @property
    def speaking(self):
        return not self.done.is_set()

    def stop(self):
        with self._lock:
            self._line += 1
            stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
                stream.close()
            except Exception as e:
                log.error("speaker: %s", e)
        self._finished()

    def _callback(self, out, frames, _time, _status):
        more = self._more  # read before the audio: once it's False, the audio is complete
        start = self._pos
        chunk = self._audio[start:start + frames]
        self._pos = start + len(chunk)
        out[:len(chunk), 0] = chunk
        out[len(chunk):, 0] = 0  # the next sentence is late: a short pause, not the end
        if self.level is not None:
            rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
            # her words sit around -8 dB and the gaps between them around
            # -22 dB; spread that over 0..1 so the eyes can show each word
            db = 20 * np.log10(rms + 1e-6)
            self.level.value = min(1.0, max(0.0, (db + 28) / 22)) ** 1.5
        if len(chunk) < frames and not more:
            raise sd.CallbackStop

    def _finished(self, line=None):
        """line: the line whose stream ended; a stream that was cut off
        mustn't mark the next line as done."""
        if line is not None and line != self._line:
            return
        if self.level is not None:
            self.level.value = 0.0
        self.done.set()
