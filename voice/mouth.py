"""Dragon's voice: Piper text-to-speech, a pedalboard effect chain, and
playback that can be cut off at any moment."""

import threading

import numpy as np
import sounddevice as sd
from pedalboard import Chorus, Limiter, LowShelfFilter, Pedalboard, PitchShift, Reverb
from piper import PiperVoice, SynthesisConfig

from .audio import find_device, resample


class Mouth:
    def __init__(self, cfg, level=None):
        """level: optional shared float (multiprocessing.Value) that follows
        the loudness of what's playing, for the eyes."""
        self.voice = PiperVoice.load(cfg.model_path(cfg.voice))
        self.syn = SynthesisConfig(length_scale=cfg.length_scale, volume=cfg.volume)
        self.rate = self.voice.config.sample_rate
        self.fx = Pedalboard([
            PitchShift(semitones=cfg.pitch_semitones),
            LowShelfFilter(cutoff_frequency_hz=250, gain_db=cfg.low_boost_db),
            Chorus(rate_hz=0.6, depth=0.2, centre_delay_ms=7.0, feedback=0.0, mix=cfg.chorus_mix),
            Reverb(room_size=0.3, wet_level=cfg.reverb_wet, dry_level=1.0),
            Limiter(threshold_db=-1.0),
        ])
        self.device = find_device(cfg.speaker, "output")
        self.out_rate = int(sd.query_devices(self.device, "output")["default_samplerate"])
        self.level = level
        self._cache = {}
        self._lock = threading.Lock()
        self._stream = None
        self._audio, self._pos = None, 0
        self.done = threading.Event()
        self.done.set()

    def render(self, text):
        """Text -> float32 mono audio at the output device's rate (cached)."""
        if text not in self._cache:
            audio = np.concatenate([c.audio_float_array for c in self.voice.synthesize(text, self.syn)])
            audio = np.concatenate([audio, np.zeros(int(self.rate * 0.4), np.float32)])  # reverb tail
            audio = self.fx(audio[None, :].astype(np.float32), self.rate)[0]
            if len(self._cache) > 200:
                self._cache.clear()
            self._cache[text] = resample(audio, self.rate, self.out_rate)
        return self._cache[text]

    def say(self, text):
        """Start speaking and return at once; done is set when finished."""
        audio = self.render(text)
        self.stop()
        with self._lock:
            self._audio, self._pos = audio, 0
            self.done.clear()
            self._stream = sd.OutputStream(samplerate=self.out_rate, channels=1, dtype="float32",
                                           device=self.device, callback=self._callback,
                                           finished_callback=self._finished)
            self._stream.start()

    @property
    def speaking(self):
        return not self.done.is_set()

    def stop(self):
        with self._lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            stream.abort()
            stream.close()
        self._finished()

    def _callback(self, out, frames, _time, _status):
        chunk = self._audio[self._pos:self._pos + frames]
        self._pos += frames
        out[:len(chunk), 0] = chunk
        out[len(chunk):, 0] = 0
        if self.level is not None:
            rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
            # her words sit around -8 dB and the gaps between them around
            # -22 dB; spread that over 0..1 so the eyes can show each word
            db = 20 * np.log10(rms + 1e-6)
            self.level.value = min(1.0, max(0.0, (db + 28) / 22)) ** 1.5
        if len(chunk) < frames:
            raise sd.CallbackStop

    def _finished(self):
        if self.level is not None:
            self.level.value = 0.0
        self.done.set()
