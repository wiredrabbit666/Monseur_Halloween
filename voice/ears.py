"""Dragon's hearing: the microphone, Silero voice-activity detection to find
where speech starts and stops, and faster-whisper to turn it into text."""

import collections
import logging
import queue
import threading
import time
import warnings

import numpy as np
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
from silero_vad import VADIterator, load_silero_vad

from .audio import find_device, resample

# silero-vad loads a TorchScript model, which warns on Python 3.14 but works
warnings.filterwarnings("ignore", message=".*torch.jit.load.*")

log = logging.getLogger("dragon")
RATE = 16000
CHUNK = 512  # samples per VAD step at 16 kHz (32 ms)
STALL_S = 3.0  # no audio at all from the mic this long: reopen it


class Ears(threading.Thread):
    def __init__(self, cfg, heard, can_listen=lambda: True, on_speech=None):
        """heard: queue that receives each transcript; can_listen() gates the
        mic (closed while Dragon talks or nobody is there); on_speech(bool)
        reports when someone starts and stops talking."""
        super().__init__(daemon=True)
        self.cfg, self.heard, self.can_listen, self.on_speech = cfg, heard, can_listen, on_speech
        torch.set_num_threads(1)
        self.vad = VADIterator(load_silero_vad(), threshold=cfg.vad_threshold, sampling_rate=RATE,
                               min_silence_duration_ms=cfg.end_silence_ms, speech_pad_ms=100)
        self.stt = WhisperModel(str(cfg.model_path(cfg.whisper_model)), device="cpu",
                                compute_type="int8", cpu_threads=4)
        self.device = find_device(cfg.mic, "input")
        self.in_rate = int(sd.query_devices(self.device, "input")["default_samplerate"])
        self._raw = queue.Queue()
        self.running = True

    def run(self):
        """Listens until stopped. If the microphone fails or goes silent (a
        loose cable, a driver hiccup), it is reopened rather than leaving her
        deaf for the rest of the night."""
        while self.running:
            try:
                self._listen()
            except Exception as e:
                log.error("microphone trouble, reopening in 2 s: %s", e)
                if self.on_speech:
                    self.on_speech(False)
                time.sleep(2)
                try:
                    self.device = find_device(self.cfg.mic, "input")
                    self.in_rate = int(sd.query_devices(self.device, "input")["default_samplerate"])
                except Exception as e:
                    log.error("microphone not found: %s", e)

    def _listen(self):
        while not self._raw.empty():  # stale audio from a stream that failed
            self._raw.get_nowait()
        self.vad.reset_states()
        with sd.InputStream(samplerate=self.in_rate, channels=1, dtype="float32",
                            device=self.device, callback=lambda d, *_: self._raw.put(d[:, 0].copy())):
            pending = np.zeros(0, np.float32)
            preroll = collections.deque(maxlen=10)  # ~0.3 s kept from before speech starts
            speech = None
            last_block = time.monotonic()
            while self.running:
                try:
                    block = self._raw.get(timeout=0.2)
                except queue.Empty:
                    if time.monotonic() - last_block > STALL_S:
                        raise RuntimeError(f"no sound from the microphone for {STALL_S:.0f} s")
                    continue
                last_block = time.monotonic()
                if not self.can_listen():
                    if speech is not None and self.on_speech:
                        self.on_speech(False)
                    pending, speech = np.zeros(0, np.float32), None
                    preroll.clear()
                    self.vad.reset_states()
                    continue
                pending = np.concatenate([pending, resample(block, self.in_rate, RATE)])
                while len(pending) >= CHUNK:
                    chunk, pending = pending[:CHUNK], pending[CHUNK:]
                    event = self.vad(torch.from_numpy(chunk))
                    if speech is None:
                        preroll.append(chunk)
                        if event and "start" in event:
                            speech = list(preroll)
                            if self.on_speech:
                                self.on_speech(True)
                        continue
                    speech.append(chunk)
                    if (event and "end" in event) or len(speech) * CHUNK > self.cfg.max_utterance_s * RATE:
                        if self.on_speech:
                            self.on_speech(False)
                        self._transcribe(np.concatenate(speech))
                        speech = None
                        preroll.clear()
                        self.vad.reset_states()

    def _transcribe(self, audio):
        segments, _ = self.stt.transcribe(audio, language="en", beam_size=1, without_timestamps=True,
                                          condition_on_previous_text=False, vad_filter=False)
        text = " ".join(s.text.strip() for s in segments
                        if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0).strip()
        if text:
            self.heard.put(text)
