from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"


@dataclass
class VoiceConfig:
    # models, relative to models/ (see voice/download_models.py)
    llm_model: str = "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    guard_model: str = "Llama-Guard-3-1B.Q4_K_M.gguf"
    whisper_model: str = "faster-whisper-base.en"
    # speech: "chatterbox" (expressive, GPU, see requirements-tts.txt; falls
    # back to kokoro if it can't start), "kokoro" (natural but even, CPU) or
    # "piper" (fastest, robotic)
    tts: str = "chatterbox"
    voice: str = "af_bella"  # kokoro: see `voice_lab.py voices`; piper: e.g. en_GB-jenny_dioco-medium

    # chatterbox copies the voice *and* the acting of this recording (made by voice/make_ref.py)
    voice_ref: str = "dragon_ref.wav"
    chatterbox_model: str = "classic"  # or "turbo": about 3x faster, less lively
    tts_device: str = "cuda"
    exaggeration: float = 1.0  # emotion, 0.25..2; much past 1 starts to wobble
    cfg_weight: float = 0.3  # lower lets her set her own (livelier) pace
    # a Chatterbox helper that takes longer than this is killed, and she switches to Kokoro
    tts_start_timeout_s: float = 600.0  # loading (the first run also downloads the model)
    tts_timeout_s: float = 30.0  # one sentence

    # audio devices: None = the system default (Windows sound settings), or an
    # index / part of a name from `python voice_lab.py devices`
    mic: str | int | None = None
    speaker: str | int | None = None

    # CPU threads for the LLMs; the eyes' person detector needs some too
    threads: int = 8
    context: int = 2048

    # generation
    max_tokens: int = 60
    temperature: float = 0.8
    history_turns: int = 2  # earlier exchanges with the same visitor sent to the LLM

    # listening
    listen_needs_person: bool = True  # only listen while the camera sees someone
    listen_max_m: float = 3.0  # ... this close
    vad_threshold: float = 0.5
    end_silence_ms: int = 700  # pause that ends an utterance
    max_utterance_s: float = 8.0
    echo_tail_s: float = 0.5  # keep the mic closed this long after speaking
    max_input_words: int = 40

    # presence reactions (seconds)
    leave_after_s: float = 3.0  # no one seen this long = they left
    close_m: float = 1.2
    rush_mps: float = 0.9  # approaching faster than this
    idle_chatter_s: tuple = (60.0, 150.0)  # mutter to herself when alone
    reaction_cooldown_s: float = 6.0

    # voice: speed (>1 faster) and effect chain amounts. Pitch shifting also
    # moves the formants and chorus adds a metallic shimmer, so both make her
    # sound more like a machine; keep them small.
    speed: float = 1.05
    pitch_semitones: float = 0.0
    chorus_mix: float = 0.0
    reverb_wet: float = 0.12
    low_boost_db: float = 4.0
    volume: float = 1.0

    log_transcripts: bool = True

    def model_path(self, name):
        path = MODELS_DIR / name
        if path.exists():
            return path
        # piper voices keep their repo subfolders: models/en/en_GB/<name>/...
        hits = sorted(MODELS_DIR.rglob(f"{name}.onnx"))
        if hits:
            return hits[0]
        raise FileNotFoundError(f"{name} not found in {MODELS_DIR}; run: python -m voice.download_models")
