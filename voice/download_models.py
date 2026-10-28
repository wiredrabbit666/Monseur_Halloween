"""Download the voice models into models/ (about 3.5 GB). Run once:

    python -m voice.download_models

After this the voice needs no internet connection.
"""

from huggingface_hub import hf_hub_download, snapshot_download

from .config import MODELS_DIR

# (repo, file or None for the whole repo, local folder)
MODELS = [
    ("bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", None),
    ("QuantFactory/Llama-Guard-3-1B-GGUF", "Llama-Guard-3-1B.Q4_K_M.gguf", None),
    ("Systran/faster-whisper-base.en", None, "faster-whisper-base.en"),
    ("rhasspy/piper-voices", "en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium.onnx", None),
    ("rhasspy/piper-voices", "en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium.onnx.json", None),
    ("rhasspy/piper-voices", "en/en_US/amy/medium/en_US-amy-medium.onnx", None),
    ("rhasspy/piper-voices", "en/en_US/amy/medium/en_US-amy-medium.onnx.json", None),
]


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    for repo, filename, folder in MODELS:
        print(f"{repo} {filename or ''}")
        if filename is None:
            snapshot_download(repo, local_dir=MODELS_DIR / folder)
        else:
            # voices keep their repo subfolders; VoiceConfig finds them by name
            hf_hub_download(repo, filename, local_dir=MODELS_DIR)
    print(f"done, models are in {MODELS_DIR}")


if __name__ == "__main__":
    main()
