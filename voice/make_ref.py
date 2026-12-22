"""Turns a recording of someone acting as Dragon into the reference voice
Chatterbox copies (models/dragon_ref.wav). Run with the TTS Python:

    .venv-tts\\Scripts\\python -m voice.make_ref path\\to\\recording.wav

The acting is what matters: Chatterbox copies the delivery as well as the
sound, so a lively 10-15 s take gives a lively Dragon. If the reader's voice
is lower than hers, --pitch and --formant move it up with the WORLD vocoder.
Raising the pitch alone sounds like a chipmunk; also moving the formants (the
resonances of the throat and mouth) up makes it sound like a smaller person
instead. The defaults turn a man's voice into a woman's.
"""

import argparse

import numpy as np
import pyworld
import soundfile as sf

from .config import MODELS_DIR


def warp(envelope, k):
    """Stretches a spectral envelope up by k, as a shorter vocal tract would."""
    bins = np.arange(envelope.shape[1])
    return np.array([np.interp(bins / k, bins, row) for row in envelope])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording")
    p.add_argument("--pitch", type=float, default=1.6, help="pitch factor (1 = unchanged)")
    p.add_argument("--formant", type=float, default=1.12, help="formant factor (1 = unchanged)")
    p.add_argument("--out", default=str(MODELS_DIR / "dragon_ref.wav"))
    args = p.parse_args()

    audio, rate = sf.read(args.recording)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) > 20 * rate:
        print("note: Chatterbox only uses about the first 10 s; trim to your best take")
    f0, envelope, aperiodicity = pyworld.wav2world(audio.astype(np.float64), rate)
    out = pyworld.synthesize(f0 * args.pitch, warp(envelope, args.formant),
                             warp(aperiodicity, args.formant), rate)
    out = out / np.abs(out).max() * 0.5
    sf.write(args.out, out, rate, subtype="PCM_16")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
