"""Chatterbox speech on the GPU, as a helper process for voice/mouth.py.

It runs in its own Python (.venv-tts, see requirements-tts.txt) because
Chatterbox pins its own versions of torch, transformers and friends, and the
eyes shouldn't have to live with them. One request at a time over the pipe:

    -> {"text": "..."}\\n
    <- {"n": samples}\\n followed by n float32 samples, or {"error": "..."}\\n

It exits when its stdin closes, so it never outlives the voice.
"""

import json
import sys


def send(out, header, audio=None):
    out.write((json.dumps(header) + "\n").encode())
    if audio is not None:
        out.write(audio.tobytes())
    out.flush()


def load(opts):
    import numpy as np
    import perth
    import torch

    if perth.PerthImplicitWatermarker is None:  # its optional deps are missing; skip the watermark
        perth.PerthImplicitWatermarker = perth.DummyWatermarker
    device = opts["device"]
    if device == "cuda" and not torch.cuda.is_available():
        # far too slow on the CPU for a conversation: let the voice use Kokoro
        raise RuntimeError("no CUDA GPU (set tts_device to 'cpu' to force the slow CPU anyway)")
    if opts["model"] == "turbo":
        from chatterbox.tts_turbo import ChatterboxTurboTTS as Model
        # pyloudnorm hands back float64 under numpy 2, which the model rejects
        norm = Model.norm_loudness
        Model.norm_loudness = lambda self, wav, sr, *a, **k: np.asarray(norm(self, wav, sr, *a, **k), np.float32)
        kwargs = {}
    else:
        from chatterbox.tts import ChatterboxTTS as Model
        # exaggeration: how much emotion; a low cfg_weight lets her pace herself
        kwargs = {"exaggeration": opts["exaggeration"], "cfg_weight": opts["cfg_weight"]}
    model = Model.from_pretrained(device=device)
    model.prepare_conditionals(opts["ref"], exaggeration=opts["exaggeration"])
    model.generate("Hello there.", **kwargs)  # the first call is slow; get it over with

    def speak(text):
        with torch.inference_mode():
            return model.generate(text, **kwargs)[0].float().cpu().numpy()
    return speak, model.sr, device


def main():
    opts = json.loads(sys.argv[1])
    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # library chatter must not end up in the pipe
    try:
        speak, rate, device = load(opts)
    except Exception as e:  # tell the voice why, so it can fall back to Kokoro
        send(out, {"error": repr(e)})
        return
    send(out, {"ready": True, "rate": rate, "device": device})
    for line in sys.stdin.buffer:
        try:
            audio = speak(json.loads(line)["text"])
            send(out, {"n": len(audio)}, audio.astype("<f4"))
        except Exception as e:  # one bad line shouldn't take the voice down
            send(out, {"error": repr(e)})


if __name__ == "__main__":
    main()
