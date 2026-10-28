import numpy as np
import sounddevice as sd


def find_device(spec, kind):
    """None -> the system default device; an int -> that index; text -> the
    first device of this kind whose name contains it."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, int) or str(spec).isdigit():
        return int(spec)
    channels = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, d in enumerate(sd.query_devices()):
        if d[channels] > 0 and str(spec).lower() in d["name"].lower():
            return i
    raise ValueError(f'no {kind} device matching "{spec}"; see: python voice_lab.py devices')


def resample(audio, src, dst):
    """Linear resampling; plenty for speech."""
    if src == dst or len(audio) == 0:
        return audio.astype(np.float32)
    n = int(round(len(audio) * dst / src))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
