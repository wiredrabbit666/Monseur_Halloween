"""The voice's on/off switch, a small file any terminal can change:

    python voice_ctl.py off|on|scripted|mute|status

on        listens and talks, LLM included
scripted  listens and talks, but only scripted lines (no LLM)
mute      silent: stops talking at once, ignores the mic
off       the voice shuts down; the eyes keep going (`on` starts it again)
"""

import json
import os
import time

from .config import ROOT

MODES = ("on", "scripted", "mute", "off")
CONTROL = ROOT / ".voice_control"
STATUS = ROOT / ".voice_status.json"


def read_mode(default="on"):
    try:
        mode = CONTROL.read_text(encoding="utf-8").strip().lower()
    except OSError:
        return default
    return mode if mode in MODES else default


def write_mode(mode):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    CONTROL.write_text(mode + "\n", encoding="utf-8")


def write_status(**fields):
    fields.update(pid=os.getpid(), time=time.strftime("%H:%M:%S"))
    try:
        STATUS.write_text(json.dumps(fields, indent=1), encoding="utf-8")
    except OSError:
        pass


def read_status():
    try:
        return json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
