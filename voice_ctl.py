"""Switch Dragon's voice while the eyes keep running, from any terminal:

    python voice_ctl.py off        shut the voice down (eyes keep going)
    python voice_ctl.py on         voice back on, LLM included
    python voice_ctl.py scripted   scripted lines only, no LLM
    python voice_ctl.py mute       silent at once, voice stays loaded
    python voice_ctl.py status     what she's doing, last heard and said
"""

import sys

from voice import control


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in (*control.MODES, "status"):
        print(__doc__)
        return 2
    if sys.argv[1] == "status":
        status = control.read_status()
        print(f"control: {control.read_mode()}")
        for k, v in (status or {"voice": "has not run"}).items():
            print(f"{k}: {v}")
        return 0
    control.write_mode(sys.argv[1])
    print(f"voice: {sys.argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
