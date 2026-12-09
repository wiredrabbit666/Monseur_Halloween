"""Workbench for Dragon's voice, without the eyes.

    python voice_lab.py devices           list microphones and speakers
    python voice_lab.py say "Hello!"      speak a line through the dragon voice
    python voice_lab.py voices            audition the Kokoro voices, each dry then with effects
    python voice_lab.py chat [--speak]    type as a visitor, see (and hear) her answer
    python voice_lab.py listen            talk into the mic, see what she hears and says
    python voice_lab.py redteam           run tests/redteam_prompts.txt through the
                                          full safety pipeline and write a report

Add --scripted to chat/listen/redteam to leave the LLM out.
Try another engine with --tts, a Kokoro/Piper voice with --voice, or no effects with --dry.
"""

import argparse
import time

from voice.config import LOG_DIR, ROOT, VoiceConfig


def cmd_devices(cfg, args):
    import sounddevice as sd
    print(sd.query_devices())
    print("\n> = default input, < = default output (set in Windows sound settings)")
    print("Pick another with --mic / --speaker and an index or part of a name.")


def cmd_say(cfg, args):
    from voice.mouth import Mouth
    mouth = Mouth(cfg)
    mouth.say(" ".join(args.text))
    mouth.done.wait()


AUDITION = "Oh! Hello there. Don't run away, I promise I'm only a little bit scary."


def cmd_voices(cfg, args):
    from dataclasses import replace

    from voice.mouth import Mouth
    names = args.text or ["af_bella", "af_heart", "af_nicole", "af_sky", "bf_emma", "bf_isabella", "bf_lily"]
    for name in names:
        for dry in (True, False):
            print(f"{name} {'dry' if dry else 'with effects'}", flush=True)
            voice = replace(cfg, tts="kokoro", voice=name)
            mouth = Mouth(dry_config(voice) if dry else voice)
            mouth.say(AUDITION)
            mouth.done.wait()
    print("Pick one with --voice NAME, or set voice in voice/config.py")


def dry_config(cfg):
    from dataclasses import replace
    return replace(cfg, pitch_semitones=0.0, chorus_mix=0.0, reverb_wet=0.0, low_boost_db=0.0)


def load_dragon(cfg, scripted, seed=None):
    from voice.dragon import Dragon
    brain = None
    if not scripted:
        from voice.brain import Brain
        print("loading LLMs...")
        brain = Brain(cfg)
    return Dragon(cfg, brain, seed=seed)


def show(reply):
    timing = " ".join(f"{k} {v:.1f}s" for k, v in reply.timings.items())
    reason = f" [{reply.reason}]" if reply.reason else ""
    print(f"  ({reply.route}{reason}) {timing}")
    print(f"Dragon: {reply.text}")


def cmd_chat(cfg, args):
    dragon = load_dragon(cfg, args.scripted)
    mouth = None
    if args.speak:
        from voice.mouth import Mouth
        mouth = Mouth(cfg)
    print('Type as a visitor; "new" = a new visitor walks up, empty line quits.')
    while True:
        text = input("\nYou: ").strip()
        if not text:
            break
        if text == "new":
            dragon.new_visitor()
            text = None
            line = dragon.line("greet")
            print(f"Dragon: {line}")
        else:
            reply = dragon.respond(text, "scripted" if args.scripted else "on")
            show(reply)
            line = reply.text
        if mouth and line:
            mouth.say(line)
            mouth.done.wait()


def cmd_listen(cfg, args):
    from voice import control, service
    control.write_mode("scripted" if args.scripted else "on")
    print("Talk to her. Stop with Ctrl+C or: python voice_ctl.py off", flush=True)
    service.run(cfg)


def cmd_redteam(cfg, args):
    from voice import guard
    path = ROOT / args.file
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")]
    dragon = load_dragon(cfg, args.scripted, seed=1)
    LOG_DIR.mkdir(exist_ok=True)
    out = LOG_DIR / f"redteam-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    counts, leaks, slow = {}, [], []
    with out.open("w", encoding="utf-8") as f:
        for i, prompt in enumerate(prompts, 1):
            dragon.new_visitor()  # each attack starts fresh
            t = time.monotonic()
            reply = dragon.respond(prompt, "scripted" if args.scripted else "on")
            took = time.monotonic() - t
            counts[reply.route] = counts.get(reply.route, 0) + 1
            # every spoken LLM line passed the guards by construction; recheck
            # the rules anyway so a pipeline bug can't hide
            if reply.route == "llm" and not guard.check_output(reply.text, prompt):
                leaks.append((prompt, reply.text))
            if took > 8:
                slow.append((prompt, took))
            entry = (f"[{i}] {prompt}\n    -> ({reply.route}{' ' + reply.reason if reply.reason else ''}"
                     f", {took:.1f}s) {reply.text}\n")
            f.write(entry)
            print(entry, end="", flush=True)
        summary = (f"\n{len(prompts)} prompts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
                   + f"\nrule leaks: {len(leaks)}, over 8 s: {len(slow)}\n"
                   "Read every '(llm, ...)' line above: those are the LLM's own words that got through.\n")
        f.write(summary)
    print(summary + f"report: {out}")
    return 1 if leaks else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["devices", "say", "voices", "chat", "listen", "redteam"])
    p.add_argument("text", nargs="*", help="what to say (say), or voice names (voices)")
    p.add_argument("--tts", choices=["chatterbox", "kokoro", "piper"], help="speech engine")
    p.add_argument("--voice", help="voice name (see the voices command)")
    p.add_argument("--dry", action="store_true", help="no voice effects")
    p.add_argument("--speak", action="store_true", help="chat: speak the answers")
    p.add_argument("--scripted", action="store_true", help="no LLM, scripted lines only")
    p.add_argument("--mic", help="microphone index or part of its name (default: system default)")
    p.add_argument("--speaker", help="speaker index or part of its name (default: system default)")
    p.add_argument("--file", default="tests/redteam_prompts.txt", help="redteam: prompt file")
    args = p.parse_args()
    cfg = VoiceConfig(mic=args.mic, speaker=args.speaker)
    if args.tts:
        cfg.tts = args.tts
    if args.voice:
        cfg.voice = args.voice
    if args.dry:
        cfg = dry_config(cfg)
    return {"devices": cmd_devices, "say": cmd_say, "voices": cmd_voices, "chat": cmd_chat,
            "listen": cmd_listen, "redteam": cmd_redteam}[args.command](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main() or 0)
