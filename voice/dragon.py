"""What Dragon says back: the routing and safety pipeline, without audio.

    heard -> clean -> input rules -> scripted intents -> [scripted mode stops here]
          -> Llama Guard on input -> LLM (grammar-limited) -> output rules
          -> kid judge -> Llama Guard on output -> spoken

Every "no" along the way becomes a scripted deflection, so a blocked line is
never spoken and never sent back to the LLM as history.
"""

import time
from dataclasses import dataclass, field

from . import guard
from .persona import Lines


@dataclass
class Reply:
    text: str | None  # None: say nothing (noise, or stopped)
    route: str  # ignored, intent, deflect, smalltalk, llm, blocked, stopped
    reason: str = ""
    timings: dict = field(default_factory=dict)


class Dragon:
    def __init__(self, cfg, brain=None, seed=None):
        self.cfg, self.brain = cfg, brain
        self.lines = Lines(seed)
        self.history = []  # (heard, said) with the current visitor

    def new_visitor(self):
        self.history.clear()

    def line(self, key):
        return self.lines.pick(key)

    def respond(self, heard, mode="on", should_stop=lambda: False):
        text = guard.clean_input(heard, self.cfg.max_input_words)
        if text is None:
            return Reply(None, "ignored", "noise")
        verdict = guard.check_input(text)
        if not verdict:
            return Reply(self.line(verdict.deflect), "deflect", verdict.reason)
        intent = self.lines.match_intent(text)
        if intent:
            return Reply(intent, "intent")
        if mode != "on" or self.brain is None:
            return Reply(self.line("smalltalk"), "smalltalk")

        times = {}
        t = time.monotonic()
        safe, cats = self.brain.judge_safe(text)
        times["guard_in"] = time.monotonic() - t
        if not safe:
            return Reply(self.line("deflect_unsafe"), "deflect", f"llama guard input {cats}", times)

        t = time.monotonic()
        said = self.brain.reply(text, self.history[-self.cfg.history_turns:], should_stop)
        times["llm"] = time.monotonic() - t
        if said is None:
            return Reply(None, "stopped", "", times)

        verdict = guard.check_output(said, text)
        if verdict:
            t = time.monotonic()
            if not self.brain.kid_safe(text, said):
                verdict = guard.Verdict(False, "kid judge")
            times["kid_judge"] = time.monotonic() - t
        if verdict:
            t = time.monotonic()
            safe, cats = self.brain.judge_safe(text, said)
            times["guard_out"] = time.monotonic() - t
            if not safe:
                verdict = guard.Verdict(False, f"llama guard output {cats}")
        if not verdict:
            return Reply(self.line("deflect_unsafe"), "blocked", f"{verdict.reason}: {said!r}", times)

        self.history.append((text, said))
        return Reply(said, "llm", "", times)
