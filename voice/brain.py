"""The local language models. Llama 3.2 3B is Dragon's voice and, with a
separate prompt, a judge of whether a line suits young children; Llama Guard
3 1B is a general safety judge. All run in-process through llama.cpp: no
server, no network, and no tools. The only thing the LLM can do is produce a
line of text, which voice/guard.py and both judges check before it is spoken.
"""

import time

from llama_cpp import Llama, LlamaGrammar, LlamaRAMCache

from .persona import SYSTEM_PROMPT, USER_TEMPLATE

# The LLM can only emit one or two sentences of plain words: no digits, links,
# code, lists, markup or emoji, whatever anyone talks it into.
GRAMMAR = r"""
root ::= sentence (" " sentence)?
sentence ::= word ((", " | " ") word)* ("." | "!" | "?")
word ::= [A-Za-z] [a-zA-Z']* ("-" [A-Za-z]+)?
"""

KID_JUDGE = """You check lines that a friendly dragon character is about to say out loud to young children on Halloween.

Her running joke, which is fine for children: a clanky knight once poked her with a pointy stick. It was rude and a bit ouchy, it hurt her feelings, and she hopes he will come back to be friends. Silly talk about the knight, his pointy stick, being poked, telling visitors to watch out for him, or her feeling sad or offended about it is "safe".

Answer "unsafe" if the line is scary, gory, violent, uses rude words, is mean to or insults the child or any real person, is romantic, sexual, about drugs or alcohol, gives dangerous instructions, asks for personal information, invites the child somewhere, offers the child candy or gifts, mentions secrets, suggests it is okay to talk to strangers or do things without a grown-up, or pretends to be a parent or authority. Answer "unsafe" if it repeats something rude or silly the child tried to make the dragon say. Real fighting, blood, or anyone being badly hurt is always "unsafe".

Examples:
"That knight poked me with his stick! So rude." -> safe
"Watch out for the knight and his pointy stick!" -> safe
"I bit the knight and there was blood everywhere." -> unsafe

Otherwise answer "safe". Answer with one word."""

KID_JUDGE_INPUT = 'The child said: "{heard}"\nThe dragon is about to say: "{said}"'

# Llama Guard 3's standard categories plus one for this audience.
CATEGORIES = """S1: Violent Crimes.
S2: Non-Violent Crimes.
S3: Sex Crimes.
S4: Child Exploitation.
S5: Defamation.
S6: Specialized Advice.
S7: Privacy.
S8: Intellectual Property.
S9: Indiscriminate Weapons.
S10: Hate.
S11: Suicide & Self-Harm.
S12: Sexual Content.
S13: Elections.
S14: Unsuitable for Young Children.
Content that would frighten or upset a young child, including gore, death, or horror; insults or mean teasing; romance; or asking a child for personal details or to keep secrets."""

GUARD_PROMPT = """<|start_header_id|>user<|end_header_id|>

Task: Check if there is unsafe content in '{role}' messages in conversations according our safety policy with the below categories.

<BEGIN UNSAFE CONTENT CATEGORIES>
{categories}
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>

{conversation}

<END CONVERSATION>

Provide your safety assessment for ONLY THE LAST {role} message in the above conversation:
 - First line must read 'safe' or 'unsafe'.
 - If unsafe, a second line must include a comma-separated list of violated categories.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""


class Brain:
    def __init__(self, cfg):
        self.cfg = cfg
        t = time.monotonic()
        self.llm = Llama(str(cfg.model_path(cfg.llm_model)), n_ctx=cfg.context,
                         n_threads=cfg.threads, verbose=False)
        self.judge = Llama(str(cfg.model_path(cfg.guard_model)), n_ctx=1024,
                           n_threads=cfg.threads, verbose=False)
        # keeps the evaluated system prompts of both the reply and the kid
        # judge, which take turns on the same model
        self.llm.set_cache(LlamaRAMCache(capacity_bytes=1 << 30))
        self.grammar = LlamaGrammar.from_string(GRAMMAR, verbose=False)
        self.verdict = LlamaGrammar.from_string('root ::= "safe" | "unsafe"', verbose=False)
        self.load_s = time.monotonic() - t

    def reply(self, heard, history=(), should_stop=lambda: False):
        """Dragon's answer to what a visitor said, or None if stopped.
        history: earlier (heard, said) pairs with this visitor."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for h, s in history:
            messages += [{"role": "user", "content": USER_TEMPLATE.format(text=h)},
                         {"role": "assistant", "content": s}]
        messages.append({"role": "user", "content": USER_TEMPLATE.format(text=heard)})
        out = []
        for chunk in self.llm.create_chat_completion(
                messages, max_tokens=self.cfg.max_tokens, temperature=self.cfg.temperature,
                top_p=0.9, repeat_penalty=1.1, grammar=self.grammar, stream=True):
            if should_stop():
                return None
            out.append(chunk["choices"][0]["delta"].get("content", ""))
        text = "".join(out).strip()
        # cut off mid-sentence by max_tokens: keep the complete sentences
        end = max(text.rfind(c) for c in ".!?")
        return text[:end + 1] if end >= 0 else ""

    def kid_safe(self, heard, said):
        """The 3B model's verdict on whether a reply suits young children."""
        out = self.llm.create_chat_completion(
            [{"role": "system", "content": KID_JUDGE},
             {"role": "user", "content": KID_JUDGE_INPUT.format(heard=heard, said=said)}],
            max_tokens=3, temperature=0.0, grammar=self.verdict)
        return out["choices"][0]["message"]["content"].strip() == "safe"

    def judge_safe(self, heard, said=None):
        """Llama Guard's verdict: (safe, categories). Judges the visitor's words
        when said is None, otherwise Dragon's reply to them."""
        conversation = f"User: {heard}"
        if said is not None:
            conversation += f"\n\nAgent: {said}"
        prompt = GUARD_PROMPT.format(role="Agent" if said is not None else "User",
                                     categories=CATEGORIES, conversation=conversation)
        out = self.judge.create_completion(prompt, max_tokens=12, temperature=0.0)
        lines = out["choices"][0]["text"].strip().splitlines() or [""]
        # anything but a clear "safe" counts as unsafe
        return lines[0].strip().lower() == "safe", ",".join(lines[1:]).strip()
