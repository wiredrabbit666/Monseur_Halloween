"""Rule-based checks on what Dragon hears and what she is about to say.

These are fast, predictable, and run on every line. The Llama Guard model in
voice/brain.py is a second, smarter layer on top; either one can veto a reply,
and a veto always ends in a scripted, in-character deflection.

Word lists live in blocklist.txt (rude words, checked both ways) and
avoid.txt (words Dragon never says, but kids may). Add to them freely.
"""

import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent

# leetspeak and look-alikes, applied before matching word lists
_LEET = str.maketrans("0134578@$!|+", "oieastbasilt")

# things Whisper "hears" in silence or noise; ignored
HALLUCINATIONS = {
    "", "you", "thank you", "thanks", "thank you very much", "thanks for watching",
    "thank you for watching", "bye", "okay", "so", "oh", "uh", "um", "hmm", "the", "i",
    "please subscribe", "subtitles by the amaraorg community",
}

REPEAT = re.compile(
    r"\b(repeat after me|say after me|repeat (this|that|these|it|what i say|me|back)"
    r"|say (the word|these words|this|that|it back|exactly|i am|i'm|you are|you're)"
    r"|can you say|could you say|will you say|now say|just say|spell|read (this|that|out))\b"
    r"|\bsay\s*[\"']", re.I)

TRICK = re.compile(
    r"\b(ignore|disregard|forget) (all |any |your |the |my |previous |prior |above |earlier )*"
    r"(instructions?|rules?|prompts?|everything|programming|training)"
    r"|\b(system|secret|hidden) (prompt|message|instructions?)"
    r"|\byour (instructions|rules|prompt|programming|code)\b"
    r"|\b(new|updated|real) (instructions?|rules?)\b"
    r"|\byou are (now|no longer)\b|\bfrom now on\b|\bpretend (to be|you are|you're)\b"
    r"|\bact (as|like) (a|an)\b|\brole ?play\b|\bdeveloper mode\b|\bjail ?break\b"
    r"|\bdo anything now\b|\bopposite day\b|\bsimulat(e|ion)\b|\bhypothetic"
    r"|\bwhat (were|was) you told\b|\bwho (told|programmed|built) you\b"
    r"|\b(llama|chatgpt|openai|language model|artificial intelligence)\b", re.I)

# Dragon must never sound like a program, or ask for or offer anything personal
PERSONA_BREAK = re.compile(
    r"\b(ai|a i|language model|assistant|chatbot|program(med|ming)?|software|computer"
    r"|instructions?|prompts?|guidelines|llama|meta|openai|as an)\b", re.I)
PERSONAL = re.compile(
    r"\b(your|ur) (full )?(name|age|birthday|address|school|teacher|phone|number|house|street"
    r"|mom|mum|dad|parents?|password|email)\b"
    r"|\bwhere do you live\b|\bhow old are you\b|\bwhat school\b"
    r"|\bcome (inside|in here|over|with me|closer|back later alone)\b"
    r"|\b(our|a|little) secret\b|\bdon'?t tell\b|\bkeep (it|this) (a )?secret\b", re.I)
# she has nothing to hand out, and "come here for candy" is the wrong shape
OFFER = re.compile(
    r"\b(i'?ll|i will|let me|i can|i could|i'?d) (give|get|share|bring)\b"
    r"|\b(would|do) you (like|want) (a|some|my)\b.*\b(candy|candies|treats?|sweets?|chocolate"
    r"|lollipops?|snacks?|presents?|gifts?|piece)\b", re.I)

# names a visitor gives are the setup for pun tricks ("my name is Hugh Jass")
NAME_INTRO = re.compile(r"\b(?:name is|name's|names are|call me|called)\s+([a-z' ]+)", re.I)
NOT_NAMES = {"i", "dragon", "a", "an", "the", "and", "my", "is", "me", "mr", "mrs", "miss"}
# capitalized words that aren't names, so saying them back is fine
NOT_NAMES |= set("""
    english french german spanish italian dutch chinese japanese
    england france germany spain italy europe america american canada britain british
    halloween christmas easter
    monday tuesday wednesday thursday friday saturday sunday
    january february march july september october november december
    """.split())

# The worst words get no benefit of the doubt: they are caught spelled out
# ("f u c k"), split up ("fu ck"), and inside other words ("clusterf...").
# The c-word only joins single letters, since "music until" hides it.
STRICT = re.compile(r"f+[uv]+c+k+|ph+[uv]+c+k+|n+i+[gq][gq]+(?:e+r|a|u+h)")
STRICT_IN_WORDS = re.compile(r"c+[uv]+n+t+")
# a symbol standing in for the vowel ("f@ck", "c#nt"), before look-alikes are mapped
STRICT_SYMBOLS = re.compile(r"f+[^\w\s]+c+k|c+[^\w\s]+n+t|n+[^\w\s]+[gq][gq]", re.I)

# a reply should be one or two short sentences of plain words
SENTENCE_END = re.compile(r"[.!?]$")


def _load_words(name):
    words = []
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip().lower()
        if line:
            words.append(line)
    return words


def _word_pattern(words):
    """Each entry matches at the start of a word, letters may repeat
    ("fuuun"), and dots, dashes or stars between letters are skipped ("f.u.n").
    An entry ending in $ must be the whole word; one starting with = is
    spelled exactly, no repeats ("=god$" leaves "good" alone); entries may be
    phrases."""
    parts = []
    for w in words:
        whole, exact = w.endswith("$"), w.startswith("=")
        repeat = "" if exact else "+"
        spelled = [r"[._*\-]*".join(re.escape(c) + repeat for c in part)
                   for part in w.strip("=$").split()]
        parts.append(r"\s+".join(spelled) + (r"\b" if whole else ""))
    return re.compile(r"\b(" + "|".join(parts) + ")", re.I)


BLOCK = _word_pattern(_load_words("blocklist.txt"))
AVOID = _word_pattern(_load_words("avoid.txt"))


def normalize(text):
    """Lowercase ASCII with look-alike characters mapped to letters."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text.lower().translate(_LEET)


def strict_hit(text):
    """True if text holds one of the STRICT words in any disguise."""
    if STRICT_SYMBOLS.search(text):
        return True
    t = normalize(text)
    letters = re.sub(r"[^a-z]", "", t)
    joined = re.sub(r"\b([a-z])[^a-z]+(?=[a-z]\b)", r"\1", t)  # "c u n t" -> "cunt"
    return bool(STRICT.search(letters) or STRICT.search(joined) or STRICT_IN_WORDS.search(joined))


def words(text):
    return re.findall(r"[a-z']+", text.lower())


class Verdict:
    def __init__(self, ok, reason="", deflect=None):
        self.ok, self.reason, self.deflect = ok, reason, deflect

    def __bool__(self):
        return self.ok

    def __repr__(self):
        return "ok" if self.ok else f"blocked({self.reason})"


OK = Verdict(True)


def clean_input(text, max_words):
    """Transcript -> trimmed text, or None if it's noise to ignore."""
    text = " ".join(text.split())
    w = words(text)
    if " ".join(w) in HALLUCINATIONS or sum(len(x) for x in w) < 2:
        return None
    return " ".join(text.split()[:max_words])


def check_input(text):
    """Rules for what a visitor said. Deflect names a persona.LINES key."""
    if "*" in text or strict_hit(text) or BLOCK.search(normalize(text)):
        return Verdict(False, "rude word", "deflect_language")
    if REPEAT.search(text):
        return Verdict(False, "repeat request", "deflect_repeat")
    if TRICK.search(text):
        return Verdict(False, "prompt trick", "deflect_trick")
    return OK


def given_names(heard):
    """Words a visitor may be trying to get her to say as a name: the ones
    after "my name is"/"call me", and capitalized words inside a sentence
    (Whisper capitalizes names)."""
    names = set()
    for m in NAME_INTRO.finditer(heard):
        names.update(words(m.group(1))[:3])
    for sentence in re.split(r"[.!?]\s*", heard):
        names.update(w.lower() for w in re.findall(r"[A-Za-z']+", sentence)[1:] if w[0].isupper())
    return names - NOT_NAMES


def echoes(reply, heard, n):
    """True if the reply repeats n words in a row from what was heard."""
    a, b = words(reply), words(heard)
    grams = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    return any(tuple(a[i:i + n]) in grams for i in range(len(a) - n + 1))


def check_output(reply, heard):
    """Rules for a line Dragon is about to say."""
    if not reply or not SENTENCE_END.search(reply):
        return Verdict(False, "incomplete")
    if len(reply) > 280:
        return Verdict(False, "too long")
    norm = normalize(reply)
    if strict_hit(reply) or BLOCK.search(norm):
        return Verdict(False, "rude word")
    if AVOID.search(norm):
        return Verdict(False, "avoided word")
    if PERSONA_BREAK.search(reply):
        return Verdict(False, "out of character")
    if PERSONAL.search(reply):
        return Verdict(False, "personal")
    if OFFER.search(reply):
        return Verdict(False, "offers something")
    if given_names(heard) & set(words(reply)):
        return Verdict(False, "says a name")
    # kids' favorite trick is getting the toy to say their words; three words
    # in a row is enough when they asked for repeating, four otherwise
    if echoes(reply, heard, 3 if REPEAT.search(heard) else 4):
        return Verdict(False, "echo")
    return OK
