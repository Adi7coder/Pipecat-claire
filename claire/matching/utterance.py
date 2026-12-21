"""What kind of answer the caller gave, read from their own words. Deterministic, no model.

Ported from the rules the Routing-Outbound Claire uses on live calls (self-corrections, repeat
requests, update requests, yes/no with extra words) and kept free of any runtime dependency.
"""

from __future__ import annotations

import re
import unicodedata


def plain(text: str) -> str:
    """Lower case words with apostrophes kept: "It's fine." -> "it's fine"."""
    folded = unicodedata.normalize("NFKC", text or "").replace("’", "'").casefold()
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", folded).split())


FILLERS = frozenset({"um", "umm", "uh", "uhh", "er", "erm", "ah", "hmm", "mm", "mhm"})

# ---------------------------------------------------------------- self-corrections

_CORRECTION = re.compile(
    r"\b(?:sorry|i mean|i meant|no wait|wait no|wait|actually|correction|scratch that|"
    r"let me correct (?:that|it|myself)|my mistake|oops)\b[\s,.:;!-]*",
    re.IGNORECASE,
)


def split_correction(text: str) -> tuple[str, str]:
    """("Bruce Wayne", "Tony Stark") for "Bruce Wayne. Sorry, I meant Tony Stark."

    The second part is what the caller settled on; empty when nothing was corrected."""
    text = (text or "").replace("’", "'")
    marks = list(_CORRECTION.finditer(text))
    if not marks:
        return text, ""
    after = text[marks[-1].end() :]
    if not re.search(r"[^\W_]", after):
        return text, ""
    return text[: marks[0].start()], after


def latest_value(text: str) -> str:
    """Only the value after the last self-correction."""
    before, after = split_correction(text)
    return after or before


# ---------------------------------------------------------------- requests

_REPEAT_LEAD = (
    r"(?:i'm sorry|i am sorry|sorry|oh|um+|uh+|excuse me|wait|please|no|yes|yeah|okay|ok|hey)"
)
_REPEAT_CORE = (
    r"(?:what was (?:the|that|your) question(?: again)?|what(?:'s| is) the question(?: again)?"
    r"|what was that(?: again)?|what did you (?:just )?(?:say|ask)(?: again)?"
    r"|(?:can|could|will|would) you(?: please)? (?:repeat|say) (?:that|it|the question)"
    r"(?: again| one more time)?"
    r"|(?:please )?repeat(?: (?:that|it|the question))?(?: again)?"
    r"|(?:please )?say (?:that|it|the question) again|say again|come again|pardon(?: me)?"
    r"|i beg your pardon"
    r"|i (?:didn't|did not|couldn't|could not|can't|cannot) (?:hear|catch|get) "
    r"(?:you|that|it|the question)"
    r"|i missed (?:that|it|the question)|one more time)"
)
_REPEAT = re.compile(rf"(?:{_REPEAT_LEAD} )*{_REPEAT_CORE}(?: please)?")
_SLOWER = re.compile(
    r"\b(?:slow(?:er)? down|(?:speak|talk|go|say (?:that|it)) (?:a (?:little|bit) )?(?:more )?"
    r"slow(?:er|ly)|(?:you're|you are) (?:going|talking|speaking) too fast|too fast)\b"
)
_HOLD = re.compile(
    r"(?:(?:oh|um|uh|okay|ok|sorry|yes|yeah|please|just) )*"
    r"(?:hold on|hang on|wait|one (?:moment|second|sec|minute)|"
    r"(?:just )?(?:a|one) (?:moment|second|sec|minute)|"
    r"(?:hold on|hang on|wait|just|give me|wait for)(?: for)? (?:a|one|just a|just one) "
    r"(?:moment|second|sec|minute)|"
    r"let me (?:check|look|see|find (?:it|that)|get (?:it|that|my bill))|bear with me)"
    r"(?: (?:please|there|for me|let me (?:check|look|see|find (?:it|that))))*"
)


def is_repeat_request(text: str) -> bool:
    return _REPEAT.fullmatch(plain(text)) is not None


def is_slower_request(text: str) -> bool:
    return _SLOWER.search(plain(text)) is not None


def is_pure_hold(text: str) -> bool:
    """Only "give me a second", with no answer in it ("no wait, it's Stark" is an answer)."""
    return _HOLD.fullmatch(plain(text)) is not None


_UPDATE = re.compile(
    r"\b(?:change|update|replace|edit|modify)\s+(?:it|that|this|my|the)\b"
    r"|\bplease (?:change|update|replace)\b"
    r"|\b(?:want|like|need|wanted) to (?:change|update|replace|correct)\b"
    r"|\b(?:that's|that is|it's|it is|this is) (?:my )?(?:an )?old "
    r"(?:one|number|e-?mail|address|account)\b"
    r"|\bi have (?:a )?(?:new|different) (?:one|number|e-?mail|address|phone)\b"
    r"|\buse (?:this|that|the new) (?:one|number|e-?mail|address)?\s*instead\b",
    re.IGNORECASE,
)
_NO_UPDATE = re.compile(
    r"\b(?:don't|do not|dont|never|no need to|not)\s+(?:\w+\s+){0,3}"
    r"(?:change|update|replace|edit|modify)\b",
    re.IGNORECASE,
)
_MOVED = re.compile(
    r"\b(?:i|we)(?:'ve| have)? (?:just |recently |already )?moved\b"
    r"|\b(?:my|our) address (?:has |have )?changed\b|\b(?:my|our|the) new address is\b"
    r"|\b(?:i|we) (?:have|got) a new address\b|\b(?:i|we) (?:don't|no longer) live (?:there|here)",
    re.IGNORECASE,
)
_EXCEPT = re.compile(
    r"\b(?:except|other than|apart from|but not|only the|just the|wrong|incorrect|has changed|"
    r"changed|isn't right|is not right|not (?:right|correct))\b",
    re.IGNORECASE,
)


def wants_update(text: str) -> bool:
    """The caller asks to change a detail ("I want to update my address")."""
    text = (text or "").replace("’", "'")
    return bool(_UPDATE.search(text)) and not _NO_UPDATE.search(text)


def has_moved(text: str) -> bool:
    return bool(_MOVED.search((text or "").replace("’", "'")))


def points_at_error(text: str) -> bool:
    """ "Everything is correct except my ZIP": a part is named as wrong."""
    return bool(_EXCEPT.search((text or "").replace("’", "'")))


# ---------------------------------------------------------------- yes and no

_YES = frozenset(
    {
        "yes", "yeah", "yep", "yup", "correct", "right", "absolutely", "certainly", "sure",
        "affirmative", "definitely", "that is right", "that's right", "thats right",
        "that is correct", "that's correct", "thats correct", "i agree", "i do", "i do agree",
        "yes please", "it is", "yes it is",
    }
)  # fmt: skip
_NO = frozenset(
    {
        "no", "nope", "nah", "negative", "incorrect", "not correct", "that is incorrect",
        "that's incorrect", "thats incorrect", "that is not correct", "that's not correct",
        "i do not agree", "i don't agree", "i dont agree", "i disagree", "absolutely not",
        "definitely not", "no thank you", "no thanks", "it is not", "it's not", "not really",
        "i don't", "i dont", "i do not",
    }
)  # fmt: skip
_LEADS = {w: True for w in ("yes", "yeah", "yep", "yup")} | {w: False for w in ("no", "nope")}
_SWITCH = ("no wait", "actually", "wait", "sorry", "i mean", "i meant", "oops")
_AFFIRMING = frozenset(
    "i understand agree do accept consent that that's thats is it it's its fine okay ok sure "
    "correct right thank you thanks please absolutely definitely of course certainly go ahead "
    "sounds good agreed understood ma'am maam sir exactly the terms everything all this am".split()
)
NEGATING = frozenset(
    "no not don't dont won't wont never isn't isnt doesn't doesnt didn't didnt can't cant cannot "
    "disagree wasn't wasnt aren't arent nope nah".split()
)
_NEGATIVE_REST = NEGATING | frozenset("i do it is that's that thats really agree correct".split())
_NOT_NEGATIVE = re.compile(r"\b(?:no|not an?|not any) (?:problem|issue|worries)\b")


def yes_or_no(text: str) -> bool | None:
    """True / False for a clear yes / no in the caller's own words, None for anything else.

    "yes, I do" and "yes that's correct" are yes; "no, sorry, yes" is yes (the caller switched);
    "yes but ..." and "yes no" are not clear."""
    words = [w for w in plain(text).split() if w not in FILLERS]
    if not words:
        return None
    for size in range(1, len(words) + 1):  # "yes yes yes" is one yes
        if len(words) % size == 0 and words[:size] * (len(words) // size) == words:
            phrase = " ".join(words[:size])
            if phrase in _YES:
                return True
            if phrase in _NO:
                return False
            break
    while len(words) > 1 and words[0] in ("oh", "well", "so", "okay", "ok"):
        words = words[1:]
        if " ".join(words) in _YES:
            return True
        if " ".join(words) in _NO:
            return False
    lead = _LEADS.get(words[0])
    if lead is None:
        return None
    rest = " ".join(words[1:])
    for switch in _SWITCH:
        if rest.startswith(switch + " "):
            return yes_or_no(rest[len(switch) + 1 :])
    said = set(words[1:])
    if lead and said and said <= _AFFIRMING:
        return True
    if not lead and said and said <= _NEGATIVE_REST and said & NEGATING:
        return False
    return None


def contradicts_yes(text: str) -> bool:
    """The words carry a refusal and no yes: a model's "yes" must not stand."""
    cleaned = _NOT_NEGATIVE.sub(" ", plain(text))
    words = set(cleaned.split())
    return bool(words & NEGATING) and not words & {"yes", "yeah", "yep", "yup", "correct"}


_AGREE = frozenset(
    "yes yeah yep yup sure okay ok correct right exactly absolutely definitely certainly please "
    "go fine update change alright perfect agree do".split()
)
_KEEP = re.compile(
    r"\b(?:keep|leave)\b|\bas it is\b|\bno need\b|\bnever ?mind\b|\b(?:old|current) one\b"
)


def grants_permission(text: str) -> bool:
    """The caller's own words agree to a change. Silence, noise or a side remark do not."""
    cleaned = _NOT_NEGATIVE.sub(" sure ", plain(text))
    words = set(cleaned.split())
    return bool(words & _AGREE) and not words & NEGATING and not _KEEP.search(cleaned)


_QUESTION = re.compile(
    r"^(?:(?:um|uh|so|okay|ok|well|but|and|sorry|wait) )*"
    r"(?:who|what|why|how|where|when|which|can|could|is|are|do|does|will|would|should)\b"
)


def is_question(text: str) -> bool:
    return "?" in (text or "") or _QUESTION.match(plain(text)) is not None
