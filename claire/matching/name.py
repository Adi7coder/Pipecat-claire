"""Name matching. Similarity finds the part to clarify; only an exact name is always accepted.

Two policies (`TPV360_NAME_MATCH_POLICY`):
- strict: first and last name must be the record's, letter for letter (case, accents,
  apostrophes and word breaks ignored). A name that only sounds alike is asked to be spelled.
- relaxed: names that sound like the record are accepted without spelling (rules below).

Rules (docs/FLOW.md, "Name"):
- Compare the FIRST and LAST name of the record. Middle names, titles and word order are ignored.
- Token similarity = 1.0 when equal; otherwise the higher of Jaro-Winkler similarity and 0.90
  when both tokens have the same Metaphone or NYSIIS code (sounds alike).
- Every required token >= threshold (default 0.85) -> MATCH (no spelling asked).
- Caller gave fewer words than required -> INCOMPLETE (ask for full name).
- Otherwise -> SPELL, with `weak` listing the record's tokens to spell.
"""

from __future__ import annotations

import re
from enum import StrEnum

import jellyfish
from pydantic import BaseModel

from claire.matching.spelling import fold as _fold
from claire.matching.spelling import letters, parse_spelling
from claire.matching.utterance import FILLERS, NEGATING, latest_value, plain

HONORIFICS = {"mr", "mrs", "ms", "miss", "dr", "mister", "sir", "madam"}
PHONETIC_SCORE = 0.90
PREFIX_EXTENSION_CAP = 0.80


class NameVerdict(StrEnum):
    MATCH = "match"
    SPELL = "spell"
    INCOMPLETE = "incomplete"


class NameResult(BaseModel):
    verdict: NameVerdict
    score: float  # lowest required-token similarity (0 when incomplete)
    weak: list[str] = []  # record tokens (as written in the record) that need spelling


def tokens(name: str) -> list[str]:
    cleaned = re.sub(r"[^a-z\s]", " ", _fold(name).replace("'", ""))
    return [t for t in cleaned.split() if t and t not in HONORIFICS]


def token_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    score = jellyfish.jaro_winkler_similarity(a, b)
    ma, mb = jellyfish.metaphone(a), jellyfish.metaphone(b)
    na, nb = jellyfish.nysiis(a), jellyfish.nysiis(b)
    if (len(ma) >= 2 and ma == mb) or (len(na) >= 3 and na == nb):
        return max(score, PHONETIC_SCORE)
    short, long_ = sorted((a, b), key=len)
    if long_.startswith(short) and len(long_) - len(short) >= 3:
        # Jaro-Winkler rewards a shared prefix: "priya" vs "priyanka" scores 0.93 but is a
        # different name. A much longer name that only extends the record is not a match.
        score = min(score, PREFIX_EXTENSION_CAP)
    return score


def match_name(
    expected: str, heard: str, threshold: float = 0.85, *, strict: bool = False
) -> NameResult:
    exp_original = [t for t in re.split(r"\s+", expected.strip()) if t]
    exp = tokens(expected)
    got = tokens(heard)
    if not exp:
        raise ValueError("expected name is empty")
    required_idx = [0] if len(exp) == 1 else [0, len(exp) - 1]
    if "".join(got) in {"".join(exp), "".join(exp[i] for i in required_idx)}:
        # "Mary Ann Smith" and "Maryann Smith" are the same letters.
        return NameResult(verdict=NameVerdict.MATCH, score=1.0)
    if len(got) < len(required_idx):
        return NameResult(verdict=NameVerdict.INCOMPLETE, score=0.0, weak=[])

    unused = list(got)
    sims: list[tuple[int, float]] = []
    for i in required_idx:
        best_j, best = max(
            ((j, token_similarity(exp[i], g)) for j, g in enumerate(unused)), key=lambda p: p[1]
        )
        unused.pop(best_j)
        sims.append((i, best))

    if strict:
        threshold = 1.0
    score = min(s for _, s in sims)
    # map folded tokens back to the record's own spelling for the spelling prompt
    original = [t for t in exp_original if tokens(t)]
    weak = [original[i] if i < len(original) else exp[i] for i, s in sims if s < threshold]
    verdict = NameVerdict.MATCH if score >= threshold else NameVerdict.SPELL
    return NameResult(verdict=verdict, score=round(score, 3), weak=weak)


def match_spelled(expected: str, spelled: str) -> bool:
    """Spelled letters ("S H A R M A", "S as in Sierra, H, A, R, M as in Mike, A") equal the
    record, ignoring case and gaps."""
    target = letters(expected)
    if not target:
        return False
    if target == letters(spelled):
        return True
    words = parse_spelling(latest_value(spelled)) or parse_spelling(spelled)
    return bool(words) and target == "".join(words)


# ---------------------------------------------------------------- a name inside a sentence

_INTROS = tuple(
    tuple(p.split())
    for p in (
        "my full name is", "my complete name is", "my first and last name is", "my name is",
        "my names", "my name would be", "the full name is", "the name is", "full name is",
        "name is", "it would be", "that would be", "it should be", "it is", "its", "this is",
        "that is", "thats", "i am", "im", "you can call me", "call me", "my last name is",
        "my first name is", "the last name is", "the first name is", "last name is",
        "first name is", "last name", "first name",
    )
)  # fmt: skip
_LEADS = FILLERS | frozenset(
    "oh well so yes yeah yep sure ok okay hi hello hey please alright right no nope sorry".split()
)
_TAILS = FILLERS | frozenset("please thanks speaking here sir maam".split())
_NOT_NAME = frozenset(
    "a an the and or of to for in on at with what who why how when where is are was were be been "
    "do does did could should would will can my your his her our their me you he she they we it "
    "i this that these those name names first last full spell spelled spelling letter letters "
    "phone number address email customer account sales agent verification thank thanks repeat say "
    "said again wait minute just something anything nothing maybe know think guess husband wife "
    "son daughter father mother dad mom brother sister friend boss calling behalf not".split()
)
_NOT_X_BUT = re.compile(r"^\W*(?:it's |its |i'm |i am |that's )?not [^,.;]+[,.;]\s*", re.IGNORECASE)


def said_name(text: str, record: str = "") -> str | None:
    """The name in "Sorry, I meant Tony Stark" -> "Tony Stark"; None when the words are not
    simply a name ("I'm not Tony Stark", "Tony Stark is my husband").

    A word of the record's own name is always allowed ("Will", "An", "Do" are names too)."""
    text = _NOT_X_BUT.sub("", latest_value(text))
    words = plain(text).replace("'", "").split()
    own = set(tokens(record))
    while words:
        intro = next((p for p in _INTROS if tuple(words[: len(p)]) == p), None)
        if intro:
            words = words[len(intro) :]
        elif words[0] in _LEADS and words[0] not in own:
            words = words[1:]
        elif words[-2:] == ["thank", "you"]:
            words = words[:-2]
        elif words[-1] in _TAILS and words[-1] not in own:
            words = words[:-1]
        else:
            break
    named = [w for w in words if w not in HONORIFICS]
    if not 1 <= len(named) <= 5:
        return None
    blocked = {w.replace("'", "") for w in NEGATING} | _NOT_NAME
    if any(w.isdigit() or (w in blocked and w not in own) for w in named):
        return None
    if parse_spelling(" ".join(named)) and "".join(named) not in "".join(tokens(record)):
        return None  # letters said one by one are a spelling, not a spoken name
    return " ".join(w.capitalize() for w in named)
