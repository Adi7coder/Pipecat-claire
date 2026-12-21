"""Letters said one by one -> words. Used for names; the letters are never guessed.

Understands "S T A R K", "s-t-a-r-k", "S as in Sam", "Sierra Tango", "double L", "capital S",
"T O N Y space S T A R K", and a word followed by its own letters ("Stark, S T A R K").
"""

from __future__ import annotations

import re
import unicodedata

NATO = {
    word: word[0]
    for word in (
        "alpha alfa bravo charlie delta echo foxtrot golf hotel india juliet juliett kilo lima "
        "mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu"
    ).split()
}
LETTER_NAMES = {
    "bee": "b", "cee": "c", "see": "c", "sea": "c", "dee": "d", "eff": "f", "gee": "g",
    "jay": "j", "kay": "k", "el": "l", "ell": "l", "em": "m", "en": "n", "pee": "p", "cue": "q",
    "queue": "q", "ar": "r", "are": "r", "ess": "s", "tee": "t", "tea": "t", "you": "u",
    "vee": "v", "ex": "x", "why": "y", "zee": "z", "zed": "z", "eye": "i", "ay": "a", "oh": "o",
}  # fmt: skip
_SKIP = frozenset(
    "capital uppercase lowercase letter please thanks um uh er erm ah hmm then and".split()
)
_LEADS = frozenset(
    "it it's its is that's thats my first last full name yes yeah sure okay ok so well spelled "
    "spelling spell the surname sorry actually no i mean meant".split()
)


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").replace("’", "'"))
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower()


def letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", fold(text))


def parse_spelling(text: str) -> list[str] | None:
    """["tony", "stark"], or None when the caller did not spell. Words are split only where
    the caller said "space" or grouped the letters ("T-O-N-Y S-T-A-R-K")."""
    tokens: list[str] = []
    for raw in re.split(r"[\s,;:/]+", fold(text)):
        raw = raw.strip(".!?\"'")
        if re.fullmatch(r"[a-z](?:[-.][a-z])+", raw):
            tokens += ["|", *re.split(r"[-.]", raw), "|"]
        elif raw:
            tokens.append(raw)
    groups: list[list[str]] = [[]]
    single = sum(len(t) == 1 and t.isalpha() for t in tokens)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        ahead, after, example = [*tokens[i + 1 : i + 4], "", "", ""][:3]
        step = 1
        if token in ("|", "space"):
            groups.append([])
        elif token in ("double", "triple") and (letter := _letter(ahead)):
            groups[-1] += [letter] * (2 if token == "double" else 3)
            step = 2
        elif len(token) == 1 and token.isalpha():
            groups[-1].append(token)
            if ahead == "as" and after == "in":
                if example[:1] != token:
                    return None  # "M as in Nancy": do not pick one
                step = 4
            elif ahead in ("for", "like") and len(after) > 1:
                if after[:1] != token:
                    return None
                step = 3
            elif NATO.get(ahead) == token:
                step = 2
        elif _spelled_next(tokens, i + 1).startswith(token) and len(token) > 1:
            groups.append([])  # "Stark, S T A R K"
        elif len(token) > 1 and "".join(groups[-1]) == token:
            groups.append([])  # "S T A R K, Stark"
        elif token in NATO:
            groups[-1].append(NATO[token])
        elif token in _SKIP:
            pass
        elif not any(groups) and token in _LEADS:
            pass
        elif single >= 3 and token in LETTER_NAMES:
            groups[-1].append(LETTER_NAMES[token])
        else:
            return None
        i += step
    words = ["".join(g) for g in groups if g]
    return words if sum(len(w) for w in words) >= 2 else None


def _letter(token: str) -> str:
    if len(token) == 1 and token.isalpha():
        return token
    return NATO.get(token, "")


def _spelled_next(tokens: list[str], start: int) -> str:
    out = ""
    for token in tokens[start:]:
        if token == "|":
            continue
        if len(token) != 1 or not token.isalpha():
            break
        out += token
    return out
