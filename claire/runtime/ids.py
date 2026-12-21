"""Turn a caller's own words into an ID. The LLM argument is not trusted."""

from __future__ import annotations

import re

_AS_IN = re.compile(r"\b([a-z])\s+as\s+in\s+[a-z]+\b", re.IGNORECASE)
_SPLIT = re.compile(r"[^a-z0-9]+")

# ICAO spelling alphabet. "o"/"oh" stay digits; "oscar" is the letter O.
_NATO = {
    "alpha": "A",
    "bravo": "B",
    "charlie": "C",
    "delta": "D",
    "echo": "E",
    "foxtrot": "F",
    "golf": "G",
    "hotel": "H",
    "india": "I",
    "juliet": "J",
    "kilo": "K",
    "lima": "L",
    "mike": "M",
    "november": "N",
    "oscar": "O",
    "papa": "P",
    "quebec": "Q",
    "romeo": "R",
    "sierra": "S",
    "tango": "T",
    "uniform": "U",
    "victor": "V",
    "whiskey": "W",
    "xray": "X",
    "yankee": "Y",
    "zulu": "Z",
}

# "o" and "oh" are digits on this path. A letter is "A as in apple" or a bare letter.
_DIGIT_WORDS = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "to": "2",
    "too": "2",
    "three": "3",
    "four": "4",
    "for": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_REPEAT = {"double": 2, "triple": 3}
_TEENS = {
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
}
_TENS = {
    "twenty": "2",
    "thirty": "3",
    "forty": "4",
    "fifty": "5",
    "sixty": "6",
    "seventy": "7",
    "eighty": "8",
    "ninety": "9",
}
# Conversation around an ID. Without this list "and then 235" would become "ANDTHEN235".
_NOISE = frozenset(
    "and then so well sorry yes yeah yep right please thanks thank you it that thats this be "
    "would hmm mm er erm ah oh no nope actually wait mean meant code reads read here".split()
) - {"oh"}
# Not an ID token, and not a filler for the 60% check ("the client id is 161" stays 50%).
_SKIP = frozenset({"is"})
_FILLERS = frozenset(
    {
        "its",
        "my",
        "the",
        "number",
        "lead",
        "reference",
        "agent",
        "id",
        "client",
        "um",
        "uh",
        "okay",
        "ok",
    }
)
_ZERO_WORDS = frozenset({"zeros", "zeroes"})
_MAYBE_WORDS = frozenset({"o", "oh", "to", "too", "for"})

# "That's it.", "Done.", "That's the full number.": the rep says the ID is complete. Never
# required; it only ends the wait early.
_COMPLETE = (
    r"(?:that's it|thats it|that is it|that's all|thats all|that is all|that's everything|"
    r"that(?:'s| is|s) (?:all of it|the end)|"
    r"that(?:'s| is|s) the (?:whole|full|complete|entire) (?:thing|(?:reference )?number|id|"
    r"(?:lead )?reference)|i'm done|im done|i am done|all done|done|"
    r"end of (?:the )?(?:number|id|reference))"
)
_COMPLETE_TAIL = re.compile(rf"[\s,.;:!-]*\b{_COMPLETE}[\s.!]*$", re.IGNORECASE)
_RESTART = re.compile(
    r"\b(?:start(?:ing)? (?:again|over)|from the (?:beginning|start|top)|scratch that|"
    r"let me (?:start|begin|say it|say that|repeat it|repeat that|give it) (?:again|over)|"
    r"let me repeat(?: it| that)?)\b[\s,.:;!-]*",
    re.IGNORECASE,
)


def split_completion(text: str) -> tuple[str, bool]:
    """("1010 0000 235", True) for "1010 0000 235, that's it." """
    folded = text.replace("’", "'")
    body = _COMPLETE_TAIL.sub("", folded)
    return (body, True) if body != folded else (text, False)


def after_restart(text: str) -> tuple[str, bool]:
    """Only what follows "let me start again". The flag says the earlier digits are void."""
    marks = list(_RESTART.finditer(text))
    return (text[marks[-1].end() :], True) if marks else (text, False)


def is_id_filler(text: str) -> bool:
    """A sound between groups of digits ("um, okay"), not a word to the agent."""
    words = [w for w in _SPLIT.split(text.replace("'", "").casefold()) if w]
    return bool(words) and all(w in _NOISE or w in {"um", "uh", "okay", "ok"} for w in words)


MIN_ID_LENGTH = {"client": 1, "agent": 3, "lead": 3}
MAX_ID_LENGTH = {"client": 12, "agent": 20, "lead": 20}


def normalize_spoken_id(text: str, kind: str) -> str:
    """Digits, letters, and "N zeros" from the caller's words. Fillers are dropped.

    ``kind`` is ``client`` (digits only), ``agent``, or ``lead``. "seven zeros"
    is seven zeros; "one zero" stays 10 because "zero" is not plural.
    NATO words and "X as in word" become that letter anywhere in the ID.
    """
    value, _scores = _consume(_scored_tokens(text), kind)
    return value


def align_word_confidence(
    words: list[tuple[str, float]],
    kind: str,
) -> tuple[str, list[float]]:
    """Normalized text plus one score per character, from the word that produced it."""
    tokens: list[tuple[str, float | None]] = []
    for word, score in words:
        for token in _raw_tokens(word):
            tokens.append((token, score))
    return _consume(tokens, kind)


def _scored_tokens(text: str) -> list[tuple[str, float | None]]:
    text, _done = split_completion(text)
    text, _again = after_restart(text)
    cleaned = text.replace("'", "").replace("’", "")
    cleaned = _AS_IN.sub(lambda match: match.group(1), cleaned.casefold())
    return [(token, None) for token in _raw_tokens(cleaned)]


def _raw_tokens(text: str) -> list[str]:
    return [token for token in _SPLIT.split(text.casefold()) if token]


def _consume(tokens: list[tuple[str, float | None]], kind: str) -> tuple[str, list[float]]:
    if kind not in MIN_ID_LENGTH:
        kind = "lead"
    out: list[str] = []
    scores: list[float] = []
    repeat = 1
    index = 0
    while index < len(tokens):
        token, score = tokens[index]
        used = 1.0 if score is None else score
        if token in _FILLERS or token in _SKIP or token in _NOISE:
            index += 1
            continue
        if token in _REPEAT:
            repeat = _REPEAT[token]
            index += 1
            continue
        nxt = tokens[index + 1][0] if index + 1 < len(tokens) else ""
        if kind != "client" and len(token) == 1 and token.isalpha() and nxt == "as":
            second = tokens[index + 2][0] if index + 2 < len(tokens) else ""
            third = tokens[index + 3][0] if index + 3 < len(tokens) else ""
            if second == "in" and third.isalpha():
                _emit(out, scores, token.upper(), used, repeat)
                repeat = 1
                index += 4
                continue
        if kind != "client" and token == "x" and nxt == "ray":
            _emit(out, scores, "X", used, repeat)
            repeat = 1
            index += 2
            continue
        nato = _NATO.get(token)
        if kind != "client" and nato is not None:
            _emit(out, scores, nato, used, repeat)
            repeat = 1
            index += 1
            continue
        if token in _TEENS or token in _TENS:
            unit = _DIGIT_WORDS.get(nxt, "") if token in _TENS and nxt not in _MAYBE_WORDS else ""
            joined = unit not in ("", "0")
            number = _TEENS.get(token) or _TENS[token] + (unit if joined else "0")
            _emit(out, scores, number, used, repeat)
            repeat = 1
            index += 2 if joined else 1
            continue
        count = _DIGIT_WORDS.get(token)
        if count is not None and nxt in _ZERO_WORDS and count != "0":
            zero_score = tokens[index + 1][1]
            run_score = used if zero_score is None else min(used, zero_score)
            zeros = "0" * int(count)
            out.append(zeros)
            scores.extend([run_score] * len(zeros))
            repeat = 1
            index += 2
            continue
        if count is not None:
            _emit(out, scores, count, used, repeat)
            repeat = 1
            index += 1
            continue
        if token.isdigit():
            _emit(out, scores, token, used, repeat)
            repeat = 1
            index += 1
            continue
        if kind != "client" and token.isalnum():
            _emit(out, scores, token.upper(), used, repeat)
            repeat = 1
            index += 1
            continue
        repeat = 1
        index += 1
    return "".join(out), scores


def _emit(out: list[str], scores: list[float], piece: str, score: float, repeat: int) -> None:
    if repeat > 1 and piece:
        piece = piece[0] * repeat + piece[1:]
    out.append(piece)
    scores.extend([score] * len(piece))
