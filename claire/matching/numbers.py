"""Numbers the way people say them, as digits. Pure text in, digits out; nothing is guessed.

"two one four, oh one", "21 401" and "twenty one four oh one" are each the run "21401":
punctuation between the parts does not split a run, any other word does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_DIGITS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}  # fmt: skip
# Words that are digits only between other digits ("six two to oh one"), else words.
_MAYBE_DIGITS = {"o": "0", "to": "2", "too": "2", "for": "4"}
_TEENS = {
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
}  # fmt: skip
_TENS = {
    "twenty": "2", "thirty": "3", "forty": "4", "fifty": "5", "sixty": "6",
    "seventy": "7", "eighty": "8", "ninety": "9",
}  # fmt: skip
_REPEATS = {"double": 2, "triple": 3}

Group = tuple[str, int, int]  # digits, start, end in the text


@dataclass(frozen=True)
class Run:
    """Digits said together, and where they sit in the text."""

    groups: tuple[Group, ...]

    @property
    def digits(self) -> str:
        return "".join(g[0] for g in self.groups)

    @property
    def start(self) -> int:
        return self.groups[0][1]

    @property
    def end(self) -> int:
        return self.groups[-1][2]


def number_runs(text: str, *, hundreds: bool = False) -> list[Run]:
    """Runs of digits in the order said. `hundreds`: "one eight hundred" is 1800 (phone and
    account numbers only: in a year or a ZIP code the word means something else)."""
    words = [(m.group(0).lower(), m.start(), m.end()) for m in _WORD.finditer(text)]
    tokens: list[tuple[str | None, int, int, bool]] = []  # digits, start, end, maybe a word
    i = 0
    while i < len(words):
        word, start, end = words[i]
        after = words[i + 1][0] if i + 1 < len(words) else ""
        value, maybe = None, False
        if word.isdigit():
            value = word
        elif word in _DIGITS:
            value = _DIGITS[word]
        elif word in _TEENS:
            value = _TEENS[word]
        elif word in _TENS:
            value = _TENS[word] + "0"
            if _DIGITS.get(after, "0") != "0":
                value, end, i = _TENS[word] + _DIGITS[after], words[i + 1][2], i + 1
        elif word in _REPEATS and (
            digit := _DIGITS.get(after)
            or _MAYBE_DIGITS.get(after)
            or (after if len(after) == 1 and after.isdigit() else "")
        ):
            value, end, i = digit * _REPEATS[word], words[i + 1][2], i + 1
        elif word in _MAYBE_DIGITS:
            value, maybe = _MAYBE_DIGITS[word], True
        elif hundreds and word == "hundred" and tokens and tokens[-1][0] is not None:
            value = "00"
        tokens.append((value, start, end, maybe))
        i += 1

    def sure(j: int) -> bool:
        return 0 <= j < len(tokens) and tokens[j][0] is not None and not tokens[j][3]

    runs: list[Run] = []
    groups: list[Group] = []
    for j, (value, start, end, maybe) in enumerate(tokens):
        if value is not None and (not maybe or (sure(j - 1) and sure(j + 1))):
            groups.append((value, start, end))
            continue
        if groups:
            runs.append(Run(tuple(groups)))
            groups = []
    if groups:
        runs.append(Run(tuple(groups)))
    return runs


def zip_run(text: str) -> Run | None:
    """The last five (or nine) digits said together. A number said just before the ZIP code
    ("apartment 4, 21401") is left off: the ZIP code is the end of its run. A value the caller
    rules out ("not 21401") is skipped."""
    for run in reversed(number_runs(text)):
        for k in range(len(run.groups)):
            tail = Run(run.groups[k:])
            if len(tail.digits) in (5, 9) and not _ruled_out(text, tail.start):
                return tail
        for group in reversed(run.groups):  # "21401, 123 Main Street": written on its own
            alone = Run((group,))
            if len(group[0]) == 5 and not _ruled_out(text, alone.start):
                return alone
    return None


def _ruled_out(text: str, start: int) -> bool:
    return bool(re.search(r"\b(?:not|isn't|instead of|rather than)\s+$", text[:start], re.I))


def spoken_digits(text: str) -> str:
    """Every digit the caller said, in order ("two one seven, triple five, oh one two three").
    A lone "oh" next to real digits is the word, not a zero ("oh, it's 217...")."""
    runs = number_runs(text, hundreds=True)
    if any(len(run.digits) > 1 for run in runs):
        runs = [r for r in runs if text[r.start : r.end].lower() != "oh"]
    return "".join(run.digits for run in runs)


# -------------------------------------------------------- correcting part of a number

_COUNT = r"(?:one|two|three|four|five|six|[1-6])"
_SEGMENT = re.compile(
    rf"\b(?P<part>first|last|middle)\s+(?:{_COUNT}\s+)?(?:digits?|numbers?|ones?)?\s*"
    r"(?:are|is|should be|should say|need to be|as|:)?\s*(?P<value>.+)$",
    re.IGNORECASE,
)
_NOT_THIS = (
    re.compile(r"\bnot\s+(?P<old>[^,.;]+)[,.;]\s*(?:it's|it is|but)?\s*(?P<new>.+)$", re.I),
    re.compile(r"^(?P<new>.+?)[,.;]?\s+(?:not|instead of|rather than)\s+(?P<old>.+)$", re.I),
)
_MARK = re.compile(
    r"\b(?:sorry|i mean|i meant|no wait|wait|actually|correction|scratch that|my mistake)\b", re.I
)


def corrected_digits(previous: str, text: str) -> str:
    """The number after the caller fixes part of it, or "" when `text` is not a partial fix.

    Only digits the caller said are used: `previous` is their own earlier answer.
    "last four are 0123" | "not 0124, 0123" | "217 555 0124, sorry, 0123".
    """
    marks = list(_MARK.finditer(text))
    if marks:
        before = spoken_digits(text[: marks[-1].start()])
        after = text[marks[-1].end() :]
        previous = before if len(before) >= 7 else previous
        if spoken_digits(after):
            text = after
    if not previous:
        return ""
    if found := _SEGMENT.search(text):
        new = spoken_digits(found["value"])
        if not new or len(new) >= len(previous):
            return ""
        part = found["part"].lower()
        if part == "first":
            return new + previous[len(new) :]
        if part == "last":
            return previous[: -len(new)] + new
        if len(previous) == 10 and len(new) == 3:
            return previous[:3] + new + previous[6:]
        return ""
    for pattern in _NOT_THIS:
        if found := pattern.search(text):
            old, new = spoken_digits(found["old"]), spoken_digits(found["new"])
            if old and new and len(new) < len(previous) and previous.count(old) == 1:
                return previous.replace(old, new)
    new = spoken_digits(text)
    if marks and len(new) >= len(previous):
        return new  # the whole number, said again
    if marks and len(new) >= 2:
        return previous[: -len(new)] + new
    return ""
