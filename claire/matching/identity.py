"""Local checks for phone, email and date of birth (no TPV API call)."""

from __future__ import annotations

import re

from dateutil import parser as dateparser

from claire.matching.email import email_from_speech
from claire.matching.numbers import number_runs, spoken_digits
from claire.matching.spelling import NATO
from claire.speech import alnum, clean_id

_EMAIL_WORDS = [
    (r"\s+at\s+", "@"),
    (r"\s+dot\s+", "."),
    (r"\s+underscore\s+", "_"),
    (r"\s+dash\s+", "-"),
    (r"\s+hyphen\s+", "-"),
    (r"\s+plus\s+", "+"),
]


_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}  # fmt: skip
_EMAIL_DIGITS = r"(?<![a-z])(" + "|".join(_NUMBER_WORDS) + r")(?![a-z])"


def phone_digits(value: str) -> str:
    """Digits in the order said: groups, "double five", "fifty five", "one eight hundred"."""
    return spoken_digits(value)


def match_phone(record: str, heard: str) -> bool:
    """Equal on the last 10 digits (ignores spaces and words like 'double'). Anything said in
    front of them must be a country or trunk prefix, not other digits."""
    full, said = phone_digits(record), phone_digits(heard)
    number = full[-10:]
    if len(number) < 7 or not said.endswith(number):
        return False
    code = full[: -len(number)] or "1"
    return said[: -len(number)] in {"", "0", "1", code, f"00{code}", f"011{code}"}


def normalize_email(value: str) -> str:
    v = " " + value.strip().lower() + " "
    for pattern, repl in _EMAIL_WORDS:
        v = re.sub(pattern, repl, v)
    # "parker seven" -> "parker7". Only whole number words: "o"/"oh" are letters when spelled.
    v = re.sub(_EMAIL_DIGITS, lambda m: _NUMBER_WORDS[m.group(1)], v)
    return re.sub(r"\s+", "", v)


def match_email(record: str, heard: str) -> bool:
    target = normalize_email(record)
    return target == normalize_email(heard) or target == email_from_speech(heard)


def match_dob(record: str, heard: str) -> bool:
    """Same calendar date in any common spoken/written format. Unparseable -> False."""
    try:
        a = dateparser.parse(record, fuzzy=True).date()
        b = dateparser.parse(heard, fuzzy=True).date()
    except (ValueError, OverflowError, TypeError):
        return False
    return a == b


def match_account(record: str, heard: str) -> bool:
    """Account numbers: same letters and digits, ignoring dashes, spaces and case.
    Spoken digit words are understood ("five six three ...")."""
    target = alnum(record)
    if not target:
        return False
    spoken = clean_id(heard, re.compile(r"^[A-Z0-9]+$")) or heard
    return target in {alnum(spoken), alnum(account_from_speech(heard))}


def account_from_speech(text: str) -> str:
    """The account number in "my account number is five six three two, A as in Alpha" ->
    "5632A". Words are left out; letters, digits and codes written together are kept."""
    pieces: list[tuple[int, str]] = [
        (run.start, run.digits) for run in number_runs(text, hundreds=True)
    ]
    taken = [(run.start, run.end) for run in number_runs(text, hundreds=True)]
    after_as_in = False
    words = list(re.finditer(r"[A-Za-z0-9]+", re.sub(r"['’](?=\w)", "_", text)))
    words = [m for m in words if text[m.start() - 1 : m.start()] not in ("'", "’")]
    for i, m in enumerate(words):
        word = m.group(0)
        if after_as_in:
            after_as_in = False
            continue
        if any(a <= m.start() < b for a, b in taken):
            continue
        following = [w.group(0).lower() for w in words[i + 1 : i + 3]]
        if word.lower() == "as" and following[:1] == ["in"]:
            continue
        if word.lower() == "in" and i and words[i - 1].group(0).lower() == "as":
            after_as_in = True
            continue
        if any(c.isdigit() for c in word) or (len(word) <= 4 and word.isupper() and word != "I"):
            pieces.append((m.start(), word.upper()))
        elif len(word) == 1 and word.lower() not in ("a", "i"):
            pieces.append((m.start(), word.upper()))
        elif word.lower() in ("a", "i") and following == ["as", "in"]:
            pieces.append((m.start(), word.upper()))
        elif word.lower() in NATO:
            pieces.append((m.start(), NATO[word.lower()].upper()))
    return "".join(piece for _start, piece in sorted(pieces))
