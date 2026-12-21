"""Email addresses said aloud -> the address, or None when what was said is not a full address.

Understands a natural address ("tony dot stark at example dot com"), letters one by one,
symbols, digits, "double t", "S as in Sam" and one-character fixes to an address the caller
already gave ("the third letter is s", "not m, n", "it's a dash, not an underscore").
Characters are never invented: a missing domain ending stays missing and the result is None.
"""

from __future__ import annotations

import re
import unicodedata

from claire.matching.numbers import _DIGITS, _TEENS, _TENS
from claire.matching.spelling import LETTER_NAMES, NATO
from claire.matching.utterance import split_correction

_VALID = re.compile(
    r"[a-z0-9](?:[a-z0-9._%+-]*[a-z0-9_])?@(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}"
)
_ALIASES = (
    (r"\bunder\s+score\b", "underscore"),
    (r"\bminus(?:\s+sign)?\b", "dash"),
    (r"\bplus\s+sign\b", "plus"),
    (r"\bfull\s+stop\b|\bpoint\b|\bperiod\b", "dot"),
    (r"(?:\bat|@)[\s-]*(?:the)[\s-]*rate\b", "at"),
    (r"\bat\s+(?:the\s+)?(?:sign|symbol)\b", "at"),
    (r"\bg\s+mail\b", "gmail"),
    (r"\bhot\s+mail\b", "hotmail"),
    (r"\bout\s+look\b", "outlook"),
    (r"\bi\s+cloud\b", "icloud"),
)
_INTRO = re.compile(
    r"^(?:(?:yes|yeah|yep|sure|ok|okay|um|umm|uh|no|so|well|it's|it is|its|that's|that is|"
    r"(?:my|the|our) (?:new |correct )?e-?mail(?: address)? (?:is|should be)|"
    r"e-?mail(?: address)? is|(?:it )?should be)(?:[\s,.:]+))+",
    re.IGNORECASE,
)
_LEAD_IN = re.compile(
    r"\b(?:it's|it’s|it is|that's|is|should be|to|e-?mail(?: address)?)\b[\s,.:]+", re.IGNORECASE
)
_OUTRO = re.compile(
    r"[\s,.]+(?:please|thanks|thank you|that's it|all (?:lower ?case|one word|together)|"
    r"no spaces?)[\s.!]*$",
    re.IGNORECASE,
)
SYMBOLS = {"at": "@", "dot": ".", "underscore": "_", "dash": "-", "hyphen": "-", "plus": "+"}
_CHARACTERS = re.compile(r"[a-z0-9@._%+-]+")
_IGNORED = frozenset({"um", "umm", "uh", "uhh", "er", "erm", "ah", "hmm", "then", "and", "letter"})


def valid_email(value: str | None) -> bool:
    """One well formed address. Nothing is looked up."""
    return bool(value) and ".." not in value and _VALID.fullmatch(value) is not None


def email_from_speech(text: str | None) -> str | None:
    """The address in `text`. After a self-correction, a full address said last wins."""
    if not text:
        return None
    _before, after = split_correction(text)
    for part in (after, text):
        if not part:
            continue
        # "please change my email to priya at ...": a sentence, so read what follows its last
        # lead-in. "back to school at ..." is short enough to be the address itself.
        starts = [m.end() for m in reversed(list(_LEAD_IN.finditer(part)))]
        said = _INTRO.sub("", part.strip())
        words = [w for w in re.split(r"@|\bat\b", said, maxsplit=1)[0].split() if len(w) > 1]
        for start in [*starts, 0] if len(words) > 3 else [0, *starts]:
            if found := _join(part[start:]):
                return found
    return None


def _join(text: str) -> str | None:
    text = " ".join(unicodedata.normalize("NFKC", text).replace("’", "'").split()).casefold()
    previous = None
    while text != previous:
        previous, text = text, _OUTRO.sub("", _INTRO.sub("", text))
    for pattern, word in _ALIASES:
        text = re.sub(pattern, word, text)
    tokens = [t for t in re.split(r"[\s,]+", text.strip(" .!?")) if t]
    out: list[str] = []
    spelling = _is_spelling(tokens)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        ahead, after, example = [*tokens[i + 1 : i + 4], "", "", ""][:3]
        if token in ("double", "triple") and (one := _character(ahead, spelling)):
            out.append(one * (2 if token == "double" else 3))
            i += 2
            continue
        if len(token) == 1 and token.isalpha() and ahead == "as" and after == "in":
            if example[:1] != token:
                return None
            out.append(token)
            i += 4
            continue
        if token in _TENS:
            unit = _DIGITS.get(ahead, "")
            joined = unit not in ("", "0")
            out.append(_TENS[token] + (unit if joined else "0"))
            i += 2 if joined else 1
            continue
        if token in _IGNORED and spelling:
            i += 1
            continue
        if one := _character(token, spelling):
            out.append(one)
        elif token in _TEENS:
            out.append(_TEENS[token])
        elif re.fullmatch(r"[a-z0-9](?:-[a-z0-9]){2,}", token):
            out.append(token.replace("-", ""))  # letters written "p-r-i-y-a"
        elif _CHARACTERS.fullmatch(token):
            out.append(token)
        else:
            return None
        i += 1
    joined_text = "".join(out).strip(".")
    return joined_text if valid_email(joined_text) else None


def _is_spelling(tokens: list[str]) -> bool:
    """Mostly single characters: then "mike" is the letter M, otherwise it is a name."""
    said = [t for t in tokens if t not in SYMBOLS]
    singles = sum(len(t) == 1 or t in NATO for t in said)
    return singles >= 3 and singles * 2 >= len(said)


def _character(token: str, spelling: bool) -> str:
    if len(token) == 1 and re.fullmatch(r"[a-z0-9@._+-]", token):
        return token
    if token in SYMBOLS:
        return SYMBOLS[token]
    if token == "oh":
        return "o"  # a zero in an address is said "zero"; "o"/"oh" is the letter
    if token in _DIGITS:
        return _DIGITS[token]
    return NATO.get(token, "") if spelling else ""


# ------------------------------------------------ fixing one character of a given address

_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "last": -1,
}  # fmt: skip
_LEAD = re.compile(
    r"^(?:(?:no|nope|sorry|actually|oh|um|uh|wait|well|so|okay|ok|just|please)\b[\s,]*|"
    r"(?:that's|that is|it's|it is) (?:not (?:right|correct)|wrong|incorrect)\b[\s,]*)+"
)
_UNIT = r"[a-z0-9@._+-]+(?: [a-z0-9@._+-]+){0,3}?"
_ART = r"(?:an? |the )?(?:letter |number |digit )?"
_ORD = "(?P<ord>" + "|".join(_ORDINALS) + ")"
_BE = r"(?:is|should be|needs to be|must be)"
_PATTERNS = (
    ("replace", rf"(?:it's |it is )?not {_ART}(?P<old>{_UNIT}) ?,? ?(?:but |no )?"
                rf"(?:it's|it is|it should be|should be|,) {_ART}(?P<new>{_UNIT})"),
    ("replace", rf"(?:it's |it is |it should be |should be )?{_ART}(?P<new>{_UNIT}) (?:, )?"
                rf"(?:not|instead of|rather than) {_ART}(?P<old>{_UNIT})"),
    ("replace", rf"(?:replace|change|swap) (?:the )?(?P<old>{_UNIT}) (?:with|to|for) "
                rf"{_ART}(?P<new>{_UNIT})"),
    ("position", rf"(?:the )?{_ORD} (?:letter|character|digit|one) {_BE} {_ART}(?P<new>{_UNIT})"),
    ("occurrence", rf"(?:the )?{_ORD} (?P<old>\S+) {_BE} {_ART}(?P<new>{_UNIT})"),
    ("insert", rf"(?:there's|there is|there should be|you missed|add|put|insert) {_ART}"
               rf"(?P<new>{_UNIT}) (?P<rel>before|after) (?:the )?(?P<anchor>{_UNIT})"),
    ("delete", rf"(?:remove|delete|drop|there's no|there is no) (?:the |an? )?(?P<old>{_UNIT})"),
    ("domain", rf"(?:the )?(?:domain|part after the at|ending) {_BE} (?:at )?(?P<new>{_UNIT})"),
)  # fmt: skip
_COMPILED = tuple((op, re.compile(pattern)) for op, pattern in _PATTERNS)


def fix_email(current: str | None, text: str) -> str | None:
    """`current` with the one change the caller described, or None when it is not such a change,
    the place is not unique, or the result is not a valid address. The caller then hears it read
    back in full, so a misheard fix is never sent."""
    if not valid_email(current):
        return None
    said = " ".join(unicodedata.normalize("NFKC", text or "").replace("’", "'").casefold().split())
    said = " ".join(re.sub(r"[,;:!?]+|\.+(?=\s|$)", " , ", said).split())
    said = re.sub(r"\s*,?\s*\b(?:please|thanks|thank you)$", "", _LEAD.sub("", said)).strip(" ,")
    for op, pattern in _COMPILED:
        found = pattern.fullmatch(said)
        if not found:
            continue
        fixed = _apply(current, op, found.groupdict())
        if fixed and fixed != current and valid_email(fixed):
            return fixed
    return None


def _characters(words: str | None) -> str:
    """ "m as in mike" / "underscore" / "double t" / "gmail" -> the characters."""
    tokens = [t for t in (words or "").split() if t != ","]
    out, i = "", 0
    while i < len(tokens):
        token = tokens[i]
        if token in ("double", "triple") and i + 1 < len(tokens):
            one = _characters(tokens[i + 1])
            if len(one) != 1:
                return ""
            out += one * (2 if token == "double" else 3)
            i += 2
            continue
        if len(token) == 1 and tokens[i + 1 : i + 3] == ["as", "in"]:
            if tokens[i + 3 : i + 4] and tokens[i + 3][0] != token:
                return ""
            out += token
            i += 4
            continue
        single = _character(token, True) or LETTER_NAMES.get(token, "")
        if single:
            out += single
        elif _CHARACTERS.fullmatch(token):
            out += token
        else:
            return ""
        i += 1
    return out


def _apply(current: str, op: str, values: dict[str, str | None]) -> str | None:
    local, _, domain = current.partition("@")
    old, new = _characters(values.get("old")), _characters(values.get("new"))
    if op == "domain":
        ending = new if "." in new else ".".join([new, *domain.split(".")[1:]])
        return f"{local}@{ending}" if new else None
    if op == "position":
        index = _ORDINALS[values["ord"] or ""]
        at = len(local) - 1 if index == -1 else index - 1
        if len(new) != 1 or not 0 <= at < len(local):
            return None
        return f"{local[:at]}{new}{local[at + 1 :]}@{domain}"
    if op == "insert":
        anchor = _characters(values.get("anchor"))
        at = _only(local, anchor)
        if at is None or not new:
            return None
        at += len(anchor) if values.get("rel") == "after" else 0
        return f"{local[:at]}{new}{local[at:]}@{domain}"
    if op != "delete" and not new:
        return None
    if op == "occurrence":
        places = [m.start() for m in re.finditer(re.escape(old), local)] if old else []
        index = _ORDINALS[values["ord"] or ""]
        if not places or (index > len(places)):
            return None
        at = places[-1] if index == -1 else places[index - 1]
        return f"{local[:at]}{new}{local[at + len(old) :]}@{domain}"
    scope = local if len(old) == 1 else current
    at = _only(scope, old)
    if at is None:
        return None
    replacement = "" if op == "delete" else new
    return current[:at] + replacement + current[at + len(old) :]


def _only(text: str, part: str) -> int | None:
    """The one place `part` is in `text`. None when absent or said more than once."""
    if not part or text.count(part) != 1:
        return None
    return text.index(part)
