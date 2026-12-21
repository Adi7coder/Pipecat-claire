"""Address parts in what the caller said, whatever the order.

"Maryland, Elm Road, 21402" and "the ZIP is 21402, the street is Elm Road" give the same parts.
Only what was said is returned: a state is never inferred from a ZIP code or a city.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field

from claire.matching.address import CODES, DIRECTIONS, STATES, SUFFIXES
from claire.matching.numbers import number_runs, zip_run
from claire.matching.utterance import split_correction


class HeardAddress(BaseModel):
    parts: dict[str, str] = Field(default_factory=dict)  # street, unit, city, county, state, ...
    named: list[str] = Field(default_factory=list)  # parts mentioned with no value ("my ZIP")
    house_number: str = ""  # a new number for the same street ("the house number is 465")
    # The same words read another way: five digits before a street name are a house number, or
    # a ZIP code said first ("21401 Crownsville Road"). The caller of this decides which fits.
    other: dict[str, str] = Field(default_factory=dict)


_TYPES = sorted({*SUFFIXES, "pike", "loop", "plaza", "alley", "path", "row", "crossing"})
_TYPE = "(?:" + "|".join(sorted(_TYPES, key=len, reverse=True)) + ")"
_DIRECTION = "(?:" + "|".join(sorted(DIRECTIONS, key=len, reverse=True)) + ")"
_NUMBERED = re.compile(
    rf"\b(?P<number>\d+[a-z]?),?\s+(?!\d+[,\s])(?P<name>(?:(?!\d+\s)[a-z0-9][a-z0-9'.-]*\s+){{0,4}}?)(?P<type>{_TYPE})\b\.?"
    rf"(?:\s+{_DIRECTION}\b\.?(?!\s*(?:dakota|carolina|virginia)))?",
    re.IGNORECASE,
)
_NAMED = re.compile(
    rf"(?P<name>(?:\b[a-z0-9][a-z0-9'.-]*\s+){{1,5}}?)(?P<type>{_TYPE})\b\.?", re.IGNORECASE
)
_HOUSE = re.compile(
    r"\b(?:house|building|street|door) number\b[^0-9]{0,25}?(?P<number>\d+[a-z]?)\b", re.I
)
_UNIT = re.compile(
    r"(?:\b(?:apt|apartment|unit|suite|ste)\b\.?|#)\s*(?:number\s+)?#?(?P<v>\w+)", re.I
)
# A word that cannot be part of a street name: the name starts after the last one of these.
_NOT_STREET = frozenset(
    "the state zip code city county country is and my our new old address to in of it it's its now "
    "should be postal number but not i i'm i've have we live at on street was that's that this "
    "correct everything except by sorry no yes actually wrong same moved from a an".split()
)
_CUES = {
    "street": r"\bstreet(?: address| name)?\b|\bhouse number\b",
    "unit": r"\b(?:apartment|unit)\b",
    "city": r"\b(?:city|town)\b",
    "county": r"\bcounty\b",
    "state": r"\bstate\b",
    "zip": r"\b(?:zip(?: ?code)?|postal code|post ?code)\b",
    "country": r"\bcountry\b",
}
_PLACE = (
    r"\s+(?:(?:is|to|should be|as|now|changed to|has changed to|it's|it is|its|called)\s+)+"
    r"(?P<v>[a-z][a-z.'-]*(?:\s+[a-z][a-z.'-]*){0,2}?)"
    r"(?=\s*(?:[,.;!?]|$|\band\b|\bthe\b|\bstate\b|\bzip\b|\bcounty\b|\bcity\b|\d))"
)
_PLACES = {
    part: re.compile(rf"\b{part}\b{_PLACE}", re.IGNORECASE)
    for part in ("city", "county", "country")
}
_COUNTY_BEFORE = re.compile(r"\b(?P<v>[A-Z][a-z]+(?: [A-Z][a-z]+)?) County\b")
_STATE_NAMES = re.compile(
    r"\b(?:" + "|".join(sorted(map(re.escape, STATES), key=len, reverse=True)) + r")\b", re.I
)
_STATE_CODES = re.compile(r"\b(?:" + "|".join(sorted(CODES)) + r")\b")  # capitals only
_NEGATED = re.compile(r"\b(?:not|isn't|instead of|rather than)\s+(?:in\s+|the\s+)?$", re.I)


def hear_address(text: str, asking: str | None = None) -> HeardAddress:
    """Parts said in `text`. `asking`: the one part Claire just asked for, so a bare
    "Baltimore" can be read as that part. After "sorry, I meant ..." the later value wins."""
    before, after = split_correction(text)
    if not after:
        return _hear(text, asking)
    first, last = _hear(before, asking), _hear(after, asking)
    if not last.parts and not last.house_number:
        return _hear(text, asking)
    return HeardAddress(
        parts={**first.parts, **last.parts},
        named=[p for p in last.named if p not in last.parts],
        house_number=last.house_number,
        other={**first.parts, **last.other} if last.other else {},
    )


def _hear(text: str, asking: str | None) -> HeardAddress:
    raw = " ".join(unicodedata.normalize("NFKC", text or "").replace("’", "'").split())
    raw = _digits_written(raw)
    out = HeardAddress()
    rest = raw

    def take(span: tuple[int, int]) -> None:
        nonlocal rest
        rest = rest[: span[0]] + " " * (span[1] - span[0]) + rest[span[1] :]

    if unit := _UNIT.search(rest):
        out.parts["unit"] = _title(unit.group(0).strip())
        take(unit.span())
    street_end = _street(out, rest, take)
    if "street" not in out.parts and (number := _HOUSE.search(rest)):
        out.house_number = number["number"]
        take(number.span())
    states = sorted(
        [(m.start(), m.end()) for m in _STATE_NAMES.finditer(rest)]
        + [(m.start(), m.end()) for m in _STATE_CODES.finditer(rest)]
    )
    states = [s for s in states if not _NEGATED.search(rest[: s[0]])]
    if (
        asking == "state"
        and not states
        and (m := re.fullmatch(r"\W*([a-z])\W*([a-z])\W*", rest, re.I))
    ):
        code = (m[1] + m[2]).upper()  # "M D"
        if code in CODES:
            out.parts["state"] = code
    found_zip = zip_run(rest)
    marks = [s[0] for s in states] + ([found_zip.start] if found_zip else [])
    if found_zip:
        out.parts["zip"] = found_zip.digits
    if states:
        said = rest[states[-1][0] : states[-1][1]]
        out.parts["state"] = said if said.isupper() else _title(said)
    _places(out, rest, street_end, marks, asking)
    if len(states) > 1 and street_end is not None and "city" not in out.parts:
        city = states[-2]  # "New York, New York 10001"
        if city[0] >= street_end and not re.search(r"\w", rest[city[1] : states[-1][0]]):
            out.parts["city"] = _title(rest[city[0] : city[1]])
    number, _, name = out.parts.get("street", "").partition(" ")
    if number.endswith(",") and name:
        number = number[:-1]
        if "zip" not in out.parts and len(number) == 5:  # "21401, Crownsville Road"
            out.parts.update(street=name, zip=number)
        else:  # "123, Main Street"
            out.parts["street"] = f"{number} {name}"
    elif "zip" not in out.parts and re.fullmatch(r"\d{5}", number) and name:
        out.other = {**out.parts, "street": name, "zip": number}
    if "state" not in out.parts:  # "Maryland Crownsville Road": the state said just before it
        base = out.other or out.parts
        street = base.get("street", "")
        if (state := _STATE_NAMES.match(street)) and len(street[state.end() :].split()) > 1:
            out.other = {
                **base,
                "street": street[state.end() :].strip(),
                "state": state.group(0),
            }
    out.named = [
        part
        for part, cue in _CUES.items()
        if part not in out.parts
        and re.search(cue, rest, re.I)
        and not (part == "street" and out.house_number)
    ]
    return out


def _street(out: HeardAddress, rest: str, take) -> int | None:
    """The street line, with or without a house number. Returns where it ends."""
    for found in _NUMBERED.finditer(rest):
        if _NEGATED.search(rest[: found.start()]):
            continue
        words = [w.strip(".'").lower() for w in found["name"].split()]
        if words and not set(words) & _NOT_STREET:
            out.parts["street"] = _title(found.group(0).rstrip(". "))
            take(found.span())
            return found.end()
    for found in _NAMED.finditer(rest):
        words = found["name"].split()
        keep: list[str] = []
        for word in words:
            keep = [] if word.strip(".'").lower() in _NOT_STREET else [*keep, word]
        if not keep or (keep[0].isdigit() and len(keep) == 1):
            continue
        start = found.end("name") - len(" ".join(keep)) - 1
        if _NEGATED.search(rest[:start]):
            continue
        out.parts["street"] = _title(f"{' '.join(keep)} {found['type']}")
        take((max(found.start(), start), found.end()))
        return found.end()
    return None


def _places(
    out: HeardAddress, rest: str, street_end: int | None, marks: list[int], asking: str | None
) -> None:
    for part, pattern in _PLACES.items():
        if (cued := pattern.search(rest)) and _is_place(cued["v"], part):
            out.parts[part] = _title(cued["v"])
    if "county" not in out.parts and (before := _COUNTY_BEFORE.search(rest)):
        out.parts["county"] = before["v"]
    if "city" not in out.parts and street_end is not None:
        # "789 Pine Road, Baltimore, Maryland 21201": what stands between street and state.
        following = [m for m in marks if m >= street_end]
        between = rest[street_end : min(following)] if following else ""
        words = re.findall(r"[A-Za-z][A-Za-z'.-]*", between)
        if 1 <= len(words) <= 3 and not {w.lower() for w in words} & _NOT_STREET:
            out.parts["city"] = _title(" ".join(words))
    if asking in ("city", "county", "country") and not out.parts:
        words = [
            w for w in re.findall(r"[A-Za-z][A-Za-z'.-]*", rest) if w.lower() not in _NOT_STREET
        ]
        if 1 <= len(words) <= 3:
            out.parts[asking] = _title(" ".join(words))


def _is_place(value: str, part: str) -> bool:
    words = value.lower().split()
    return bool(words) and not set(words) & (_NOT_STREET | {"wrong", "right", part})


def _digits_written(text: str) -> str:
    """ "one two three Main Street ... two one four zero one" -> "123 Main Street ... 21401".
    Numbers already written as digits stay as they are. A ZIP code said right before a house
    number, or right after another number, is written as its own number."""
    out, at = "", 0
    for run in number_runs(text):
        said = text[run.start : run.end]
        if not re.search(r"[A-Za-z]", said):
            continue
        digits = run.digits
        if len(digits) in (5, 9):
            pass
        elif len(digits) > 5 and _NUMBERED.match(f"1{text[run.end :]}"):
            digits = f"{digits[:5]} {digits[5:]}"  # "two one four zero one, one two Elm Road"
        else:
            for k in range(1, len(run.groups)):
                tail = "".join(g[0] for g in run.groups[k:])
                if len(tail) in (5, 9):
                    digits = f"{digits[: -len(tail)]} {tail}"
                    break
        out += text[at : run.start] + digits
        at = run.end
    return out + text[at:]


def _title(value: str) -> str:
    return " ".join(
        w
        if any(c.isdigit() for c in w) or (w.isupper() and len(w) <= 2)
        else w[:1].upper() + w[1:].lower()
        for w in value.strip(" .,'-").split()
    )
