"""Address capture in any order, with required parts.

The caller may give the address in one go or in pieces (ZIP first, street later, state alone...).
The LLM extracts whatever parts it heard into Turn.fields; `AddressSlots.merge` keeps the latest
value per part; `check_address` compares the parts heard so far with the record.

Rules (docs/FLOW.md, "Address"):
- Required parts (default): street (house number AND street name), state, zip. A record street
  without a house number ("Maryland Renaissance Festival") needs only the street name.
- Optional parts (unit, city, county) are compared only if given; a mismatch there is flagged but
  never blocks a pass.
- street: house numbers equal; street names equal after normalising suffixes and directions
  ("St" = "Street", "N" = "North"), or Jaro-Winkler >= 0.88. Lead-in words ("it's", "my
  address is", "the") are ignored. A record street with no house number (a named place) also
  matches when its name is said inside a longer answer ("the Maryland Renaissance Festival
  grounds"), word for word or within the same Jaro-Winkler threshold.
  Similar is not equal where it matters: a different direction (N / S), a different street type
  (Street / Avenue) or a different number (5th / 6th) is a mismatch however close the letters are.
- state: two-letter code or full name; zip: first 5 digits.
- A record that has no usable state asks for the county instead, and one with no usable ZIP code
  asks for the city (`requirement`), so a gap in the record never makes the check impossible.
"""

from __future__ import annotations

import re
from enum import StrEnum

import jellyfish
from pydantic import BaseModel, Field

from claire.speech import _DIGIT_WORDS, clean_id

SUFFIXES = {
    "street": "st",
    "st": "st",
    "avenue": "ave",
    "ave": "ave",
    "av": "ave",
    "road": "rd",
    "rd": "rd",
    "boulevard": "blvd",
    "blvd": "blvd",
    "drive": "dr",
    "dr": "dr",
    "lane": "ln",
    "ln": "ln",
    "court": "ct",
    "ct": "ct",
    "place": "pl",
    "pl": "pl",
    "terrace": "ter",
    "ter": "ter",
    "parkway": "pkwy",
    "pkwy": "pkwy",
    "highway": "hwy",
    "hwy": "hwy",
    "circle": "cir",
    "cir": "cir",
    "way": "way",
    "trail": "trl",
    "trl": "trl",
    "square": "sq",
    "sq": "sq",
}
DIRECTIONS = {
    "north": "n",
    "n": "n",
    "south": "s",
    "s": "s",
    "east": "e",
    "e": "e",
    "west": "w",
    "w": "w",
    "northeast": "ne",
    "ne": "ne",
    "northwest": "nw",
    "nw": "nw",
    "southeast": "se",
    "se": "se",
    "southwest": "sw",
    "sw": "sw",
}
ORDINALS = {
    "first": "1st",
    "second": "2nd",
    "third": "3rd",
    "fourth": "4th",
    "fifth": "5th",
    "sixth": "6th",
    "seventh": "7th",
    "eighth": "8th",
    "ninth": "9th",
    "tenth": "10th",
}
STATES = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "district of columbia": "DC",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
}
CODES = set(STATES.values())
PARTS = ("street", "unit", "city", "county", "state", "zip", "country")
# Asked instead when the record itself has no usable value for the part.
FALLBACKS = {"state": "county", "zip": "city"}
_PLACEHOLDERS = frozenset({"", "null", "none", "n/a", "na", "-", "--", "tbd", "unknown"})
_TYPES = frozenset(SUFFIXES.values())
DEFAULT_REQUIRED = ("street", "state", "zip")
STREET_THRESHOLD = 0.88
# Said before the street: "it's 123 Main Street", "my address is ...". Compared as words.
LEAD_INS = (
    ("my", "address", "is"),
    ("the", "address", "is"),
    ("address", "is"),
    ("i", "live", "at"),
    ("we", "re", "at"),
    ("it", "is"),
    ("it", "s"),
    ("that", "s"),
    ("this", "is"),
    ("its",),
    ("um",),
    ("uh",),
    ("so",),
    ("yeah",),
    ("yes",),
    ("okay",),
    ("ok",),
    ("at",),
    ("the",),
)


class Address(BaseModel):
    street: str | None = None  # "123 Main Street" (house number + street name)
    unit: str | None = None
    city: str | None = None
    county: str | None = None
    state: str | None = None
    zip: str | None = None
    country: str | None = None


class AddressStatus(StrEnum):
    MATCH = "match"
    NEED_MORE = "need_more"
    MISMATCH = "mismatch"


class AddressCheck(BaseModel):
    status: AddressStatus
    missing: list[str] = Field(default_factory=list)  # required parts not yet heard, in PARTS order
    mismatched: list[str] = Field(default_factory=list)  # required parts heard but different
    optional_mismatched: list[str] = Field(default_factory=list)


class AddressSlots(BaseModel):
    """Parts heard so far across turns. Latest value per part wins."""

    heard: Address = Field(default_factory=Address)

    def merge(self, fields: dict[str, str]) -> None:
        for part in PARTS:
            value = (fields.get(part) or "").strip()
            if value:
                setattr(self.heard, part, value)

    def clear(self, parts: list[str]) -> None:
        for part in parts:
            setattr(self.heard, part, None)


# ---------------------------------------------------------------- normalisers


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower().replace("#", " ")).split()


def norm_state(value: str | None) -> str | None:
    if not value:
        return None
    v = " ".join(_words(value))
    if v.upper() in CODES:
        return v.upper()
    return STATES.get(v)


def norm_zip(value: str | None) -> str | None:
    if not value:
        return None
    digits = re.sub(r"\D", "", clean_id(value, re.compile(r"^[A-Z0-9]+$")) or value)
    return digits[:5] if len(digits) >= 5 else None


def split_street(value: str | None) -> tuple[str | None, str | None]:
    """'123 N. Main Street' -> ('123', 'n main st')."""
    if not value:
        return None, None
    words = _strip_lead_ins(_words(value))
    digits = []
    while words and (re.fullmatch(r"\d+[a-z]?", words[0]) or words[0] in _DIGIT_WORDS):
        digits.append(_DIGIT_WORDS.get(words[0], words[0]))
        words = words[1:]
    number = "".join(digits) or None
    out = []
    for w in words:
        w = ORDINALS.get(w, w)
        w = DIRECTIONS.get(w, w)
        w = SUFFIXES.get(w, w)
        out.append(w)
    return number, " ".join(out) or None


def _strip_lead_ins(words: list[str]) -> list[str]:
    stripped = True
    while stripped:
        stripped = False
        for lead in LEAD_INS:
            if len(words) > len(lead) and tuple(words[: len(lead)]) == lead:
                words = words[len(lead) :]
                stripped = True
                break
    return words


def _simple(value: str | None) -> str | None:
    return " ".join(_words(value)) if value else None


def parse_record(text: str) -> Address:
    """Parse a one-line record address: '123 Main Street, Apt 4, Springfield, IL 62701'."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    addr = Address()
    if not parts:
        return addr
    addr.street = parts[0]
    tail = parts[-1]
    m = re.search(r"\b(\d{5})(?:-\d{4})?\b", tail)
    if m:
        addr.zip = m.group(1)
        tail = (tail[: m.start()] + tail[m.end() :]).strip()
    state = norm_state(tail) if tail else None
    middle = parts[1:-1] if len(parts) > 1 else []
    if state:
        addr.state = state
    elif tail and len(parts) > 1:
        middle = parts[1:]
    for p in middle:
        if re.match(r"^(apt|apartment|unit|suite|ste|#)\b", p.lower()) or p.startswith("#"):
            addr.unit = p
        elif addr.city is None:
            addr.city = p
        else:
            addr.county = p
    return addr


# ---------------------------------------------------------------- comparison


def _part_equal(part: str, record: Address, heard: Address) -> bool:
    if part == "street":
        rn, rs = split_street(record.street)
        hn, hs = split_street(heard.street)
        if rn and rn != hn:
            return False
        if not rs or not hs:
            return False
        if rs != hs and _streets_conflict(rs, hs):
            return False
        if rs == hs or jellyfish.jaro_winkler_similarity(rs, hs) >= STREET_THRESHOLD:
            return True
        return not rn and _named_place_within(rs, hs)
    if part == "state":
        state = norm_state(record.state)
        return state is not None and state == norm_state(heard.state)
    if part == "zip":
        code = norm_zip(record.zip)
        return code is not None and code == norm_zip(heard.zip)
    if part == "unit":
        return _unit(record.unit) == _unit(heard.unit)
    if part == "country":
        return norm_country(record.country) == norm_country(heard.country)
    if part == "county":
        a, b = (re.sub(r"\s+county$", "", _simple(v) or "") for v in (record.county, heard.county))
        return bool(a) and (a == b or jellyfish.jaro_winkler_similarity(a, b) >= STREET_THRESHOLD)
    a, b = _simple(getattr(record, part)), _simple(getattr(heard, part))
    return a == b or (bool(a and b) and jellyfish.jaro_winkler_similarity(a, b) >= STREET_THRESHOLD)


def _unit(value: str | None) -> str:
    """ "Apt. 4B" and "unit 4 b" are both "4b"."""
    words = [
        w for w in _words(value or "") if w not in ("apt", "apartment", "unit", "suite", "ste")
    ]
    return "".join(w for w in words if w != "number")


def norm_country(value: str | None) -> str | None:
    words = " ".join(_words(value or ""))
    us = {"us", "u s", "usa", "u s a", "united states", "united states of america", "america"}
    return "us" if words in us else (words or None)


def _streets_conflict(record: str, heard: str) -> bool:
    """Both name a direction, a type or a number, and they differ."""
    a, b = record.split(), heard.split()
    numbers = [{w for w in words if any(c.isdigit() for c in w)} for words in (a, b)]
    directions = [{w for w in words if w in set(DIRECTIONS.values())} for words in (a, b)]
    types = [next((w for w in reversed(words) if w in _TYPES), "") for words in (a, b)]
    return (
        bool(numbers[0] and numbers[1] and not numbers[0] <= numbers[1])
        or bool(directions[0] and directions[1] and directions[0] != directions[1])
        or bool(types[0] and types[1] and types[0] != types[1])
    )


def _named_place_within(record: str, heard: str) -> bool:
    """A place name of two or more words, said inside a longer answer: compare it with each
    run of the same number of words in what was heard."""
    name, said = record.split(), heard.split()
    if len(name) < 2:
        return False
    for i in range(len(said) - len(name) + 1):
        window = " ".join(said[i : i + len(name)])
        if (
            window == record
            or jellyfish.jaro_winkler_similarity(record, window) >= STREET_THRESHOLD
        ):
            return True
    return False


def _street_complete(heard: Address, record: Address) -> bool:
    """Name always; the house number only when the record's street has one."""
    number, name = split_street(heard.street)
    record_number, _ = split_street(record.street)
    return bool(name and (number or not record_number))


def requirement(
    record: Address, required: tuple[str, ...] = DEFAULT_REQUIRED
) -> tuple[str, ...] | None:
    """The parts to ask for, given what the record holds. None: the record cannot be checked
    (no street, or neither a part nor its fallback), so the call must not start this script."""
    chosen: list[str] = []
    for part in required:
        use = part if _usable(record, part) else FALLBACKS.get(part, "")
        if part == "street" and not use:
            return None
        if use and not _usable(record, use):
            return None
        if use and use not in chosen:
            chosen.append(use)
    if {"county", "city"} <= set(chosen) and not {"county", "city"} <= set(required):
        # "Baltimore" for both would let one word stand for two parts.
        county = re.sub(r"\s+county$", "", _simple(record.county) or "")
        if county == _simple(record.city):
            return None
    return tuple(p for p in PARTS if p in chosen)


def _usable(record: Address, part: str) -> bool:
    value = (getattr(record, part) or "").strip()
    if value.casefold() in _PLACEHOLDERS:
        return False
    if part == "state":
        return norm_state(value) is not None
    return part != "zip" or norm_zip(value) is not None


def same_part(part: str, record: str, heard: str) -> bool:
    """One part of an address said again: is it what the record already has?"""
    if not record.strip() or not heard.strip():
        return False
    return _part_equal(part, Address(**{part: record}), Address(**{part: heard}))


def check_address(
    record: Address, heard: Address, required: tuple[str, ...] = DEFAULT_REQUIRED
) -> AddressCheck:
    missing, mismatched, optional_mismatched = [], [], []
    for part in PARTS:
        value = getattr(heard, part)
        if part in required:
            if not value or (part == "street" and not _street_complete(heard, record)):
                missing.append(part)
            elif not _part_equal(part, record, heard):
                mismatched.append(part)
        elif value and getattr(record, part) and not _part_equal(part, record, heard):
            optional_mismatched.append(part)
    if mismatched:
        status = AddressStatus.MISMATCH
    elif missing:
        status = AddressStatus.NEED_MORE
    else:
        status = AddressStatus.MATCH
    return AddressCheck(
        status=status,
        missing=missing,
        mismatched=mismatched,
        optional_mismatched=optional_mismatched,
    )


_NAMES = {code: name.title() for name, code in STATES.items()}


def state_like(value: str, like: str) -> str:
    """Format a state the way the record does: "IL" or "Illinois"."""
    code = norm_state(value)
    if not code:
        return value
    if len(like.strip()) == 2:
        return code
    return _NAMES.get(code, value)


def format_address(a: Address) -> str:
    """Speakable one line: '123 Main Street, Apt 4, Springfield, Illinois 6 2 7 0 1'.
    The state is said in full and the ZIP code digit by digit."""
    state = state_like(a.state, "full name") if a.state else None
    zip_ = " ".join(a.zip.replace(" ", "")) if a.zip else None
    tail = " ".join(p for p in (state, zip_) if p)
    return ", ".join(p for p in (a.street, a.unit, a.city, tail) if p)


def written_like(part: str, value: str, current: str) -> str:
    """A new part in the record's own format: "IL" or "Illinois", "Sangamon County", ZIP+4."""
    if part == "state":
        return state_like(value, current)
    if part == "zip":
        digits = re.sub(r"\D", "", value)
        return f"{digits[:5]}-{digits[5:]}" if len(digits) == 9 else norm_zip(value) or value
    if part == "county" and current.casefold().endswith(" county"):
        return value if value.casefold().endswith(" county") else f"{value} County"
    return value


def with_house_number(street: str, number: str) -> str | None:
    """The same street with a new house number. None when it has no number to replace."""
    if not re.match(r"\s*\d+[A-Za-z]?\b", street):
        return None
    return re.sub(r"^\s*\d+[A-Za-z]?\b", number, street, count=1)


ADDRESS_META_PARTS = {
    "address_1": "street", "address_2": "unit", "city": "city",
    "county": "county", "state": "state", "zipcode": "zip", "country": "country",
}  # fmt: skip


def meta_part(meta_key: str) -> str | None:
    """'service_city' -> 'city', 'billing_zipcode' -> 'zip', 'service_lat' -> None."""
    suffix = (
        meta_key.split("_", 1)[1] if meta_key.startswith(("service_", "billing_")) else meta_key
    )
    return ADDRESS_META_PARTS.get(suffix)


def meta_role(meta_key: str) -> str | None:
    """'service_city' -> 'service', 'billing_zipcode' -> 'billing', 'city' -> None."""
    prefix = meta_key.partition("_")[0]
    return prefix if prefix in ("service", "billing") and meta_part(meta_key) else None


def address_from_parts(parts: dict[str, str], role: str | None = None) -> Address:
    """Enrollment field_details -> Address. One role only: a missing service ZIP code is never
    filled in from the billing address. `role` None: the service address when there is one."""
    if role is None:
        role = next(
            (
                r
                for r in ("service", "billing")
                if any(meta_role(k) == r and parts[k] for k in parts)
            ),
            None,
        )
    addr = Address()
    for key, value in parts.items():
        part = meta_part(key)
        if part and value and meta_role(key) in (role, None) and getattr(addr, part) is None:
            setattr(addr, part, value)
    if addr.street and "," in addr.street and not (addr.state and addr.zip):
        line = parse_record(addr.street)  # the whole address sits in the first line
        if line.state or line.zip:
            for part in PARTS:
                if part == "street" or getattr(addr, part) is None:
                    setattr(addr, part, getattr(line, part))
    return addr
