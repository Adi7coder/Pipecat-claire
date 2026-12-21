"""Customer-stage engine: runs the TPV360 script one caller turn at a time.

Pure Python (no Pipecat, network, LLM, clock or randomness). Spec: docs/FLOW.md and
tests/acceptance/test_engine.py + test_engine_real.py.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from claire.domain.models import (
    EditableField,
    EditTagRequest,
    Expect,
    IdentityKind,
    Intent,
    LeadScript,
    Outcome,
    Question,
    QuestionType,
    SaveAnswer,
    Step,
    Turn,
)
from claire.matching.address import (
    PARTS,
    Address,
    AddressSlots,
    AddressStatus,
    address_from_parts,
    check_address,
    meta_part,
    meta_role,
    norm_zip,
    requirement,
    same_part,
    split_street,
    state_like,
    with_house_number,
    written_like,
)
from claire.matching.email import email_from_speech, fix_email, valid_email
from claire.matching.identity import (
    account_from_speech,
    match_account,
    match_dob,
    match_email,
    match_phone,
    normalize_email,
    phone_digits,
)
from claire.matching.name import (
    NameVerdict,
    match_name,
    match_spelled,
    said_name,
)
from claire.matching.numbers import corrected_digits
from claire.matching.spelling import letters, parse_spelling
from claire.matching.spoken_address import hear_address
from claire.matching.utterance import (
    grants_permission,
    has_moved,
    points_at_error,
    wants_update,
)
from claire.script import loader
from claire.script import phrases as P
from claire.speech import alnum, for_speech, say_digits, spell_out


class EngineSettings(BaseModel):
    name_threshold: float = 0.85  # TPV360_NAME_CONFIRMATION_THRESHOLD
    # strict: a name that only sounds like the record is asked to be spelled. relaxed: accepted.
    name_policy: Literal["relaxed", "strict"] = "relaxed"  # TPV360_NAME_MATCH_POLICY
    max_unclear: int = 3  # TPV360_IDENTITY_MAX_UNCLEAR
    correction_max_attempts: int = 3  # TPV360_IDENTITY_MAX_ATTEMPTS
    identity_max_tries: int = 3  # TPV360_IDENTITY_MAX_TRIES: wrong answers before the negative path
    # Identity kinds Claire may offer to update (TPV360_EDITABLE_IDENTITIES). None: every field
    # the script marks editable. A kind left out is checked like a non-editable field.
    editable_kinds: frozenset[IdentityKind] | None = None
    max_turns_per_question: int = 10
    address_required: tuple[str, ...] = ("street", "state", "zip")
    introduction: str = ""  # TPV360_CUSTOMER_INTRODUCTION
    vary_acknowledgements: bool = True  # "Got it." / "Great, thank you." ... instead of one phrase
    max_asides: int = 3  # side questions answered per script question before steering back


class Phase(StrEnum):
    ASK = "ask"
    SPELL = "spell"
    ADDRESS = "address"
    OFFER = "offer"
    CAPTURE = "capture"
    READBACK = "readback"
    PERMISSION = "permission"
    WAIT_EDIT = "wait_edit"


_DIGIT_CHECKS = {
    IdentityKind.PHONE: match_phone,
    IdentityKind.DOB: match_dob,
    IdentityKind.ACCOUNT_NUMBER: match_account,
}
REPEAT_LABELS = {
    IdentityKind.PHONE: "phone number",
    IdentityKind.DOB: "date of birth",
    IdentityKind.ACCOUNT_NUMBER: "account number",
}


class CustomerEngine:
    def __init__(self, script: LeadScript, settings: EngineSettings | None = None):
        self.script = script
        self.s = settings or EngineSettings()
        self.staged: list[SaveAnswer] = []
        self.outcomes: dict[str, str] = {}
        self.flags: list[str] = []
        self.outcome: Outcome | None = None
        self._i = -1
        self._started = False
        self._new_flags: list[str] = []
        self._customer_tags = loader.customer_tags(script)
        self._verified: set[IdentityKind] = set()  # details the caller confirmed on this call
        self._reset_question()

    # ------------------------------------------------------------ public API
    @property
    def finished(self) -> bool:
        return self.outcome is not None

    @property
    def current_question(self) -> Question | None:
        if self.finished or not (0 <= self._i < len(self.script.questions)):
            return None
        return self.script.questions[self._i]

    @property
    def expect(self) -> Expect:
        if self.finished or self._phase == Phase.WAIT_EDIT:
            return Expect.NONE
        if self._phase == Phase.SPELL:
            return Expect.SPELLING
        if self._phase in (Phase.ADDRESS, Phase.CAPTURE):
            return Expect.VALUE
        if self._phase == Phase.ASK and self.current_question.qtype == QuestionType.OPEN_ENDED:
            return Expect.VALUE
        return Expect.YES_NO

    @property
    def turn_key(self) -> str:
        """Identifies the prompt the caller is answering. Speech that began under another key
        answers an earlier prompt and must not be used for this one. Asking again for the same
        thing keeps the key; a new read-back or permission request changes it."""
        return f"{self._i}:{self._phase.value}:{self._confirm_n}"

    @property
    def capture_kind(self) -> IdentityKind | None:
        """The customer detail the pending question is about, for reading digits, addresses and
        emails out of the caller's words. None for plain consents."""
        q = self.current_question
        return self._subject_kind(q) if q is not None else None

    @property
    def awaiting_permission(self) -> bool:
        return not self.finished and self._phase == Phase.PERMISSION

    @property
    def asking_part(self) -> str | None:
        """The single address part Claire just asked for, if any."""
        if self._asking:
            return self._asking
        missing = self._last_missing or []
        return missing[0] if len(missing) == 1 else None

    def settles(self, turn: Turn) -> bool:
        """The caller's words match the record, or add correct address parts, with nothing wrong
        in them. Such an answer needs no interpretation: the runtime skips the model."""
        if self.finished or self._phase not in (Phase.ASK, Phase.SPELL, Phase.ADDRESS):
            return False
        q = self.current_question
        if q.identity is None or turn.intent != Intent.VALUE:
            return False
        for fields in (turn.fields, *turn.alternates):
            if self._reading_matches(q, turn.model_copy(update={"fields": fields})):
                return True
        if q.identity != IdentityKind.ADDRESS or self._phase == Phase.SPELL:
            return False
        said = {p: v for p, v in turn.fields.items() if p in PARTS and v}
        if not said:
            return False
        slots = AddressSlots(heard=self._slots.heard.model_copy())
        slots.merge(said)
        check = check_address(self._record_address(q), slots.heard, self._required(q))
        new = [p for p in said if p in self._required(q) and not getattr(self._slots.heard, p)]
        return (
            check.status == AddressStatus.NEED_MORE
            and not check.optional_mismatched
            and any(p not in check.missing for p in new)
        )

    def withheld_tags(self) -> set[str]:
        """Customer details not yet verified on this call. Statements and closings never say
        them (no name in the greeting before the caller has given and confirmed it)."""
        return {tag for tag, kind in self._customer_tags.items() if kind not in self._verified}

    def start(self) -> Step:
        if self._started:
            raise RuntimeError("start() called twice")
        self._started = True
        return self._advance([self.s.introduction])

    def repeat(self) -> Step:
        """Caller asked to hear it again: same prompt, no counters change."""
        if self.finished:
            raise RuntimeError("finished")
        return self._step(self._last_say)

    def hold(self) -> Step:
        """Caller asked for a moment ("hold on", "one sec"): acknowledge and wait. No counters
        change; the next turn answers the same question."""
        self._require_active()
        self._new_flags = []
        q = self.current_question
        return Step(
            say=P.TAKE_YOUR_TIME,
            expect=self.expect,
            question_key=q.key if q else None,
            waiting=True,
        )

    def aside(self, answer: str) -> Step:
        """Caller went off-script (a side question, small talk). `answer` is ONE short sentence
        from the runtime (LLM, fixed facts only). Claire says it, then repeats the pending
        prompt, word for word. After `max_asides` on one question she steers back instead."""
        self._require_active()
        self._new_flags = []
        self._asides += 1
        if self._asides > self.s.max_asides:
            if self._asides == self.s.max_asides + 1:
                self._flag(f"aside_limit:{self.current_question.key}")
            return self._step(P.join(P.BACK_TO_SCRIPT, self._last_say))
        return self._step(P.join(answer, self._last_say))

    def _require_active(self) -> None:
        if self.finished:
            raise RuntimeError("finished")
        if self._phase == Phase.WAIT_EDIT:
            raise RuntimeError("waiting for on_edit_result()")

    def abort(self) -> Outcome:
        if not self.finished:
            self.outcome = Outcome.INCOMPLETE
        return self.outcome

    def handle(self, turn: Turn) -> Step:
        if self.finished:
            raise RuntimeError("finished")
        if self._phase == Phase.WAIT_EDIT:
            raise RuntimeError("waiting for on_edit_result()")
        self._new_flags = []
        q = self.current_question
        turn = self._pick_reading(q, turn)
        self._turns += 1
        if self._turns > self.s.max_turns_per_question:
            self._flag(f"turn_limit:{q.key}")
            return self._negative_final(q)
        return {
            Phase.ASK: self._on_ask,
            Phase.SPELL: self._on_spell,
            Phase.ADDRESS: self._on_address,
            Phase.OFFER: self._on_offer,
            Phase.CAPTURE: self._on_capture,
            Phase.READBACK: self._on_readback,
            Phase.PERMISSION: self._on_permission,
        }[self._phase](q, turn)

    def on_edit_result(self, ok: bool, acknowledged: int = 0) -> Step:
        """Call after the edit-tag request(s) of the last Step: ok = every one acknowledged.
        `acknowledged`: how many were, in order, before the first that was not. Those are kept
        locally and flagged for reconciliation; the update is still reported as failed."""
        if self._phase != Phase.WAIT_EDIT:
            raise RuntimeError("no edit pending")
        self._new_flags = []
        q = self.current_question
        field = self._field(q)
        if not ok:
            done = dict(list(self._changes.items())[: max(0, acknowledged)])
            if done:
                loader.apply_edits(self.script, q.lead_id, field.field_id, done)
                self._flag(f"edit_partial:{q.key}:{len(done)}_of_{len(self._changes)}")
                for meta_key in done:
                    self._flag(f"edit_acknowledged:{q.key}:{meta_key}")
            self._flag(f"edit_failed:{q.key}")
            self.outcome = Outcome.INCOMPLETE
            return self._done(P.EDIT_FAILED)
        loader.apply_edits(self.script, q.lead_id, field.field_id, self._changes)
        self._flag(f"edited:{q.key}")
        return self._positive(q, prefix=P.UPDATED)

    # ------------------------------------------------------------ readings
    def _pick_reading(self, q: Question, t: Turn) -> Turn:
        """Several recognizers may hear the same answer differently. Use the first reading
        (primary, then alternates) that matches the record; otherwise keep the primary."""
        if not t.alternates or t.intent != Intent.VALUE:
            return t
        readings = [t.fields, *t.alternates]
        for i, fields in enumerate(readings):
            if self._reading_matches(q, t.model_copy(update={"fields": fields})):
                if i:
                    self._flag(f"alternate_reading:{q.key}")
                    return t.model_copy(update={"fields": dict(fields)})
                return t
        return t

    def _reading_matches(self, q: Question, t: Turn) -> bool:
        kind = q.identity
        if self._phase == Phase.SPELL:
            texts = [t.fields.get(key) or "" for key in ("spelled", kind.value if kind else "")]
            settled = self._email_settled if kind == IdentityKind.EMAIL else self._name_settled
            return any(settled(q, text) for text in texts if text.strip())
        if self._phase == Phase.ADDRESS or (
            self._phase == Phase.ASK and kind == IdentityKind.ADDRESS
        ):
            if not any(t.fields.get(p) for p in PARTS):
                return False
            slots = AddressSlots(heard=self._slots.heard.model_copy())
            slots.merge(t.fields)
            check = check_address(self._record_address(q), slots.heard, self._required(q))
            return check.status == AddressStatus.MATCH
        if self._phase != Phase.ASK:
            return False
        if q.qtype == QuestionType.YES_NO:
            return self._same_as_record_said(q, t)
        if kind is None:
            return False
        heard = (t.fields.get(kind.value) or "").strip()
        if not heard:
            return False
        if kind == IdentityKind.NAME:
            return self._name_verdict(q, heard) == NameVerdict.MATCH
        record = self._record_tag(q).value
        if kind == IdentityKind.EMAIL:
            return match_email(record, heard)
        return any(_DIGIT_CHECKS[kind](record, v) for v in self._digit_values(kind, heard, t))

    def _name_result(self, q: Question, heard: str):
        """None when the words are not simply a name ("I'm not Tony Stark")."""
        record = self._record_name(q)
        spoken = said_name(heard, record)
        if spoken is None:
            return None
        strict = self.s.name_policy == "strict"
        return match_name(record, spoken, self.s.name_threshold, strict=strict)

    def _name_verdict(self, q: Question, heard: str) -> NameVerdict | None:
        res = self._name_result(q, heard)
        if res is not None:
            return res.verdict
        # Spelled from the start ("T O N Y, S T A R K").
        spelled = parse_spelling(heard) and match_spelled(self._record_name(q), heard)
        return NameVerdict.MATCH if spelled else None

    def _name_settled(self, q: Question, text: str) -> bool:
        """In the spelling step: the letters asked for, all the letters, or the name simply said
        again ("Actually, it's Tony Stark"). Never looser than letter for letter."""
        record = self._record_name(q)
        if match_spelled(self._spell_target, text) or match_spelled(record, text):
            return True
        spoken = said_name(text, record)
        if spoken is None:
            return False
        if match_spelled(self._spell_target, spoken):
            return True
        return match_name(record, spoken, strict=True).verdict == NameVerdict.MATCH

    def _email_settled(self, q: Question, text: str) -> bool:
        del q
        fixed = fix_email(self._heard_email, text)
        return match_email(self._spell_target, text) or (
            fixed is not None and fixed == normalize_email(self._spell_target)
        )

    def _digit_values(self, kind: IdentityKind, heard: str, t: Turn) -> list[str]:
        """What the caller's number can be: as said now, their earlier answer with the part they
        corrected, or the rest of a number they had started. Only their own digits."""
        values = [heard]
        if kind == IdentityKind.DOB:
            return values
        fixed = corrected_digits(self._heard_digits, t.quote or heard)
        if fixed:
            values.append(fixed)
        if self._heard_digits:
            values.append(self._heard_digits + self._plain(kind, heard))
        return values

    @staticmethod
    def _plain(kind: IdentityKind, value: str) -> str:
        return phone_digits(value) if kind == IdentityKind.PHONE else account_from_speech(value)

    # ------------------------------------------------------------ phases
    def _on_ask(self, q: Question, t: Turn) -> Step:
        if q.qtype == QuestionType.YES_NO:
            request = self._update_request(q, t)
            if request is not None:
                return request
            if t.intent == Intent.YES:
                return self._positive(q)
            if t.intent == Intent.NO:
                return self._negative(q, candidate=self._candidate_from(q, t))
            if t.intent == Intent.VALUE and self._can_edit(q):
                if self._same_as_record_said(q, t):
                    return self._positive(q)
                if cand := self._candidate_from(q, t):
                    return self._negative(q, candidate=cand)
            return self._unclear(q)

        # OPEN_ENDED
        if q.identity is None:
            if t.intent in (Intent.VALUE, Intent.YES):
                return self._positive(q)
            if t.intent == Intent.NO:
                return self._negative(q)
            return self._unclear(q)
        address = q.identity == IdentityKind.ADDRESS
        if not address:
            request = self._update_request(q, t)
            if request is not None:
                return request
        if t.intent == Intent.VALUE or (address and self._address_said(t)):
            return self._check_identity(q, t)
        if address and (request := self._update_request(q, t)) is not None:
            return request
        return self._negative(q) if t.intent == Intent.NO else self._unclear(q)

    @staticmethod
    def _address_said(t: Turn) -> bool:
        return any(t.fields.get(p) for p in PARTS)

    def _update_request(self, q: Question, t: Turn) -> Step | None:
        """The caller asks to change this detail, or says it is out of date ("I moved last
        month"). Editable: go to the correction. Not editable: say so and keep asking."""
        kind = self._subject_kind(q)
        if kind is None:
            return None
        named = self._named_part(t) if kind == IdentityKind.ADDRESS else None
        yes_no = q.qtype == QuestionType.YES_NO
        asked = (
            t.wants_update
            or wants_update(t.quote)
            or (kind == IdentityKind.ADDRESS and has_moved(t.quote))
            or (yes_no and named is not None)
        )
        if not asked:
            return None
        other = loader.identity_of(t.quote)
        if (named or other in (None, kind)) and self._can_edit(q):
            self._flag(f"update_requested:{q.key}")
            if self._same_as_record_said(q, t, every_part=True):
                return self._positive(q)
            if cand := self._candidate_from(q, t):
                return self._readback(q, cand)
            self._phase = Phase.CAPTURE
            return self._ask_correct(q, named)
        self._flag(f"update_unavailable:{q.key}")
        if yes_no and kind == IdentityKind.ADDRESS and (named or has_moved(t.quote)):
            return self._negative(q)  # what was read out is not right any more
        if yes_no and t.intent in (Intent.YES, Intent.NO):
            return None  # they also answered the question: that counts
        self._unclear_n += 1
        if self._unclear_n >= self.s.max_unclear:
            return self._negative(q)
        return self._step(P.join(P.UPDATE_UNAVAILABLE, self._last_say))

    @staticmethod
    def _named_part(t: Turn) -> str | None:
        """The address part the caller calls wrong without giving the right one."""
        heard = hear_address(t.quote)
        if heard.parts or heard.house_number or not points_at_error(t.quote):
            return None
        return heard.named[0] if heard.named else None

    def _ask_correct(self, q: Question, part: str | None = None) -> Step:
        self._asking = part
        if part:
            return self._ask(P.ASK_CORRECT.format(label=P.PART_WORDS[part]))
        if self._edit_kind(q) == IdentityKind.ADDRESS:
            return self._ask(P.ADDRESS_CAPTURE)
        return self._ask(P.ASK_CORRECT.format(label=self._label(q)))

    def _check_identity(self, q: Question, t: Turn) -> Step:
        kind = q.identity
        if kind == IdentityKind.ADDRESS:
            self._phase = Phase.ADDRESS
            return self._on_address(q, t)
        heard = (t.fields.get(kind.value) or t.value or "").strip()
        if not heard:
            return self._unclear(q)
        if kind == IdentityKind.NAME:
            return self._check_name(q, heard)
        record = self._record_tag(q).value
        if kind == IdentityKind.EMAIL:
            if match_email(record, heard):
                return self._positive(q)
            self._mismatches += 1
            self._heard_email = email_from_speech(heard)
            self._spell_target = record
            self._spell_part = "email address"
            self._phase = Phase.SPELL
            return self._ask(P.ASK_SPELL.format(part="email address"))
        if any(_DIGIT_CHECKS[kind](record, v) for v in self._digit_values(kind, heard, t)):
            return self._positive(q)
        if kind != IdentityKind.DOB and (said := self._plain(kind, heard)):
            fixed = corrected_digits(self._heard_digits, t.quote or heard)
            self._heard_digits = fixed or said
        label = REPEAT_LABELS[kind]
        return self._mismatch_reask(
            q,
            P.REPEAT_VALUE.format(label=label),
            self._heard_digits or heard,
            again=P.REPEAT_VALUE_SLOW.format(label=label),
        )

    def _check_name(self, q: Question, heard: str) -> Step:
        if self._name_verdict(q, heard) == NameVerdict.MATCH:
            return self._positive(q)
        res = self._name_result(q, heard)
        if res is None:  # not a name, or letters that are not the record's
            if not parse_spelling(heard):
                return self._unclear(q)
            weak = self._record_name(q).split()
        elif res.verdict == NameVerdict.INCOMPLETE:
            return self._ask(P.ASK_FULL_NAME)  # not wrong, only partial: not a try
        else:
            weak = res.weak
        self._mismatches += 1
        self._phase = Phase.SPELL
        self._spell_this(q, weak)
        return self._ask(P.ASK_SPELL.format(part=self._spell_part))

    def _spell_this(self, q: Question, weak: list[str]) -> None:
        words = self._record_name(q).split()
        self._spell_target = " ".join(weak)
        if len(weak) > 1 or len(words) == 1:
            self._spell_part = "full name"
        else:
            self._spell_part = "first name" if weak[0] == words[0] else "last name"

    def _on_spell(self, q: Question, t: Turn) -> Step:
        texts = [t.fields.get("spelled"), t.fields.get(q.identity.value), t.value]
        said = [text.strip() for text in texts if text and text.strip()]
        if t.intent != Intent.VALUE or not said:
            return self._update_request(q, t) or self._unclear(q)
        if q.identity == IdentityKind.EMAIL:
            return self._on_spell_email(q, said)
        if any(self._name_settled(q, text) for text in said):
            return self._positive(q)
        return self._narrow_spelling(q, said[0]) or self._spell_again(q, flag="name_mismatch")

    def _on_spell_email(self, q: Question, said: list[str]) -> Step:
        if any(self._email_settled(q, text) for text in said):
            return self._positive(q)
        found = [
            email_from_speech(text)
            or fix_email(self._heard_email, text)
            or (normalize_email(text) if valid_email(normalize_email(text)) else None)
            for text in said
        ]
        email = next((e for e in found if e), None)
        if email is None:  # not a whole address: never offered as a new one
            return self._spell_again(q, flag="email_mismatch")
        self._heard_email = email
        if self._can_edit(q):  # a different email: offer the update (read back, permission)
            return self._negative(q, candidate=email, flag="email_mismatch")
        return self._spell_again(q, flag="email_mismatch")

    def _narrow_spelling(self, q: Question, text: str) -> Step | None:
        """Asked for the full name and one part is now right: clarify only the other part."""
        words = self._record_name(q).split()
        if self._spell_part != "full name" or len(words) != 2:
            return None
        given = parse_spelling(text) or (said_name(text, " ".join(words)) or "").lower().split()
        joined = "".join(letters(w) for w in given)
        known = [w for w in words if letters(w) in [letters(g) for g in given]]
        if not known and joined.startswith(letters(words[0])):
            known = [words[0]]
        elif not known and joined.endswith(letters(words[1])):
            known = [words[1]]
        if len(known) != 1:
            return None
        if joined != letters(known[0]):  # the other part was given too, and it is wrong
            self._mismatches += 1
            if self._mismatches >= self.s.identity_max_tries:
                return self._negative(q, flag="name_mismatch")
        self._spell_this(q, [w for w in words if w != known[0]][:1])
        return self._ask(P.ASK_SPELL.format(part=self._spell_part))

    def _spell_again(self, q: Question, flag: str) -> Step:
        """A wrong spelling is one more try. After the last one, the negative path."""
        self._mismatches += 1
        if self._mismatches >= self.s.identity_max_tries:
            return self._negative(q, flag=flag)
        return self._ask(P.ASK_SPELL_AGAIN.format(part=self._spell_part))

    def _on_address(self, q: Question, t: Turn) -> Step:
        parts = {p: t.fields[p] for p in PARTS if t.fields.get(p)}
        if not parts:
            request = self._update_request(q, t)
            if request is not None:
                return request
            if t.intent == Intent.NO:
                return self._negative(q)
            if part := self._named_part(t):
                self._slots.clear([part])
                self._unclear_n += 1
                if self._unclear_n < self.s.max_unclear:
                    return self._ask_missing(q, [part])
                return self._negative(q)
            return self._unclear(q)
        self._slots.merge(parts)
        self._heard_all.merge(parts)  # never cleared: latest value of every part heard
        check = check_address(self._record_address(q), self._slots.heard, self._required(q))
        for part in check.optional_mismatched:
            self._flag(f"address_optional_mismatch:{part}")
        if check.mismatched or check.optional_mismatched:
            request = self._update_request(q, t)
            if request is not None:
                return request
        if check.status == AddressStatus.MATCH:
            return self._positive(q)
        if check.status == AddressStatus.NEED_MORE:
            return self._ask_missing(q, check.missing)
        self._mismatches += 1
        if self._mismatches >= self.s.identity_max_tries:
            heard = self._heard_all.heard.model_dump(exclude_none=True)
            cand = self._propose_address(q, heard) if self._can_edit(q) else None
            return self._negative(q, candidate=cand, flag="address_mismatch")
        self._slots.clear(check.mismatched)
        self._last_missing = None
        self._asking = check.mismatched[0] if len(check.mismatched) == 1 else None
        words = P.list_words([P.PART_WORDS[p] for p in check.mismatched])
        again = P.ADDRESS_REPEAT if self._mismatches == 1 else P.ADDRESS_REPEAT_SLOW
        return self._ask(again.format(parts=words))

    def _ask_missing(self, q: Question, missing: list[str]) -> Step:
        """Ask for the required parts not heard yet. The first ask for a set of parts is free;
        asking again for the same parts is one of the tries, so it cannot loop for ever."""
        self._asking = None
        words = P.list_words([P.PART_WORDS[p] for p in missing])
        if missing != self._last_missing:
            self._last_missing = list(missing)
            return self._ask(P.ADDRESS_ASK_MISSING.format(parts=words))
        self._mismatches += 1
        if self._mismatches >= self.s.identity_max_tries:
            return self._negative(q, flag="address_incomplete")
        if missing == ["zip"]:
            return self._ask(P.ADDRESS_ZIP_AGAIN)
        return self._ask(P.ADDRESS_ASK_MISSING_AGAIN.format(parts=words))

    def _on_offer(self, q: Question, t: Turn) -> Step:
        if t.intent == Intent.NO:
            return self._refused(q)
        if cand := self._candidate_from(q, t):
            return self._readback(q, cand)
        named = self._named_part(t) if self._edit_kind(q) == IdentityKind.ADDRESS else None
        if t.intent == Intent.YES or named:
            self._phase = Phase.CAPTURE
            return self._ask_correct(q, named)
        return self._unclear(q)

    def _on_capture(self, q: Question, t: Turn) -> Step:
        if cand := self._candidate_from(q, t):
            return self._readback(q, cand)
        if self._edit_kind(q) == IdentityKind.ADDRESS:
            if part := self._named_part(t):
                return self._ask_correct(q, part)
            if self._address_said(t):  # said, and it is what we have
                self._unclear_n += 1
                if self._unclear_n >= self.s.max_unclear:
                    return self._refused(q)
                return self._step(P.join(P.ADDRESS_SAME, P.ADDRESS_CAPTURE))
        if t.intent == Intent.NO:
            return self._refused(q)
        return self._unclear(q)

    def _on_readback(self, q: Question, t: Turn) -> Step:
        changed = self._changed_proposal(q, t)
        if changed is not None:
            return changed
        if t.intent == Intent.YES:
            self._changes = self._changes_for(q)
            if not self._changes:  # the "new" value is what we already have
                return self._positive(q)
            self._phase = Phase.PERMISSION
            self._confirm_n += 1
            return self._ask(self._permission_line(q))
        if t.intent in (Intent.NO, Intent.VALUE):
            self._attempts += 1
            if self._attempts >= self.s.correction_max_attempts:
                self._flag(f"correction_attempts_exhausted:{q.key}")
                return self._refused(q)
            self._phase = Phase.CAPTURE
            return self._ask_correct(q)
        return self._unclear(q)

    def _changed_proposal(self, q: Question, t: Turn) -> Step | None:
        """The caller changes what was read back ("no, it's 465 Oak Avenue", "and the ZIP is
        21403", "the third letter is s"): read the new value back. A yes said to the old one
        never carries over. None when nothing new was said."""
        kind = self._edit_kind(q)
        before, parts_before = self._candidate, dict(self._new_address)
        cand = fix_email(before, t.quote) if kind == IdentityKind.EMAIL else None
        cand = cand or self._candidate_from(q, t)
        if kind == IdentityKind.ADDRESS:
            if self._new_address == parts_before:
                return None
            if not self._new_address:  # back to what the record has: nothing to update
                return self._refused(q) if t.intent == Intent.NO else self._ask_correct(q)
            replaced = any(self._new_address.get(k) != v for k, v in parts_before.items())
        elif not cand or cand == before:
            return None
        else:
            replaced = True
        if replaced:  # adding one more part is not a failed attempt
            self._attempts += 1
            if self._attempts >= self.s.correction_max_attempts:
                self._flag(f"correction_attempts_exhausted:{q.key}")
                return self._refused(q)
        return self._readback(q, cand or "address")

    def _permission_line(self, q: Question) -> str:
        if self._edit_kind(q) == IdentityKind.ADDRESS:
            return P.ADDRESS_PERMISSION.format(label=self._label(q), changes=self._address_words())
        value = self._spoken(q, self._candidate)
        return P.PERMISSION.format(label=self._label(q), value=value)

    def _on_permission(self, q: Question, t: Turn) -> Step:
        changed = self._changed_proposal(q, t)
        if changed is not None:
            return changed
        if t.intent == Intent.YES:
            if t.quote and not grants_permission(t.quote):
                # Consent must be in the caller's words, not only in the model's summary.
                self._flag(f"permission_unclear:{q.key}")
                return self._unclear(q)
            field = self._field(q)
            self._phase = Phase.WAIT_EDIT
            edits = [
                EditTagRequest(
                    lead_id=q.lead_id,
                    field_id=field.field_id,
                    meta_key=loader.edit_meta_key(mk, field.label),
                    value=value,
                )
                for mk, value in self._changes.items()
            ]
            return Step(
                say=P.HOLD_EDIT,
                expect=Expect.NONE,
                question_key=q.key,
                edits=edits,
                flags=list(self._new_flags),
            )
        if t.intent == Intent.NO:
            return self._refused(q)
        return self._unclear(q)

    # ------------------------------------------------------------ outcomes
    def _negative(self, q: Question, candidate: str | None = None, flag: str | None = None) -> Step:
        """The four is_editable x continue_on_negative cases (handover 6.3)."""
        if flag:
            self._flag(f"{flag}:{q.key}")
        if not self._can_edit(q):
            return self._negative_final(q)
        if candidate:
            return self._readback(q, candidate)
        if q.continue_on_negative:
            self._phase = Phase.OFFER
            return self._ask(P.OFFER_UPDATE.format(label=self._label(q)))
        self._phase = Phase.CAPTURE
        return self._ask_correct(q)

    def _refused(self, q: Question) -> Step:
        return self._negative_final(q)

    def _negative_final(self, q: Question) -> Step:
        self._stage(q, positive=False)
        if q.continue_on_negative:
            return self._advance([self._ack(positive=False)])
        self.outcome = Outcome.DECLINED
        return self._done(P.HOLD_DECLINE)

    def _positive(self, q: Question, prefix: str | None = None) -> Step:
        kind = q.identity or (self._edit_kind(q) if q.editable_fields else None)
        if kind is not None:
            self._verified.add(kind)
        self._stage(q, positive=True)
        return self._advance([prefix or self._ack(positive=True)])

    def _ack(self, positive: bool) -> str:
        """Deterministic variety: rotates with the number of answers given so far."""
        if not self.s.vary_acknowledgements:
            return P.ACK
        options = P.ACKS if positive else P.NEUTRAL_ACKS
        return options[(len(self.staged) - 1) % len(options)]

    def _unclear(self, q: Question) -> Step:
        self._unclear_n += 1
        if self._unclear_n >= self.s.max_unclear:
            self._flag(f"unclear_exhausted:{q.key}")
            if self._phase in (Phase.OFFER, Phase.CAPTURE, Phase.READBACK, Phase.PERMISSION):
                return self._refused(q)
            return self._negative(q)
        prefix = P.REASK_YES_NO if self.expect == Expect.YES_NO else P.REASK_VALUE
        return self._step(P.join(prefix, self._last_say))

    def _mismatch_reask(self, q: Question, say: str, heard: str, again: str = "") -> Step:
        """`identity_max_tries` wrong answers in all; the second re-ask may be worded slower."""
        self._mismatches += 1
        if self._mismatches >= self.s.identity_max_tries:
            return self._negative(q, candidate=self._normalise(q, heard), flag="identity_mismatch")
        return self._ask(again if again and self._mismatches > 1 else say)

    # ------------------------------------------------------------ helpers
    def _reset_question(self) -> None:
        self._phase = Phase.ASK
        self._unclear_n = 0
        self._turns = 0
        self._attempts = 0
        self._mismatches = 0
        self._candidate: str | None = None
        self._new_address: dict[str, str] = {}  # changed parts only, in the record's format
        self._asking: str | None = None
        self._confirm_n = 0
        self._heard_email: str | None = None
        self._heard_digits = ""
        self._changes: dict[str, str] = {}
        self._spell_target = ""
        self._spell_part = ""
        self._asides = 0
        self._slots = AddressSlots()
        self._heard_all = AddressSlots()
        self._last_missing: list[str] | None = None
        self._asked_text = ""
        self._last_say = ""

    def _flag(self, f: str) -> None:
        self.flags.append(f)
        self._new_flags.append(f)

    def _stage(self, q: Question, positive: bool) -> None:
        self.outcomes[q.key] = "positive" if positive else "negative"
        self.staged.append(
            SaveAnswer(
                parent_lead_id=self.script.parent_lead_id,
                lead_id=q.lead_id,
                question_id=q.question_id,
                question=self._asked_text,
                answer=q.positive_ans if positive else q.negative_ans,
            )
        )

    def _advance(self, prefix: list[str]) -> Step:
        parts = [p for p in prefix if p]
        while True:
            self._i += 1
            self._reset_question()
            if self._i >= len(self.script.questions):
                self.outcome = Outcome.VERIFIED
                return self._done(P.HOLD_FINAL)
            q = self.script.questions[self._i]
            if not loader.eligible(q, self.outcomes):
                continue
            if q.qtype == QuestionType.STATEMENT:
                said = loader.render(self.script, q.spoken, q.lead_id, self.withheld_tags())
                parts.append(for_speech(said))
                continue
            text = loader.render(self.script, q.spoken, q.lead_id)
            self._asked_text = text  # saved with the answer (rendered, hint removed)
            self._last_say = for_speech(text)
            return self._step(P.join(*parts, self._last_say))

    def _ask(self, say: str) -> Step:
        self._last_say = say
        return self._step(say)

    def _step(self, say: str) -> Step:
        q = self.current_question
        return Step(
            say=say,
            expect=self.expect,
            question_key=q.key if q else None,
            flags=list(self._new_flags),
        )

    def _done(self, say: str) -> Step:
        return Step(
            say=say,
            expect=Expect.NONE,
            done=True,
            outcome=self.outcome,
            flags=list(self._new_flags),
        )

    def _readback(self, q: Question, value: str) -> Step:
        self._candidate = value
        self._phase = Phase.READBACK
        self._confirm_n += 1
        self._asking = None
        if self._edit_kind(q) == IdentityKind.ADDRESS:
            return self._ask(P.ADDRESS_READBACK.format(changes=self._address_words()))
        return self._ask(P.READBACK.format(value=self._spoken(q, value)))

    def _address_words(self) -> str:
        """ "the street address as 45 Oak Avenue and the ZIP code as 6 2 7 0 4": changes only."""
        said = []
        for part in PARTS:
            if value := self._new_address.get(part):
                if part == "zip":
                    value = " ".join(value.replace("-", ""))
                elif part == "state":
                    value = state_like(value, "full name")
                said.append(P.ADDRESS_PART.format(part=P.PART_WORDS[part], value=value))
        return P.list_words(said)

    # -- records and editable fields
    def _record_tag(self, q: Question):
        return self.script.enrollment[q.lead_id][q.identity_tag]

    def _record_name(self, q: Question) -> str:
        tag = self._record_tag(q)
        first, last = tag.parts.get("first_name", ""), tag.parts.get("last_name", "")
        return f"{first} {last}".strip() or tag.value

    def _record_address(self, q: Question) -> Address:
        if q.identity_tag:
            return loader.record_address(self.script, q)
        field = self._field(q)
        return address_from_parts(field.metas if field else {}, q.address_role)

    def _required(self, q: Question) -> tuple[str, ...]:
        """The parts this record can be checked on (county for a missing state, city for a
        missing ZIP code)."""
        wanted = self.s.address_required
        return requirement(self._record_address(q), wanted) or wanted

    def _field(self, q: Question) -> EditableField | None:
        """The one field edit-tag may change for this question; None when it is not certain."""
        if q.identity_tag:
            fid = self._record_tag(q).field_id
            return next((f for f in q.editable_fields if f.field_id == fid), None)
        return q.editable_fields[0] if len(q.editable_fields) == 1 else None

    def _address_metas(self, q: Question) -> dict[str, str]:
        """part -> meta_key, only for the address this question is about. Empty when service and
        billing metas are mixed and the question does not say which one: nothing is edited."""
        field = self._field(q)
        if field is None:
            return {}
        roles = {meta_role(mk) for mk in field.metas} - {None}
        if roles and q.address_role not in roles:
            return {}
        wanted = (q.address_role, None) if roles else (None,)
        return {
            part: mk for mk in field.metas if (part := meta_part(mk)) and meta_role(mk) in wanted
        }

    def _subject_kind(self, q: Question) -> IdentityKind | None:
        """The customer detail a question is about, asked openly or read out for a yes."""
        if kind := q.identity or self._edit_kind(q):
            return kind
        return next((k for tag, k in self._customer_tags.items() if tag in q.spoken), None)

    def _can_edit(self, q: Question) -> bool:
        """The script marks the field editable, and the policy allows updating this kind."""
        if not q.is_editable or self._field(q) is None:
            return False
        kind = self._edit_kind(q)
        if kind == IdentityKind.ADDRESS and not self._address_metas(q):
            return False
        allowed = self.s.editable_kinds
        return allowed is None or kind in allowed

    def _edit_kind(self, q: Question) -> IdentityKind | None:
        if q.identity:
            return q.identity
        field = self._field(q)
        return loader.identity_of(field.label) if field else None

    def _label(self, q: Question) -> str:
        if self._edit_kind(q) == IdentityKind.ADDRESS:
            return "billing address" if q.address_role == "billing" else "address"
        field = self._field(q)
        return field.label.lower() if field else "details"

    def _normalise(self, q: Question, value: str) -> str:
        kind = self._edit_kind(q)
        if kind == IdentityKind.EMAIL:
            return normalize_email(value)
        if kind == IdentityKind.PHONE:
            return phone_digits(value)
        if kind == IdentityKind.ACCOUNT_NUMBER:
            return alnum(value).upper()
        return value.strip()

    def _propose_address(self, q: Question, heard: dict[str, str]) -> str | None:
        """Add the parts said to the pending address change. A part equal to the record is taken
        out again; a part TPV360 does not let us edit is left out. Truthy when anything changes."""
        metas, field = self._address_metas(q), self._field(q)
        heard = dict(heard)
        if (number := heard.pop("house_number", "")) and "street" in metas:
            street = self._new_address.get("street") or field.metas[metas["street"]]
            if renumbered := with_house_number(street, number):
                heard["street"] = renumbered
        for part, value in heard.items():
            if part not in PARTS or not value:
                continue
            if part not in metas:
                self._flag(f"address_part_not_editable:{part}")
                continue
            current = field.metas[metas[part]]
            if _unchanged(part, current, value):
                self._new_address.pop(part, None)
            elif part != "street" or _street_like(value, current):
                self._new_address[part] = written_like(part, value, current)
        return "address" if self._new_address else None

    def _candidate_from(self, q: Question, t: Turn) -> str | None:
        """The new value the caller gave, when this detail may be updated."""
        if not self._can_edit(q):
            return None
        kind = self._edit_kind(q)
        if kind == IdentityKind.ADDRESS:
            keys = (*PARTS, "house_number")
            return self._propose_address(q, {k: t.fields[k] for k in keys if t.fields.get(k)})
        raw = (t.fields.get(kind.value) if kind else None) or t.value
        if not raw or not raw.strip():
            return None
        if kind == IdentityKind.EMAIL:
            email = email_from_speech(raw) or normalize_email(raw)
            return email if valid_email(email) else None
        return self._normalise(q, raw) or None

    def _current_value(self, q: Question) -> str:
        field = self._field(q)
        return next(iter(field.metas.values()), "") if field else ""

    def _same_as_record_said(self, q: Question, t: Turn, every_part: bool = False) -> bool:
        """The caller says the value we have. `every_part`: the optional parts too."""
        kind = self._edit_kind(q)
        if kind == IdentityKind.ADDRESS:
            parts = {p: t.fields[p] for p in PARTS if t.fields.get(p)}
            check = check_address(self._record_address(q), Address(**parts), self._required(q))
            if every_part and check.optional_mismatched:
                return False
            return bool(parts) and check.status == AddressStatus.MATCH
        raw = (t.fields.get(kind.value) if kind else None) or t.value
        return bool(raw and raw.strip()) and self._same_as_record(q, raw)

    def _same_as_record(self, q: Question, value: str) -> bool:
        record, kind = self._current_value(q), self._edit_kind(q)
        if kind == IdentityKind.EMAIL:
            return match_email(record, value)
        if kind == IdentityKind.PHONE:
            return match_phone(record, value)
        if kind == IdentityKind.ACCOUNT_NUMBER:
            return match_account(record, value)
        return bool(record.strip()) and record.strip().lower() == value.strip().lower()

    def _changes_for(self, q: Question) -> dict[str, str]:
        """meta_key -> new value for the editable field, only where something changes."""
        field = self._field(q)
        if self._edit_kind(q) == IdentityKind.ADDRESS:
            parts = {mk: part for part, mk in self._address_metas(q).items()}
            return {
                mk: self._new_address[parts[mk]]
                for mk in field.metas
                if parts.get(mk) in self._new_address
            }
        if self._edit_kind(q) == IdentityKind.NAME and {"first_name", "last_name"} <= set(
            field.metas
        ):
            first, _, last = self._candidate.strip().partition(" ")
            new = {"first_name": first, "last_name": last.split(" ")[-1] if last else ""}
            return {k: v for k, v in new.items() if v and v != field.metas[k]}
        mk = next(iter(field.metas))
        return {} if self._same_as_record(q, self._candidate) else {mk: self._candidate}

    def _spoken(self, q: Question, value: str) -> str:
        kind = self._edit_kind(q)
        if kind in (IdentityKind.EMAIL, IdentityKind.NAME):
            return spell_out(value)
        if kind in (IdentityKind.PHONE, IdentityKind.ACCOUNT_NUMBER):
            return say_digits(value)
        return value


def _unchanged(part: str, current: str, value: str) -> bool:
    """Exactly what the record has, once written the same way. Close is not the same here: a
    caller correcting one letter of the street means it."""
    if part == "street":
        return split_street(current) == split_street(value)
    if part in ("state", "zip"):
        return same_part(part, current, value) and (part != "zip" or bool(norm_zip(value)))
    return [alnum(w) for w in current.split()] == [alnum(w) for w in value.split()]


def _street_like(value: str, current: str) -> bool:
    """A street line, not a remark ("somewhere near the lake")."""
    if hear_address(value).parts.get("street") or any(c.isdigit() for c in value):
        return True
    return not any(c.isdigit() for c in current)
