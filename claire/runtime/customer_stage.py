"""Customer stage: CustomerEngine drives the script. Code speaks every line.

The LLM only fills tool arguments. Checked against the installed Pipecat 1.18
sources already used by the rep stage: `pipecat/flows/types.py` (NodeConfig,
ContextStrategy, FlowsFunctionSchema) and `pipecat/frames/frames.py`
(TTSSpeakFrame, EndFrame, STTUpdateSettingsFrame). Patterns copied from
`reference/pipecat_1_18_patterns.py` and `claire/runtime/rep_stage.py`.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from typing import Any

from loguru import logger
from pipecat.flows.manager import FlowManager
from pipecat.flows.types import (
    NO_RESPONSE,
    ContextStrategy,
    ContextStrategyConfig,
    FlowArgs,
    FlowsFunctionSchema,
    NodeConfig,
)
from pipecat.frames.frames import TTSSpeakFrame

from claire.config import Settings, engine_settings
from claire.domain.models import (
    Expect,
    IdentityKind,
    Intent,
    LeadScript,
    Outcome,
    QuestionType,
    Step,
    Turn,
)
from claire.matching.address import CODES, DIRECTIONS, STATES, SUFFIXES, norm_state
from claire.matching.email import email_from_speech
from claire.matching.identity import account_from_speech, phone_digits
from claire.matching.name import letters, said_name
from claire.matching.numbers import number_runs, zip_run
from claire.matching.spelling import parse_spelling
from claire.matching.spoken_address import hear_address
from claire.matching.utterance import (
    NEGATING,
    contradicts_yes,
    has_moved,
    is_pure_hold,
    is_question,
    is_repeat_request,
    is_slower_request,
    latest_value,
    plain,
    wants_update,
    yes_or_no,
)
from claire.runtime.turns import HeardTurn, merge, turn_book
from claire.script import phrases as P
from claire.script.engine import CustomerEngine
from claire.script.loader import render
from claire.script.phrases import GENERIC_GOODBYE
from claire.speech import alnum, for_speech
from claire.store.calls import CallState, Stage
from claire.tpv.ack import TPVUncertain

YES_NO_KIND = "yesno"
VALUE_KIND = "value"  # the words match the record, or add correct address parts
REPEAT_KIND = "repeat"
SLOWER_KIND = "slower"
HOLD_KIND = "hold"
RECHECK_KIND = "recheck"  # a yes or no heard too poorly to count
HOLD_SILENCE_SECONDS = 60.0
_IDENTITY_FIELDS = (
    "name",
    "street",
    "unit",
    "city",
    "county",
    "state",
    "zip",
    "country",
    "phone",
    "email",
    "dob",
    "account_number",
    "spelled",
)
_DIGIT_FIELDS = frozenset({"phone", "account_number", "dob", "zip"})
_DIGIT_KINDS = frozenset({IdentityKind.PHONE, IdentityKind.ACCOUNT_NUMBER, IdentityKind.DOB})
_SITUATIONS = ("answer", "partial", "correction", "update_request", "uncertain")
_END_REASONS = frozenset({"asked_for_human", "refuses_to_continue", "wrong_person", "other"})

_SIDE = (
    "If the caller asks something, makes small talk, or asks to hear it again instead of "
    "answering, call answer_question with the closest topic (other if none fits); code answers "
    "and repeats the question. Never answer them yourself, never invent facts. "
    "hold_on only when they ask you to wait. end_call_request if they refuse to continue, ask "
    "for a person, or say this is the wrong person."
)
_FIXES = (
    "If the caller corrects themselves (sorry, I meant..., actually, no it's...), use only what "
    "they settled on. Set situation: answer, partial (only some of it), correction (they fix "
    "something said before), update_request (they ask to change what is on file, or say they moved "
    "or have a new one), uncertain (they are not sure). "
)
YES_TASK = (
    "The caller is answering a yes or no question. Do not speak. "
    "Call submit_answer with intent yes, no, or unclear. A condition or a doubt is unclear, not "
    "yes. If they give a different value instead of a yes, intent is no and value is what they "
    "said. " + _FIXES + _SIDE
)
VALUE_TASK = (
    "The caller is stating a value. Do not speak. "
    "Call submit_identity with only the parts you heard, in any order. Never fill in a part they "
    "did not say, such as a state you know from the ZIP code or city. "
    "Digit fields are taken from the transcript by code; do not invent digits. " + _FIXES + _SIDE
)
SPELL_TASK = (
    "The caller is spelling, or says the name or email again in full. Do not speak. Call "
    "submit_identity: spelled with the letters, or name / email with the full value. Do not "
    "correct the spelling. Code reads the transcript for the letters. " + _FIXES + _SIDE
)

NodeResult = tuple[dict[str, str], Any]


def yes_no_intent(text: str) -> Intent | None:
    """A clear yes or no, and nothing else. Questions and holds are not this."""
    if is_question(text):
        return None
    said = yes_or_no(text)
    if said is None:
        return None
    return Intent.YES if said else Intent.NO


def fast_kind(node: str, text: str) -> str:
    """Yes/no nodes skip the LLM only for a clear yes or no."""
    if node.startswith("customer_yes_") and yes_no_intent(text) is not None:
        return YES_NO_KIND
    return ""


def customer_fast_kind(fm: FlowManager, turn: HeardTurn) -> str:
    """What code can do with these words without the model: a clear yes or no, an answer that
    matches the record, "say that again", "give me a second". "" for everything else.

    Judged against the engine, not the node name: the engine is already on the next question
    while its line is being spoken."""
    engine = fm.state.get("engine")
    if not isinstance(engine, CustomerEngine) or engine.finished:
        return ""
    if is_repeat_request(turn.text):
        return REPEAT_KIND
    if is_slower_request(turn.text) and len(plain(turn.text).split()) <= 10:
        return SLOWER_KIND
    if is_pure_hold(turn.text):
        return HOLD_KIND
    if engine.expect is Expect.YES_NO:
        if yes_no_intent(turn.text) is None:
            return ""
        return RECHECK_KIND if _heard_poorly(fm, engine, turn) else YES_NO_KIND
    settings = fm.state.get("settings")
    if not getattr(settings, "identity_fast_match", True) or _needs_reading(turn.text):
        return ""
    whole = merge([*turn_book(fm).open, turn])
    if whole is not None and engine.settles(_identity_turn(engine, {}, whole)):
        return VALUE_KIND
    return ""


def _needs_reading(text: str) -> bool:
    """A question, a request or a "not" in the words: a match alone does not tell the meaning."""
    words = set(plain(text).split()) - {"no", "nope", "nah"}
    return is_question(text) or wants_update(text) or has_moved(text) or bool(words & NEGATING)


def _heard_poorly(fm: FlowManager, engine: CustomerEngine, turn: HeardTurn) -> bool:
    """Experimental (BACKGROUND_SPEECH_GUARD). A faint "yes" may be someone else in the room.
    It is asked again once per prompt; the answer to that counts, however it is heard."""
    settings = fm.state.get("settings")
    if not getattr(settings, "background_speech_guard", False) or turn.confidence <= 0:
        return False
    if turn.confidence >= settings.yes_no_min_confidence:
        return False
    return fm.state.get("rechecked_key") != engine.turn_key


def is_customer_node(node: str) -> bool:
    return node.startswith("customer_")


def node_for_step(fm: FlowManager, step: Step) -> NodeConfig:
    """Flows node for one engine step. Code speaks `step.say` unchanged."""
    if step.done:
        return _done_node(step.say)
    name = _node_name(step)
    expect = step.expect
    task = {Expect.VALUE: VALUE_TASK, Expect.SPELLING: SPELL_TASK}.get(expect, YES_TASK)
    patient = expect in (Expect.VALUE, Expect.SPELLING)
    guarded = _includes_statement(fm, step.say)
    pre: list[dict[str, Any]] = [
        {
            "type": "tune_capture",
            "handler": _tune,
            "patient": patient,
        },
        {
            "type": "protect_reads",
            "handler": _protect,
            "protected": guarded,
        },
        {
            "type": "remember_prompt",
            "handler": _remember_prompt,
            "text": step.say,
        },
        {
            "type": "guard_statement",
            "handler": _guard_statement,
            "text": step.say if guarded else "",
        },
    ]
    if patient:
        pre.append({"type": "arm_nova", "handler": _arm_nova, "node": name})
    else:
        pre.append({"type": "disarm_nova", "handler": _disarm_nova})
    if step.waiting:
        pre.append({"type": "arm_customer_hold", "handler": arm_customer_hold})
    else:
        pre.append({"type": "cancel_customer_hold", "handler": _cancel_hold_action})
    pre.append({"type": "tts_say", "text": step.say})
    return NodeConfig(
        name=name,
        task_messages=[{"role": "developer", "content": task}],
        functions=_tools(expect),
        pre_actions=pre,
        respond_immediately=False,
        context_strategy=ContextStrategyConfig(strategy=ContextStrategy.RESET),
    )


async def begin_customer(fm: FlowManager) -> NodeResult:
    """Start the script that validate-lead already stored. No second TPV call."""
    script = fm.state.get("script")
    if not isinstance(script, LeadScript):
        from claire.runtime.rep_stage import PREFLIGHT_LINE, _end

        return await _end(fm, PREFLIGHT_LINE, flag="script_preflight_failed")
    engine = CustomerEngine(script, engine_settings(_settings(fm)))
    fm.state["engine"] = engine
    book = turn_book(fm)  # what was said while the phone changed hands answers nothing
    book.take_open()
    book.take_waiting()
    step = engine.start()
    await _remember(fm)
    _log_step(fm, "customer start")
    return {"status": "ok"}, node_for_step(fm, step)


def _begin_turn(fm: FlowManager) -> bool:
    """Take the caller's words for this handler, once. False when another tool call of the same
    model run already used them: one answer never counts for two questions."""
    book = turn_book(fm)
    turn = book.take_open()
    if turn is None:
        if book.seen:
            return False
        raw = fm.state.get("last_transcript")  # no pipeline in front (direct handler use)
        hearing = fm.state.get("id_hearing")
        turn = HeardTurn(
            raw if isinstance(raw, str) else "",
            "",
            "",
            hearing=hearing if isinstance(hearing, dict) else None,
        )
    fm.state.pop("id_hearing", None)
    fm.state["heard"] = turn
    return True


def _ignored(fm: FlowManager) -> NodeResult:
    _log_step(fm, "second tool call for one answer ignored")
    return {"status": "ignored"}, NO_RESPONSE


async def _unreadable(fm: FlowManager, exc: Exception) -> NodeResult:
    """Reading the words failed. Nothing was decided: ask again."""
    _log(fm, "customer answer not readable: {}", type(exc).__name__)
    return await repeat_fallback(fm)


async def submit_answer(args: FlowArgs, fm: FlowManager) -> NodeResult:
    from claire.runtime.turn_guard import arm_silence_watchdog

    if not _begin_turn(fm):
        return _ignored(fm)
    arm_silence_watchdog(fm)
    if _hold_requested(fm):
        return await _hold(fm)
    repeated = _repeat_if_talked_over(fm)
    if repeated is not None:
        return repeated
    engine, heard = _engine(fm), _heard(fm)
    intent = _grounded_intent(_intent(args.get("intent")), heard.text)
    kind = engine.capture_kind
    value = _text(args.get("value")) or None
    if kind in _DIGIT_KINDS or kind is IdentityKind.ADDRESS:
        value = None  # read from the transcript, never from the model
    try:
        fields = _spoken_fields(kind, heard.text, engine.asking_part)
    except Exception as exc:
        return await _unreadable(fm, exc)
    turn = Turn(
        intent=intent,
        value=value,
        fields=fields,
        quote=heard.text or _text(args.get("quote")),
        wants_update=args.get("situation") == "update_request",
    )
    return await _apply(fm, turn)


async def submit_identity(args: FlowArgs, fm: FlowManager) -> NodeResult:
    from claire.runtime.turn_guard import arm_silence_watchdog

    if not _begin_turn(fm):
        return _ignored(fm)
    arm_silence_watchdog(fm)
    fields = {key: _text(args.get(key)) for key in _IDENTITY_FIELDS}
    fields = {key: value for key, value in fields.items() if value}
    if _hold_requested(fm, answered=bool(fields)):
        return await _hold(fm)
    repeated = _repeat_if_talked_over(fm)
    if repeated is not None:
        return repeated
    try:
        turn = _identity_turn(_engine(fm), fields, _heard(fm))
    except Exception as exc:
        return await _unreadable(fm, exc)
    value = _text(args.get("value")) or None
    if value and turn.fields.keys() <= {"name"} and _engine(fm).capture_kind is None:
        turn = turn.model_copy(update={"value": value})
    if args.get("situation") == "update_request":
        turn = turn.model_copy(update={"wants_update": True})
    return await _apply(fm, turn)


def _identity_turn(engine: CustomerEngine, fields: dict[str, str], heard: HeardTurn) -> Turn:
    """The answer as evidence: the caller's words from both recognizers, with the model's
    structure only where those words support it."""
    kind, expect, asking = engine.capture_kind, engine.expect, engine.asking_part
    flux, nova = heard.text, heard.nova_text
    primary = primary_reading(kind, expect, fields, flux, nova=nova, asking=asking)
    alternates = _alternates(kind, expect, primary, flux, nova, asking=asking)
    return Turn(intent=Intent.VALUE, fields=primary, quote=flux, alternates=alternates)


def _grounded_intent(claimed: Intent, text: str) -> Intent:
    """The caller's own words outrank the model's reading of them."""
    said = yes_or_no(text)
    if said is not None:
        return Intent.YES if said else Intent.NO
    if claimed is Intent.YES and contradicts_yes(text):
        return Intent.UNCLEAR
    return claimed


async def submit_fast(fm: FlowManager, kind: str) -> NodeResult:
    """Code path for a claimed turn. The LLM run was already dropped."""
    if not _begin_turn(fm):
        return _ignored(fm)
    engine, heard = _engine(fm), _heard(fm)
    if kind == REPEAT_KIND:
        return {"status": "repeat"}, node_for_step(fm, engine.repeat())
    if kind == SLOWER_KIND:
        step = engine.repeat()
        say = P.join(P.SLOWER, step.say)
        return {"status": "repeat"}, node_for_step(fm, step.model_copy(update={"say": say}))
    if kind == HOLD_KIND:
        return await _hold(fm)
    if kind == RECHECK_KIND:
        fm.state["rechecked_key"] = engine.turn_key
        _log_step(fm, "customer answer heard with low confidence, asked again")
        step = engine.repeat()
        say = P.join(P.REASK_YES_NO, step.say)
        return {"status": "recheck"}, node_for_step(fm, step.model_copy(update={"say": say}))
    repeated = _repeat_if_talked_over(fm)
    if repeated is not None:
        return repeated
    if kind == VALUE_KIND:
        return await _apply(fm, _identity_turn(engine, {}, heard))
    intent = yes_no_intent(heard.text)
    if intent is None:
        return await repeat_fallback(fm)
    return await _apply(fm, Turn(intent=intent, quote=heard.text))


async def repeat_fallback(fm: FlowManager) -> NodeResult:
    """Nothing usable was understood: say so and repeat the pending question. Code speaks."""
    from claire.runtime.rep_stage import REPEAT_FALLBACK
    from claire.runtime.turn_guard import arm_silence_watchdog

    arm_silence_watchdog(fm)
    await _speak(fm, REPEAT_FALLBACK)
    pending = _pending(fm)
    if pending:
        await _speak(fm, pending)
    # NO_RESPONSE: no second LLM run, which would only end silent and repeat again.
    return {"status": "repeated"}, NO_RESPONSE


async def answer_question(args: FlowArgs, fm: FlowManager) -> NodeResult:
    """A side question or small talk: a fixed answer from the script, then the question again."""
    from claire.runtime.asides import TOPICS, answer
    from claire.runtime.turn_guard import arm_silence_watchdog

    if not _begin_turn(fm):
        return _ignored(fm)
    arm_silence_watchdog(fm)
    topic = args.get("topic")
    if topic not in TOPICS:
        topic = "other"
    engine = _engine(fm)
    _log_step(fm, f"customer aside topic={topic}")
    if topic in ("repeat", "slow_down"):
        step = engine.repeat()
        say = step.say if topic == "repeat" else P.join(P.SLOWER, step.say)
        return {"status": "repeat"}, node_for_step(fm, step.model_copy(update={"say": say}))
    sentence = answer(topic, engine, opening_text=_settings(fm).opening_text)
    step = engine.aside(sentence)
    await _remember(fm)
    return {"status": "aside"}, node_for_step(fm, step)


async def recover_customer_silence(fm: FlowManager) -> None:
    """The model gave no tool call, or no reply at all. Read the answer from the caller's words;
    only when they hold none is the question asked again."""
    if fm.state.get("ended") or fm.state.get("closed"):
        return
    if turn_book(fm).started_key is not None:
        return  # the caller cut the model off and is still speaking: both parts are read then
    if not _begin_turn(fm):
        return  # a handler already answered this turn
    turn = _read_without_model(_engine(fm), _heard(fm))
    if turn is None:
        await repeat_fallback(fm)
        return
    _log_step(fm, "customer answer read without the model")
    await surface_customer(fm, await _apply(fm, turn))


def _read_without_model(engine: CustomerEngine, heard: HeardTurn) -> Turn | None:
    if engine.finished or is_question(heard.text):
        return None
    kind = engine.capture_kind
    if engine.expect is Expect.YES_NO:
        fields = _spoken_fields(kind, heard.text, engine.asking_part)
        if not fields:
            return None
        return Turn(intent=Intent.NO, fields=fields, quote=heard.text)
    turn = _identity_turn(engine, {}, heard)
    if kind is IdentityKind.NAME:
        usable = said_name(heard.text) or parse_spelling(heard.text)
    elif kind is IdentityKind.EMAIL:
        usable = email_from_speech(heard.text)
    else:
        usable = any(turn.fields.values())
    return turn if usable else None


async def hold_on(args: FlowArgs, fm: FlowManager) -> NodeResult:
    """Accepted only when the caller asked to wait. Otherwise repeat the question."""
    del args
    from claire.runtime.turn_guard import arm_silence_watchdog

    if not _begin_turn(fm):
        return _ignored(fm)
    arm_silence_watchdog(fm)
    if not _hold_requested(fm):
        _log_step(fm, "customer hold rejected")
        return await repeat_fallback(fm)
    return await _hold(fm)


async def _hold(fm: FlowManager) -> NodeResult:
    step = _engine(fm).hold()
    return {"status": "holding"}, node_for_step(fm, step)


async def end_call_request(args: FlowArgs, fm: FlowManager) -> NodeResult:
    reason = args.get("reason")
    if reason not in _END_REASONS:
        reason = "other"
    _engine(fm).abort()
    await _remember(fm)
    return await _finish(fm, GENERIC_GOODBYE, flag=f"end_call:{reason}")


async def surface_customer(fm: FlowManager, result: NodeResult) -> None:
    """Fast-path transitions are not inside a tool return, so code moves the node."""
    _status, node = result
    if node is None or node is NO_RESPONSE:
        return
    from claire.runtime.rep_stage import hang_up, move_to

    try:
        moved = await move_to(fm, node)
    except Exception as exc:
        _log(fm, "customer transition failed: {}", type(exc).__name__)
        moved = False
    if moved:
        return
    text = _node_text(node)
    if isinstance(_status, dict) and _status.get("status") == "ended":
        await hang_up(fm, text or GENERIC_GOODBYE)
        return
    if text:
        await _speak(fm, text)


async def customer_handler_failed(fm: FlowManager, exc: Exception) -> NodeResult:
    _log(fm, "customer handler failed: {}", type(exc).__name__)
    from claire.runtime.rep_stage import UNCERTAIN_LINE

    return await _finish(fm, UNCERTAIN_LINE, flag="tpv_uncertain")


async def arm_customer_hold(action: dict[str, Any], fm: FlowManager) -> None:
    del action
    await cancel_customer_hold(fm)
    fm.state["holding"] = True
    fm.state["customer_hold_task"] = asyncio.create_task(_hold_wait(fm))


async def cancel_customer_hold(fm: FlowManager) -> None:
    fm.state["holding"] = False
    task = fm.state.get("customer_hold_task")
    if task is None or task.done() or task is asyncio.current_task():
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def _tools(expect: Expect) -> list[FlowsFunctionSchema]:
    """At most five: answer, (identity), side question, hold, end."""
    tools = [_answer_tool(), _question_tool(), _hold_tool(), _end_tool()]
    if expect in (Expect.VALUE, Expect.SPELLING):
        tools.insert(1, _identity_tool())
    return tools


def _answer_tool() -> FlowsFunctionSchema:
    return FlowsFunctionSchema(
        name="submit_answer",
        description="Record a yes, no, or unclear. Do not speak.",
        properties={
            "intent": {"type": "string", "enum": ["yes", "no", "unclear"]},
            "situation": {"type": "string", "enum": list(_SITUATIONS)},
            "value": {"type": "string", "description": "Optional correction, not a digit field."},
            "quote": {"type": "string"},
        },
        required=["intent"],
        handler=submit_answer,
    )


def _identity_tool() -> FlowsFunctionSchema:
    properties: dict[str, Any] = {
        key: {"type": "string"} for key in (*_IDENTITY_FIELDS, "value", "quote")
    }
    properties["situation"] = {"type": "string", "enum": list(_SITUATIONS)}
    return FlowsFunctionSchema(
        name="submit_identity",
        description=(
            "Record the caller's stated value. Include account_number when they say one. "
            "Do not speak. Code replaces phone, account_number, zip and dob from the transcript."
        ),
        properties=properties,
        required=[],
        handler=submit_identity,
    )


def _question_tool() -> FlowsFunctionSchema:
    from claire.runtime.asides import TOPIC_HELP, TOPICS

    return FlowsFunctionSchema(
        name="answer_question",
        description=(
            "The caller asked something or made small talk instead of answering. Pick the "
            f"closest topic: {TOPIC_HELP}. Do not speak; code answers and repeats the question."
        ),
        properties={"topic": {"type": "string", "enum": list(TOPICS)}},
        required=["topic"],
        handler=answer_question,
    )


def _hold_tool() -> FlowsFunctionSchema:
    return FlowsFunctionSchema(
        name="hold_on",
        description="The caller needs a moment. Do not speak.",
        properties={},
        required=[],
        handler=hold_on,
    )


def _end_tool() -> FlowsFunctionSchema:
    return FlowsFunctionSchema(
        name="end_call_request",
        description="The caller wants to stop, speak to a person, or says this is the wrong call.",
        properties={
            "reason": {
                "type": "string",
                "enum": ["asked_for_human", "refuses_to_continue", "wrong_person", "other"],
            }
        },
        required=["reason"],
        handler=end_call_request,
    )


async def _apply(fm: FlowManager, turn: Turn) -> NodeResult:
    await cancel_customer_hold(fm)
    engine = _engine(fm)
    try:
        step = engine.handle(turn)
    except Exception as exc:
        return await customer_handler_failed(fm, exc)
    await _remember(fm)
    if step.edits:
        step = await _run_edits(fm, step)
    if step.done:
        return await _complete(fm, step)
    return {"status": "ok"}, node_for_step(fm, step)


async def _run_edits(fm: FlowManager, step: Step) -> Step:
    """Edit-tag in order; stop at the first failure. Never resent (fail closed)."""
    await _speak(fm, step.say)
    engine = _engine(fm)
    client = fm.state.get("tpv")
    ok = client is not None
    acknowledged = 0
    fm.state["checking"] = True
    task = asyncio.create_task(_fillers(fm))
    try:
        for request in step.edits if ok else []:
            try:
                await client.edit_tag(request)
                acknowledged += 1
            except TPVUncertain:
                _log_step(fm, "edit-tag not acknowledged")
                ok = False
                break
            except Exception as exc:
                _log(fm, "edit-tag failed: {}", type(exc).__name__)
                ok = False
                break
        if not ok:
            _log_step(fm, f"edit-tag acknowledged={acknowledged} of={len(step.edits)}")
        return engine.on_edit_result(ok, acknowledged)
    finally:
        fm.state["checking"] = False
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _complete(fm: FlowManager, step: Step) -> NodeResult:
    """The script ended. Say the hold line, close once (finalize inside), then the closing."""
    await _speak(fm, step.say)
    return await _finish(fm, None, flag=None)


async def _finish(fm: FlowManager, text: str | None, *, flag: str | None) -> NodeResult:
    """End the call once. `text` None: the closing finalize produced, if any."""
    async with _lock(fm):
        if fm.state.get("ended"):
            return {"status": "ended"}, NO_RESPONSE
        fm.state["ended"] = True
    await cancel_customer_hold(fm)
    from claire.runtime.rep_stage import finish_call

    await finish_call(fm, flag or "customer_done")
    if text is None:
        text = _closing(fm)
    return {"status": "ended"}, _done_node(text)


def _closing(fm: FlowManager) -> str:
    """The TPV360 closing when finalize sent it; a goodbye for a finished script without
    one; nothing after an early end, whose last step already said goodbye."""
    from claire.script.finalize import FinalResult

    result = fm.state.get("final_result")
    if isinstance(result, FinalResult) and result.closing:
        return result.closing
    engine = fm.state.get("engine")
    outcome = engine.outcome if isinstance(engine, CustomerEngine) else None
    if outcome in (Outcome.VERIFIED, Outcome.DECLINED):
        return GENERIC_GOODBYE
    return ""


def _done_node(text: str) -> NodeConfig:
    return NodeConfig(
        name="end",
        task_messages=[],
        functions=[],
        pre_actions=[{"type": "end_conversation", "text": text}],
        respond_immediately=False,
    )


def primary_reading(
    kind: IdentityKind | None,
    expect: Expect,
    fields: dict[str, str],
    flux: str,
    *,
    nova: str = "",
    asking: str | None = None,
) -> dict[str, str]:
    """The main reading of an answer: the caller's words, structured.

    The model's parts are kept only when the words contain them (`_grounded`); it never supplies
    digits, and never a state it worked out from a ZIP code. What it left out is read from the
    transcript."""
    reading = _grounded(fields, [flux, nova])
    if kind is IdentityKind.ADDRESS:
        heard = hear_address(flux, asking)
        parts = dict(heard.parts)
        street, model = parts.get("street", ""), reading.get("street", "")
        if model and not set(plain(street).split()) <= set(plain(model).split()):
            parts.pop("street", None)  # the model separated the street name better
        reading.update(parts)
        if heard.house_number:
            reading["house_number"] = heard.house_number
    elif kind is IdentityKind.EMAIL and expect is not Expect.SPELLING:
        reading["email"] = email_from_speech(flux) or reading.get("email") or flux.strip()
    elif expect is Expect.SPELLING:
        if not reading.get("spelled") and not reading.get(kind.value if kind else ""):
            reading["spelled"] = flux.strip()
    elif kind is IdentityKind.NAME and not reading.get("name"):
        reading["name"] = flux.strip()
    reading.update(_digit_reading(kind, flux))
    return {key: value for key, value in reading.items() if value}


def _alternates(
    kind: IdentityKind | None,
    expect: Expect,
    primary: dict[str, str],
    flux: str,
    nova: str,
    *,
    asking: str | None = None,
) -> list[dict[str, str]]:
    """Other readings of the same answer: the raw transcript, then Nova's. The engine uses one
    only when it matches the record."""
    readings: list[dict[str, str]] = []

    def add(reading: dict[str, str]) -> None:
        reading = {key: value for key, value in reading.items() if value}
        if reading and reading != primary and reading not in readings:
            readings.append(reading)

    for text in (flux, nova):
        reading = _text_reading(kind, expect, text)
        if text is nova:
            reading.update(_digit_reading(kind, text))
        if kind is IdentityKind.ADDRESS and reading:
            # Street and ZIP from the raw text; state, city... as the model heard them.
            reading = {**primary, **reading}
        add(reading)
    if kind is IdentityKind.ADDRESS:
        for text in (flux, nova):
            heard = hear_address(text, asking)
            if text is nova and heard.parts:
                add({**primary, **heard.parts})
            if heard.other:
                add({**primary, **heard.other})
    return readings


_THIRD_PARTY = frozenset(
    "husband wife son daughter father mother dad mom brother sister friend boss behalf".split()
)


def _grounded(fields: dict[str, str], texts: list[str]) -> dict[str, str]:
    """The model's fields that the caller's words support. Digit fields never pass."""
    kept = {key: value for key, value in fields.items() if key not in _DIGIT_FIELDS}
    said = [text for text in texts if text.strip()]
    if not said:
        return kept
    return {key: v for key, v in kept.items() if any(_supports(t, key, v) for t in said)}


def _supports(text: str, key: str, value: str) -> bool:
    words = set(plain(text).replace("'", "").split())
    if key == "name":
        denied = words & ({w.replace("'", "") for w in NEGATING} - {"no", "nope", "nah"})
        if (denied or words & _THIRD_PARTY) and said_name(text) is None:
            return False  # "I'm not Tony Stark", "Tony Stark is my husband"
        return _in_order(letters(value), letters(text))
    if key == "state":
        code = norm_state(value)
        heard = {norm_state(hear_address(text, "state").parts.get("state"))}
        heard |= {c for name, c in STATES.items() if name in plain(text)}
        heard |= {w.upper() for w in words if w.upper() in CODES and w.upper() in text}
        return code is not None and code in heard
    if key in ("street", "unit", "city", "county", "country"):
        known = {_street_word(w) for w in words}
        return all(
            _street_word(w) in known
            for w in plain(value).replace("'", "").split()
            if w.isalpha() and len(w) > 2
        )
    return _in_order(alnum(value), _characters(text))


def _street_word(word: str) -> str:
    return SUFFIXES.get(word) or DIRECTIONS.get(word) or word


def _characters(text: str) -> str:
    """The letters and digits of what was said, number words as digits."""
    out, at = "", 0
    for run in number_runs(text):
        out += text[at : run.start] + run.digits
        at = run.end
    return alnum(out + text[at:]) + alnum(text)


def _in_order(part: str, whole: str) -> bool:
    """Every character of `part`, in order, inside `whole` ("S as in Sam" holds the S)."""
    rest = iter(whole)
    return bool(part) and all(ch in rest for ch in part)


def _spoken_fields(kind: IdentityKind | None, text: str, asking: str | None) -> dict[str, str]:
    """A value given where a yes or no was asked: a correction, in the caller's own words."""
    if kind is IdentityKind.ADDRESS:
        heard = hear_address(text, asking)
        return {
            **heard.parts,
            **({"house_number": heard.house_number} if heard.house_number else {}),
        }
    if kind is IdentityKind.EMAIL:
        email = email_from_speech(text)
        return {"email": email} if email else {}
    reading = _digit_reading(kind, text)
    value = next(iter(reading.values()), "")
    enough = kind is IdentityKind.DOB or sum(c.isdigit() for c in value) >= 4
    return reading if enough and any(c.isdigit() for c in value) else {}


def _digit_reading(kind: IdentityKind | None, text: str) -> dict[str, str]:
    if not text.strip():
        return {}
    if kind in (IdentityKind.PHONE, IdentityKind.ACCOUNT_NUMBER):
        read = phone_digits if kind is IdentityKind.PHONE else account_from_speech
        settled = read(latest_value(text))  # "... 0124, sorry, 217 555 0123"
        return {kind.value: settled if len(settled) >= 7 else read(text)}
    if kind is IdentityKind.DOB:
        return {"dob": _dob(text)}
    if kind is IdentityKind.ADDRESS:
        zip_code = zip_run(text)
        # Read together with the street: five digits before a street name are its number.
        if zip_code and hear_address(text).parts.get("zip"):
            return {"zip": hear_address(text).parts["zip"][:5]}
    return {}


def _text_reading(kind: IdentityKind | None, expect: Expect, text: str) -> dict[str, str]:
    """A raw reading for the non-digit parts. The engine keeps it only if it matches."""
    spoken = text.strip()
    if not spoken:
        return {}
    if expect is Expect.SPELLING:
        return {"spelled": spoken}
    if kind is IdentityKind.NAME:
        return {"name": spoken}
    if kind is IdentityKind.EMAIL:
        return {"email": spoken}
    if kind is IdentityKind.ADDRESS:
        return _address_text(spoken)
    return {}


def _address_text(text: str) -> dict[str, str]:
    """The whole answer as the street, without the ZIP code: a named place is found inside it."""
    found = zip_run(text)
    street = text.strip()
    if found:
        street = re.sub(r"\s+", " ", text[: found.start] + text[found.end :]).strip(" ,.")
    out: dict[str, str] = {}
    if street:
        out["street"] = street
    if found:
        out["zip"] = found.digits[:5]
    return out


def _dob(text: str) -> str:
    """Eight digits said one by one or in groups ("oh one, fifteen, nineteen eighty") are
    MM/DD/YYYY (US callers). Other forms ("January 15, 1980") pass through to the matcher."""
    runs = number_runs(text)
    if len(runs) == 1 and len(runs[0].digits) == 8 and len(runs[0].groups[0][0]) != 4:
        d = runs[0].digits
        return f"{d[:2]}/{d[2:4]}/{d[4:]}"
    return text.strip()


def _includes_statement(fm: FlowManager, say: str) -> bool:
    engine = fm.state.get("engine")
    if not isinstance(engine, CustomerEngine):
        return False
    for question in engine.script.questions:
        if question.qtype is not QuestionType.STATEMENT:
            continue
        # Rendered exactly as the engine says statements (unverified details left out).
        spoken = for_speech(
            render(engine.script, question.spoken, question.lead_id, engine.withheld_tags())
        )
        if spoken and spoken in say:
            return True
    return False


def _repeat_if_talked_over(fm: FlowManager) -> NodeResult | None:
    if not fm.state.get("guarded_say"):
        return None
    speech = fm.state.get("speech")
    take = getattr(speech, "take_overlap", None)
    if not callable(take) or not take():
        return None
    fm.state["guarded_say"] = ""
    step = _engine(fm).repeat()
    return {"status": "repeated"}, node_for_step(fm, step)


def _hold_requested(fm: FlowManager, *, answered: bool = False) -> bool:
    """ "Hold on, let me check." An answer with the word in it ("no wait, it's Stark") is not."""
    from claire.runtime.id_fast import contains_hold_phrase

    text = _heard(fm).text
    if is_pure_hold(text):
        return True
    if answered or yes_or_no(text) is not None or has_moved(text) or wants_update(text):
        return False
    return contains_hold_phrase(text)


def _node_name(step: Step) -> str:
    kind = {
        Expect.YES_NO: "yes",
        Expect.VALUE: "value",
        Expect.SPELLING: "spell",
    }.get(step.expect, "wait")
    key = (step.question_key or "wait").replace(":", "_")
    return f"customer_{kind}_{key}"


def _intent(value: object) -> Intent:
    if value == "yes":
        return Intent.YES
    if value == "no":
        return Intent.NO
    return Intent.UNCLEAR


def _text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _heard(fm: FlowManager) -> HeardTurn:
    turn = fm.state.get("heard")
    return turn if isinstance(turn, HeardTurn) else HeardTurn("", "", "")


def _pending(fm: FlowManager) -> str:
    raw = fm.state.get("pending_prompt")
    return raw if isinstance(raw, str) else ""


def _engine(fm: FlowManager) -> CustomerEngine:
    engine = fm.state.get("engine")
    if not isinstance(engine, CustomerEngine):
        raise TPVUncertain("customer engine missing")
    return engine


def _settings(fm: FlowManager) -> Settings:
    settings = fm.state.get("settings")
    if not isinstance(settings, Settings):
        raise TPVUncertain("call settings missing")
    return settings


def _tpv(fm: FlowManager) -> Any:
    client = fm.state.get("tpv")
    if client is None:
        raise TPVUncertain("tpv client missing")
    return client


def _lock(fm: FlowManager) -> asyncio.Lock:
    lock = fm.state.get("end_lock")
    if not isinstance(lock, asyncio.Lock):
        lock = asyncio.Lock()
        fm.state["end_lock"] = lock
    return lock


async def _remember(fm: FlowManager) -> None:
    engine = fm.state.get("engine")
    if not isinstance(engine, CustomerEngine):
        return
    from claire.runtime.rep_stage import remember

    def apply(state: CallState) -> None:
        if state.stage is not Stage.ENDED:
            state.stage = Stage.CUSTOMER
        state.staged_answers = list(engine.staged)
        state.outcome = engine.outcome
        for flag in engine.flags:
            if flag not in state.flags:
                state.flags.append(flag)

    await remember(fm, apply)


async def _speak(fm: FlowManager, text: str) -> None:
    if not text:
        return
    worker = fm.state.get("worker")
    if worker is None:
        return
    try:
        await worker.queue_frame(TTSSpeakFrame(text=text, append_to_context=False))
    except Exception as exc:
        _log(fm, "customer speak failed: {}", type(exc).__name__)


async def _fillers(fm: FlowManager) -> None:
    from claire.runtime.rep_stage import FILLER, filler_schedule

    elapsed = 0.0
    for at, text in filler_schedule(_settings(fm).filler_after_ms):
        await asyncio.sleep(at - elapsed)
        elapsed = at
        if text != FILLER:  # the hold line already said "one moment"
            await _speak(fm, text)


async def _hold_wait(fm: FlowManager) -> None:
    try:
        await asyncio.sleep(HOLD_SILENCE_SECONDS)
        if not fm.state.get("holding") or fm.state.get("ended"):
            return
        await _speak(fm, "I'm still here whenever you're ready.")
        await asyncio.sleep(_settings(fm).idle_seconds)
    except asyncio.CancelledError:
        return
    if fm.state.get("ended") or not fm.state.get("holding"):
        return
    fm.state["holding"] = False
    _engine(fm).abort()
    result = await _finish(fm, GENERIC_GOODBYE, flag="idle_timeout")
    await surface_customer(fm, result)


async def _tune(action: dict[str, Any], fm: FlowManager) -> None:
    from claire.runtime.rep_stage import enrollment_keyterms, tune_stt

    patient = bool(action.get("patient"))
    script = fm.state.get("script")
    terms = enrollment_keyterms(script) if isinstance(script, LeadScript) else []
    stored = fm.state.get("keyterms")
    if isinstance(stored, list) and stored:
        terms = list(stored)
    try:
        await tune_stt(fm, terms, patient)
    except Exception as exc:
        _log(fm, "stt tune failed: {}", type(exc).__name__)


async def _protect(action: dict[str, Any], fm: FlowManager) -> None:
    from claire.runtime.rep_stage import protect_reads

    await protect_reads(action, fm)


async def _remember_prompt(action: dict[str, Any], fm: FlowManager) -> None:
    from claire.runtime.rep_stage import remember_prompt

    await remember_prompt(action, fm)


async def _guard_statement(action: dict[str, Any], fm: FlowManager) -> None:
    text = action.get("text")
    fm.state["guarded_say"] = text if isinstance(text, str) else ""
    # An overlap from an earlier line must not repeat this one.
    take = getattr(fm.state.get("speech"), "take_overlap", None)
    if callable(take):
        take()


async def _arm_nova(action: dict[str, Any], fm: FlowManager) -> None:
    from claire.runtime.nova_id import arm_nova

    await arm_nova(action, fm)


async def _disarm_nova(action: dict[str, Any], fm: FlowManager) -> None:
    from claire.runtime.nova_id import disarm_nova

    await disarm_nova(action, fm)


async def _cancel_hold_action(action: dict[str, Any], fm: FlowManager) -> None:
    del action
    await cancel_customer_hold(fm)


def _node_text(node: object) -> str:
    actions = node.get("pre_actions", []) if isinstance(node, dict) else []
    for action in actions:
        if isinstance(action, dict) and action.get("type") in {"tts_say", "end_conversation"}:
            spoken = action.get("text")
            if isinstance(spoken, str):
                return spoken
    return ""


def _log(fm: FlowManager, message: str, *args: object) -> None:
    call_sid = fm.state.get("call_sid")
    if not isinstance(call_sid, str):
        call_sid = ""
    logger.bind(call_sid=call_sid).error(message, *args)


def _log_step(fm: FlowManager, message: str) -> None:
    call_sid = fm.state.get("call_sid")
    if not isinstance(call_sid, str):
        call_sid = ""
    logger.bind(call_sid=call_sid).info(message)
