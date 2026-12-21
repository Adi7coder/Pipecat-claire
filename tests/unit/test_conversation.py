"""How a customer really talks, through the real pipeline: corrections, late and waiting replies,
a silent or wrong model, a second voice. Persona Priya Sharma (fake), real script (client 161)."""

from __future__ import annotations

import asyncio

import pytest
from pipecat.frames.frames import (
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)

from claire.config import engine_settings
from claire.runtime.rep_stage import REPEAT_FALLBACK
from claire.script import phrases as P
from claire.tpv.ack import TPVUncertain
from tests.unit.customer_call_harness import READY, CustomerCall, customer_settings, identity

pytestmark = pytest.mark.asyncio

NAME_Q = "Please state your first and last name."
CONTINUE = 214974


async def _to_name(call: CustomerCall) -> None:
    await call.turn("Hi, I'm the customer.", plan=READY)
    assert NAME_Q in await call.turn("yes")


async def _to_address(call: CustomerCall) -> None:
    await _to_name(call)
    assert "full address" in await call.turn("Priya Sharma")


async def _to_email(call: CustomerCall) -> None:
    await _to_address(call)
    assert "telephone" in await call.turn("123 Main Street, Illinois 62701")
    await call.turn("217 555 0123")
    assert "email address" in await call.turn("yes")


async def _speak(call: CustomerCall) -> None:
    mark = len(call.sink.frames)
    await call.worker.queue_frames([ProposedUserStartedSpeakingFrame()])
    await call.wait(
        lambda: any(isinstance(f, UserStartedSpeakingFrame) for f in call.sink.frames[mark:])
    )


async def _finish(call: CustomerCall, text: str, confidence: float | None = None) -> None:
    result = None
    if confidence is not None:
        result = {"words": [{"word": w, "confidence": confidence} for w in text.split()]}
    mark = len(call.sink.frames)
    await call.worker.queue_frames(
        [
            TranscriptionFrame(text=text, user_id="", timestamp="t", finalized=True, result=result),
            ProposedUserStoppedSpeakingFrame(),
        ]
    )
    await call.wait(
        lambda: any(isinstance(f, UserStoppedSpeakingFrame) for f in call.sink.frames[mark:])
    )


# ------------------------------------------------------------ no model for a clear answer


async def test_answers_that_match_the_record_never_run_the_model() -> None:
    async with CustomerCall() as call:
        await call.turn("Hi, I'm the customer.", plan=READY)
        runs = call.llm.runs
        await call.turn("Yes, I do.")
        await call.turn("my name is Priya Sharma")
        said = await call.turn("Illinois")  # one part at a time is an answer too
        assert P.ADDRESS_ASK_MISSING.format(parts="street address and ZIP code") in said
        await call.turn("62701, and the street is one two three Main Street")
        await call.turn("two one seven, triple five, oh one two three")
        await call.turn("yes")
        assert "account number" in await call.turn("priya dot sharma at gmail dot com")
        assert call.llm.runs == runs


@pytest.mark.parametrize("said", ["Sorry, could you repeat that?", "Pardon?", "Can you slow down?"])
async def test_a_repeat_request_says_the_question_again_without_the_model(said: str) -> None:
    async with CustomerCall() as call:
        await _to_name(call)
        runs = call.llm.runs
        assert (await call.turn(said)).endswith(NAME_Q)
        assert call.llm.runs == runs


async def test_a_hold_and_then_the_answer() -> None:
    async with CustomerCall() as call:
        await _to_name(call)
        assert P.TAKE_YOUR_TIME in await call.turn("hold on a second please")
        assert call.flow.state["holding"] is True
        assert "full address" in await call.turn("Priya Sharma")
        assert call.flow.state["holding"] is False


# ------------------------------------------------------------ names


async def test_no_wait_with_a_name_is_an_answer_not_a_hold() -> None:
    async with CustomerCall() as call:
        await _to_name(call)
        await call.turn("Bruce Wayne", plan=identity(name="Bruce Wayne"))
        said = await call.turn("no wait, I meant Priya Sharma", plan=identity(name="Bruce Wayne"))
        assert "full address" in said and P.TAKE_YOUR_TIME not in said


async def test_a_similar_name_is_clarified_by_default() -> None:
    async with CustomerCall() as call:
        await _to_name(call)
        said = await call.turn("Priya Sarma", plan=identity(name="Priya Sharma"))
        # The model "heard" the record's spelling; the words did not.
        assert P.ASK_SPELL.format(part="last name") in said
        assert "full address" in await call.turn("it's Sharma, S H A R M A")


@pytest.mark.parametrize("said", ["I'm not Priya Sharma", "Priya Sharma is my wife"])
async def test_a_model_that_reports_a_denied_name_is_not_believed(said: str) -> None:
    async with CustomerCall() as call:
        await _to_name(call)
        answer = await call.turn(said, plan=identity(name="Priya Sharma"))
        assert "full address" not in answer
        assert [a.question_id for a in call.flow.state["engine"].staged] == [CONTINUE]


# ------------------------------------------------------------ the model is not evidence


async def test_a_state_the_model_worked_out_is_not_an_answer() -> None:
    async with CustomerCall() as call:
        await _to_address(call)
        said = await call.turn(
            "123 Main Street, Springfield, 62701",
            plan=identity(street="123 Main Street", city="Springfield", state="Illinois", zip="1"),
        )
        assert P.ADDRESS_ASK_MISSING.format(parts="state") in said


async def test_the_callers_no_outranks_the_models_yes() -> None:
    async with CustomerCall() as call:
        await _to_name(call)
        engine = call.flow.state["engine"]
        await call.turn("Priya Sharma")
        await call.turn("123 Main Street, Illinois 62701")
        await call.turn("217 555 0123")
        said = await call.turn("I don't think I am", plan=("submit_answer", {"intent": "yes"}))
        assert P.REASK_YES_NO in said
        assert len(engine.staged) == 4


async def test_a_model_without_a_tool_call_does_not_cost_the_answer() -> None:
    """The model fails; the answer is in the words."""
    async with CustomerCall() as call:
        await _to_name(call)
        said = await call.turn("Priya Sarma")  # no plan: the model returns nothing
        assert P.ASK_SPELL.format(part="last name") in said


async def test_a_model_that_never_replies_does_not_leave_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("claire.runtime.turn_guard.LLM_WATCHDOG_S", 0.1)
    async with CustomerCall() as call:
        await _to_name(call)
        call.llm.silent = True
        said = await call.turn("Priya Sarma")
        assert P.ASK_SPELL.format(part="last name") in said


async def test_two_tool_calls_for_one_answer_count_once() -> None:
    async with CustomerCall() as call:
        await _to_name(call)
        await call.turn("Priya Sharma")
        await call.turn("123 Main Street, Illinois 62701")
        await call.turn("217 555 0123")
        from claire.runtime.customer_stage import submit_answer

        before = len(call.flow.state["engine"].staged)
        await call.turn("yes")
        result, _node = await submit_answer({"intent": "yes"}, call.flow)
        assert result == {"status": "ignored"}
        assert len(call.flow.state["engine"].staged) == before + 1


# ------------------------------------------------------------ late and waiting replies


async def test_speech_that_began_before_the_question_does_not_answer_it() -> None:
    """The customer says yes, and is still talking when Claire has moved on. "yes" at the end of
    that sentence is not consent to a question they had not heard."""
    async with CustomerCall() as call:
        await _to_email(call)
        await call.turn("priya dot sharma at gmail dot com")
        await call.turn("56320650 374 5")
        engine = call.flow.state["engine"]
        answered = len(engine.staged)
        await _speak(call)  # starts under the first consent...
        started = engine.turn_key
        from claire.domain.models import Intent, Turn

        engine.handle(Turn(intent=Intent.YES, quote="yes"))  # ...which is accepted meanwhile
        assert engine.turn_key != started
        await _finish(call, "yes")
        await asyncio.sleep(0.2)
        assert len(engine.staged) == answered + 1  # the late yes answered nothing
        await call.turn("yes")
        assert len(engine.staged) == answered + 2


async def _busy(call: CustomerCall) -> tuple[asyncio.Event, asyncio.Task[None]]:
    """A turn is being handled: nothing else may be until `release` is set."""
    from claire.runtime.turn_guard import _start_deferred

    release = asyncio.Event()

    async def work() -> None:
        await release.wait()
        call.flow.state["fast_tasks"].discard(asyncio.current_task())
        await _start_deferred(call.flow)

    task = asyncio.create_task(work())
    call.flow.state.setdefault("fast_tasks", set()).add(task)
    return release, task


async def test_a_waiting_answer_is_used_not_asked_for_again() -> None:
    async with CustomerCall() as call:
        await _to_address(call)
        release, task = await _busy(call)
        await _speak(call)
        await _finish(call, "123 Main Street")
        await _speak(call)
        await _finish(call, "Illinois, 62701")
        await asyncio.sleep(0.1)
        spoken = len(call.sink.spoken)
        release.set()
        await task
        await call.wait(lambda: "telephone" in " ".join(call.sink.spoken[spoken:]))
        assert REPEAT_FALLBACK not in " ".join(call.sink.spoken[spoken:])


async def test_a_waiting_answer_that_needs_the_model_reaches_it_once() -> None:
    async with CustomerCall() as call:
        await _to_name(call)
        release, task = await _busy(call)
        await _speak(call)
        await _finish(call, "Bruce Wayne")
        await asyncio.sleep(0.1)
        runs = call.llm.runs
        call.llm.plans.append(identity(name="Bruce Wayne"))
        spoken = len(call.sink.spoken)
        release.set()
        await task
        await call.wait(lambda: len(call.sink.spoken) > spoken)
        await asyncio.sleep(0.1)
        said = " ".join(call.sink.spoken[spoken:])
        assert P.ASK_SPELL.format(part="full name") in said and REPEAT_FALLBACK not in said
        assert call.llm.runs == runs + 1


async def test_a_waiting_yes_never_answers_the_next_question() -> None:
    from claire.domain.models import Intent, Turn

    async with CustomerCall() as call:
        await call.turn("Hi, I'm the customer.", plan=READY)
        engine = call.flow.state["engine"]
        release, task = await _busy(call)
        await _speak(call)
        await _finish(call, "yes")
        await asyncio.sleep(0.05)
        engine.handle(Turn(intent=Intent.YES, quote="yes"))  # the running turn moved on
        release.set()
        await task
        await asyncio.sleep(0.2)
        assert [a.question_id for a in engine.staged] == [CONTINUE]


async def test_an_answer_in_two_breaths_is_one_answer() -> None:
    """The customer goes on before the model has replied to the first part."""
    from claire.runtime.turns import HeardTurn, prompt_key, turn_book

    async with CustomerCall() as call:
        await _to_email(call)
        key = prompt_key(call.flow)
        turn_book(call.flow).open.append(HeardTurn("priya dot sharma", call.node, key))
        assert "account number" in await call.turn("at gmail dot com")


async def test_a_model_run_cut_off_by_the_caller_is_not_answered_over_them() -> None:
    from claire.runtime.customer_stage import recover_customer_silence

    async with CustomerCall() as call:
        await _to_address(call)
        call.llm.silent = True
        await _speak(call)
        await _finish(call, "it's the house on")
        await _speak(call)  # goes on: the model's empty reply arrives now
        spoken = len(call.sink.spoken)
        await recover_customer_silence(call.flow)
        assert len(call.sink.spoken) == spoken
        await _finish(call, "123 Main Street, Illinois 62701")
        await call.wait(lambda: "telephone" in " ".join(call.sink.spoken[spoken:]))


async def test_a_parser_error_never_swallows_the_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_args: object, **_kwargs: object) -> str:
        raise ValueError("bad words")

    async with CustomerCall() as call:
        await _to_name(call)
        monkeypatch.setattr("claire.runtime.pipeline.turn_kind", broken)
        said = await call.turn("Priya Sharma", plan=identity(name="Priya Sharma"))
        assert "full address" in said  # through the model


# ------------------------------------------------------------ updates


async def test_an_email_update_reads_the_new_value_from_the_callers_words() -> None:
    async with CustomerCall() as call:
        await _to_email(call)
        said = await call.turn(
            "I have a new email, it's priya at yahoo dot com",
            plan=("submit_answer", {"intent": "unclear", "situation": "update_request"}),
        )
        assert said.startswith("Just to confirm")
        assert "permission" in await call.turn("yes")
        said = await call.turn("no problem, go ahead", plan=("submit_answer", {"intent": "yes"}))
        assert call.tpv.of("edit") == [("edit", 2026, "email", "priya@yahoo.com")]
        assert "account number" in said


async def _address_update(call: CustomerCall) -> str:
    await _to_address(call)
    said = await call.turn(
        "I moved. It's 45 Oak Avenue, 62704", plan=identity(street="45 Oak Avenue", zip="62704")
    )
    assert "45 Oak Avenue" in said and "6 2 7 0 4" in said and "Springfield" not in said
    await call.turn("yes")
    return await call.turn("yes please", ready=lambda n: len(call.sink.spoken) > n + 1)


async def test_an_authorised_address_update_sends_only_what_changed() -> None:
    settings = customer_settings(tpv360_editable_identities="email,address")
    async with CustomerCall(settings) as call:
        said = await _address_update(call)
        assert call.tpv.of("edit") == [
            ("edit", 2027, "service_address_1", "45 Oak Avenue"),
            ("edit", 2027, "service_zipcode", "62704"),
        ]
        assert P.UPDATED in said


async def test_the_second_of_two_address_edits_fails() -> None:
    settings = customer_settings(tpv360_editable_identities="email,address")
    async with CustomerCall(settings) as call:
        original = call.tpv.edit_tag

        async def edit_tag(request, **kwargs: object) -> None:
            await original(request, **kwargs)
            if request.meta_key == "service_zipcode":
                raise TPVUncertain("timed out")

        call.tpv.edit_tag = edit_tag  # type: ignore[method-assign]
        said = await _address_update(call)
        await call.wait(lambda: call.ended)
        await asyncio.sleep(0.05)
        said = " ".join(call.sink.spoken)
        assert P.EDIT_FAILED in said and P.UPDATED not in said
        assert len(call.tpv.of("edit")) == 2  # neither is sent again
        assert not call.tpv.of("save") and not call.tpv.of("verify")
        flags = call.calls.state.flags
        assert any(f.startswith("edit_partial:") and f.endswith("1_of_2") for f in flags)


async def test_address_updates_are_off_by_default() -> None:
    async with CustomerCall() as call:
        await _to_address(call)
        said = await call.turn(
            "I moved, please update my address",
            plan=("submit_answer", {"intent": "unclear", "situation": "update_request"}),
        )
        assert P.UPDATE_UNAVAILABLE in said and "full address" in said
        assert not call.tpv.of("edit")


async def test_a_dry_run_writes_nothing() -> None:
    settings = customer_settings(commit_mode="dry_run")
    assert not engine_settings(settings).editable_kinds
    async with CustomerCall(settings) as call:
        await _to_email(call)
        await call.turn("priya dot sharma at gmail dot com")
        await call.turn("56320650 374 5")
        for _ in range(9):
            await call.turn("yes")
        await call.wait(lambda: call.ended)
        await asyncio.sleep(0.05)
        for kind in ("edit", "save", "verify"):
            assert call.tpv.of(kind) == []
        assert call.tpv.of("event") == [("event", "disconnected", None)]


# ------------------------------------------------------------ a second voice


async def _faint_yes(call: CustomerCall) -> str:
    before = len(call.sink.spoken)
    await _speak(call)
    await _finish(call, "yes", confidence=0.3)
    await call.wait(lambda: len(call.sink.spoken) > before)
    await asyncio.sleep(0.05)
    return " ".join(call.sink.spoken[before:])


async def test_with_the_guard_a_faint_yes_is_asked_once_more() -> None:
    settings = customer_settings(background_speech_guard=True)
    async with CustomerCall(settings) as call:
        await call.turn("Hi, I'm the customer.", plan=READY)
        engine = call.flow.state["engine"]
        assert (await _faint_yes(call)).startswith(P.REASK_YES_NO)
        assert engine.staged == []
        assert NAME_Q in await _faint_yes(call)  # once per question, then it counts
        assert "unclear_exhausted" not in " ".join(engine.flags)


async def test_without_the_guard_a_faint_yes_counts() -> None:
    """The default, stated plainly: the audio does not tell Claire who said it."""
    async with CustomerCall() as call:
        await call.turn("Hi, I'm the customer.", plan=READY)
        assert NAME_Q in await _faint_yes(call)


async def test_talk_in_the_room_is_not_an_identity_answer() -> None:
    async with CustomerCall() as call:
        await _to_name(call)
        await call.turn(
            "turn the TV down", plan=("submit_answer", {"intent": "unclear"}), allow_repeat=True
        )
        assert [a.question_id for a in call.flow.state["engine"].staged] == [CONTINUE]
