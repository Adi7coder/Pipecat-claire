"""The rep stage through the real pipeline: order, the Lead Reference buffer, and its races."""

from __future__ import annotations

import asyncio

import pytest

from claire.runtime.rep_stage import (
    ASK_AGENT,
    ASK_CLIENT,
    ASK_LEAD,
    HANDOVER_LINE,
    LEAD_GROUPS,
    NOT_CAUGHT,
)
from claire.runtime.turn_guard import SILENCE_LINE
from tests.unit.rep_call_harness import LEAD, RepCall

pytestmark = pytest.mark.asyncio


def _spaced(value: str) -> str:
    return " ".join(value)


async def test_client_then_agent_then_lead_then_handover_on_one_call() -> None:
    async with RepCall() as call:
        assert ASK_CLIENT in call.sink.spoken[0]
        await call.to_lead()
        assert not call.tpv.leads
        await call.say(LEAD)
        await call.handed_over()
        assert [item[0] for item in call.tpv.log[:3]] == ["client", "agent", "lead"]
        said = " ".join(call.sink.spoken)
        assert said.index(ASK_AGENT) < said.index(ASK_LEAD) < said.index(HANDOVER_LINE)
        assert call.flow.state["lead_reference"] == LEAD
        assert call.llm.runs == 0


async def test_no_later_id_is_accepted_before_its_turn() -> None:
    async with RepCall() as call:
        await call.say(LEAD)  # a lead reference where the Client ID was asked
        await asyncio.sleep(0.2)
        assert not call.tpv.of("agent") and not call.tpv.of("lead")
        assert call.node in ("opening", "client_id")


@pytest.mark.parametrize(
    "chunks",
    [
        ("101", "0000", "000235"),
        ("1010", "0000", "00", "235"),  # "0000" and "00" are also inside what came before
        ("1 0 1 0", "0 0 0", "0 0 0", "2 3 5"),
        ("one oh one", "seven zeros", "two three five"),
    ],
)
async def test_groups_with_pauses_are_one_reference(chunks: tuple[str, ...]) -> None:
    async with RepCall() as call:
        await call.to_lead()
        for chunk in chunks:
            await call.say(chunk, settle=0.25)  # longer than the short wait's start
            if chunk != chunks[-1]:
                assert not call.tpv.leads
        await call.handed_over()
        assert call.tpv.leads[0] == LEAD
        assert call.flow.state["lead_reference"] == LEAD
        assert SILENCE_LINE not in " ".join(call.sink.spoken)


@pytest.mark.parametrize("length", [8, 10, 12, 13, 15])
async def test_any_length_is_accepted_whole(length: int) -> None:
    value = ("0" + LEAD * 2)[:length]  # a leading zero is part of the number
    async with RepCall(lead=value) as call:
        await call.to_lead()
        for start in range(0, length, 5):
            await call.say(_spaced(value[start : start + 5]))
        await call.handed_over()
        assert call.flow.state["lead_reference"] == value
        assert call.tpv.leads[0] == value and call.tpv.leads.count(value) == 1


async def test_a_short_reference_waits_longer_and_needs_no_cue() -> None:
    async with RepCall(lead="10100002") as call:
        await call.to_lead()
        await call.say("10100002")
        await asyncio.sleep(0.3)
        assert not call.tpv.leads  # past the wait for a whole number, inside the longer one
        await call.handed_over()
        assert call.flow.state["lead_reference"] == "10100002"


@pytest.mark.parametrize("cue", ["That's it.", "Done.", "That's the full number."])
async def test_a_completion_cue_checks_at_once(cue: str) -> None:
    async with RepCall(lead="10100002", lead_short_ready_seconds=20) as call:
        await call.to_lead()
        await call.say("10100002")
        await call.say(cue)
        await call.handed_over()
        assert call.flow.state["lead_reference"] == "10100002"
        assert call.llm.runs == 0


async def test_a_cue_in_the_same_sentence_is_not_part_of_the_number() -> None:
    async with RepCall(lead="10100002", lead_short_ready_seconds=20) as call:
        await call.to_lead()
        await call.say("1010 0002, that's it.")
        await call.handed_over()
        assert call.tpv.leads[0] == "10100002"


async def test_a_cue_without_a_number_checks_nothing_and_is_not_an_attempt() -> None:
    async with RepCall() as call:
        await call.to_lead()
        for _ in range(4):  # more than the format-miss limit
            await call.say("That's it.")
        await asyncio.sleep(0.8)
        assert not call.tpv.leads and not call.ended and call.node == "lead_reference"
        assert NOT_CAUGHT.format(field="Lead Reference") in call.sink.spoken
        await call.say(LEAD)
        await call.handed_over()


async def test_speaking_again_stops_the_timer_however_long_it_takes() -> None:
    """The old timer must not check half a number while the rep is saying the rest."""
    async with RepCall(lead_short_ready_seconds=0.3) as call:
        await call.to_lead()
        await call.say("1010000")
        await call.start_speaking()
        await asyncio.sleep(0.6)
        assert not call.tpv.leads
        await call.finish_speaking("000235")
        await call.handed_over()
        assert call.tpv.leads[0] == LEAD


async def test_a_sound_between_groups_changes_nothing() -> None:
    async with RepCall() as call:
        await call.to_lead()
        await call.say("1010000")
        await call.say("um, okay")
        await call.say("and then 000235")
        await call.handed_over()
        assert call.tpv.leads[0] == LEAD and call.llm.runs == 0


@pytest.mark.parametrize("again", [("let me start again, " + LEAD,), ("Let me start over.", LEAD)])
async def test_starting_again_empties_the_buffer(again: tuple[str, ...]) -> None:
    async with RepCall() as call:
        await call.to_lead()
        await call.say("9 9 9 8")
        for said in again:
            await call.say(said)
        await call.handed_over()
        assert call.tpv.leads[0] == LEAD


async def test_hold_on_keeps_the_digits_already_given() -> None:
    async with RepCall() as call:
        await call.to_lead()
        await call.say("1010000")
        await call.turn("hold on, let me check", plan=("hold_on", {}))
        await asyncio.sleep(0.8)  # past both waits
        assert not call.tpv.leads
        await call.say("000235")
        await call.handed_over()
        assert call.tpv.leads[0] == LEAD


async def test_more_digits_while_the_first_part_is_checked_are_not_lost() -> None:
    """The rep paused too long: the part is checked, and they go on meanwhile."""
    async with RepCall(lead_short_ready_seconds=0.15) as call:
        await call.to_lead()
        call.tpv.lead_gate = asyncio.Event()
        await call.say("1010000")
        await call.wait(lambda: bool(call.tpv.leads))
        await call.say("000235")
        call.tpv.lead_gate.set()
        await call.handed_over()
        assert LEAD_GROUPS not in call.sink.spoken  # no "couldn't find that" over the rep
        assert call.flow.state["lead_reference"] == LEAD
        assert "lead_reference" not in call.flow.state["attempts"]


async def test_a_wrong_reference_then_the_right_one() -> None:
    async with RepCall() as call:
        await call.to_lead()
        await call.say("1010000000999")
        await call.wait(lambda: LEAD_GROUPS in call.sink.spoken)
        await call.say(LEAD)
        await call.handed_over()
        assert call.flow.state["attempts"]["lead_reference"] == 1
        assert len(call.tpv.leads) == len(set(call.tpv.leads))  # nothing sent twice


async def test_late_digits_after_the_lead_was_accepted_change_nothing() -> None:
    from claire.runtime.rep_stage import expire_lead_hold, submit_lead_reference

    async with RepCall() as call:
        await call.to_lead()
        await call.say(LEAD)
        token = call.flow.state["lead_hold_token"]
        await call.handed_over()
        sent = list(call.tpv.leads)
        await expire_lead_hold(call.flow, token)  # a timer from before
        call.flow.state["last_transcript"] = "555"
        result, _node = await submit_lead_reference({}, call.flow)
        await asyncio.sleep(0.3)
        assert result == {"status": "ignored"} and call.tpv.leads == sent
        assert call.node == "handover" and call.flow.state["lead_reference"] == LEAD


async def test_the_recognizers_disagree_and_tpv360_decides() -> None:
    async with RepCall() as call:
        await call.to_lead()
        await call.say("1010000000335", nova=LEAD)
        await call.handed_over()
        assert call.flow.state["lead_reference"] == LEAD
        assert len(call.tpv.leads) <= 3


async def test_the_next_id_said_early_is_used_and_an_echo_is_not() -> None:
    """While the Agent ID is checked the rep repeats it and starts the Lead Reference."""
    async with RepCall() as call:
        await call.to_agent()
        call.tpv.agent_gate = asyncio.Event()
        await call.say("A one three zero nine")
        await call.wait(lambda: bool(call.tpv.of("agent")))
        await call.say("A one three zero nine")
        await call.say("1010000")
        await call.say("000235")
        call.tpv.agent_gate.set()
        await call.handed_over()
        assert call.tpv.leads[0] == LEAD
        assert len(call.tpv.of("agent")) == 1


async def test_ids_never_reach_the_logs(capsys: pytest.CaptureFixture[str]) -> None:
    import logging

    from loguru import logger

    from claire.observability import setup_logging

    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    setup_logging(level="DEBUG", log_format="json", stderr_is_tty=False)
    try:
        async with RepCall() as call:
            await call.to_lead()
            await call.say("1010000")
            await call.say("000235")
            await call.handed_over()
    finally:
        logger.remove()
        root.handlers[:] = handlers
        root.setLevel(level)
    logged = capsys.readouterr().err
    assert LEAD not in logged and "1010000" not in logged and "A1309" not in logged
