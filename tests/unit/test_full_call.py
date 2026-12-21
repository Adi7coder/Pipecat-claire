"""One call from the opening line to the disconnected event, through the real pipeline.

Synthetic people and IDs, TPV360 faked at its client. The Twilio webhook and media handshake in
front of this are covered by `test_server.py` and `test_smoke_call.py`.
"""

from __future__ import annotations

import asyncio

import pytest

from claire.script import phrases as P
from tests.unit.customer_call_harness import READY, identity
from tests.unit.rep_call_harness import AGENT, CLIENT, LEAD, RepCall
from tests.unit.test_customer_call import CONSENTS, QUESTION_ORDER

pytestmark = pytest.mark.asyncio


async def _handover(call: RepCall) -> None:
    await call.to_lead()
    for chunk in ("101", "0000", "000235"):
        await call.say(chunk)
    await call.handed_over()
    await call.turn("Hello, this is Priya.", plan=READY)


async def test_a_whole_call_with_corrections_ends_verified_once() -> None:
    async with RepCall() as call:
        await _handover(call)
        await call.turn("yes")
        await call.turn("Bruce Wayne", plan=identity(name="Bruce Wayne"))
        await call.turn("Sorry, I meant Priya Sharma.")
        await call.turn("The ZIP is 62701 and the state is Illinois.")
        await call.turn("123 Main Street")
        await call.turn("217 555 0124", plan=identity(phone="2175550123"))  # one digit off
        await call.turn("sorry, the last four are 0123")
        await call.turn("yes")
        await call.turn("priya at yahoo dot com", plan=identity(email="priya@yahoo.com"))
        await call.turn("p r i y a at y a h o o dot com", plan=identity(spelled="priya@yahoo.com"))
        await call.turn("yes")
        await call.turn("yes")
        await call.turn("5632 0650 374 5")
        for _ in range(CONSENTS):
            await call.turn("yes")
        await call.wait(lambda: call.ended)
        await asyncio.sleep(0.05)
        tpv = call.tpv
        kinds = [item[0] for item in tpv.log]
        assert tpv.log[:3] == [
            ("client", CLIENT),
            ("agent", CLIENT, AGENT),
            ("lead", CLIENT, AGENT, LEAD),
        ]
        assert tpv.of("edit") == [("edit", 2026, "email", "priya@yahoo.com")]
        assert [item[1] for item in tpv.of("save")] == QUESTION_ORDER
        assert {item[2] for item in tpv.of("save")} == {"Yes"}
        assert tpv.of("verify") == [("verify", 279, "no")]
        assert tpv.of("event") == [("event", "disconnected", 279)]
        # Validations, then the edit, then every save, then one verification, then the end.
        order = ["edit", "save", "verify", "event"]
        assert [k for i, k in enumerate(kinds) if k in order and kinds[i - 1] != k] == order
        assert call.calls.state.call_sid == "CA1" and call.calls.finalize_claims == 1


async def test_the_customer_hears_no_question_before_all_three_rep_checks() -> None:
    async with RepCall() as call:
        await call.to_lead()
        await call.turn("Hi, I'm the customer", plan=("clarify", {}), allow_repeat=True)
        assert call.node == "lead_reference" and "engine" not in call.flow.state
        assert "Do you wish to continue" not in " ".join(call.sink.spoken)


async def test_a_wrong_customer_is_declined_and_the_call_closes_once() -> None:
    from claire.runtime.call import media_closed

    async with RepCall() as call:
        await _handover(call)
        await call.turn("yes")
        await call.turn("Bruce Wayne", plan=identity(name="Bruce Wayne"))
        await call.turn("Bruce Wayne", plan=identity(name="Bruce Wayne"))
        await call.turn(
            "Peter Parker", plan=identity(name="Peter Parker"), ready=lambda _n: call.ended
        )
        await media_closed(call.flow)
        assert call.tpv.of("save") == [("save", 214974, "Yes"), ("save", 214975, "No")]
        assert call.tpv.of("verify") == [("verify", 281, "no")]
        assert call.tpv.of("event") == [("event", "disconnected", 281)]
        assert P.HOLD_DECLINE in call.sink.spoken


async def test_a_hang_up_during_the_lead_check_ends_the_call_once() -> None:
    from claire.runtime.call import media_closed

    async with RepCall() as call:
        await call.to_lead()
        await call.say("1010000")
        await media_closed(call.flow)
        await asyncio.sleep(0.8)
        assert not call.tpv.leads  # the timer died with the call
        assert call.tpv.of("event") == [("event", "disconnected", None)]


async def test_two_calls_share_nothing() -> None:
    async with RepCall() as first, RepCall(lead="20200009") as second:
        await asyncio.gather(first.to_lead(), second.to_lead())
        await asyncio.gather(first.say("1010000"), second.say("2020"))
        await asyncio.gather(first.say("000235"), second.say("0009"))
        await asyncio.gather(first.handed_over(), second.handed_over())
        assert first.flow.state["lead_reference"] == LEAD
        assert second.flow.state["lead_reference"] == "20200009"
        assert first.tpv.leads[0] == LEAD and second.tpv.leads[0] == "20200009"
