"""A whole call through real Pipecat objects, from the opening line. Only the edges are fake.

Same pipeline as `customer_call_harness.CustomerCall`, but it starts at the Client ID question,
so the rep stage, the handover and the customer stage run on one FlowManager and one CallSid.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from pipecat.flows.manager import FlowManager
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
)

from claire.runtime.pipeline import attach_turn_events
from claire.runtime.rep_stage import opening_node
from tests.unit.customer_call_harness import REAL_LEAD, CustomerCall, CustomerTPV, customer_settings

CLIENT, AGENT, LEAD = 161, "A1309", "1010000000235"


class CallTPVFake(CustomerTPV):
    """TPV360 with one valid client, agent and lead. Every request is in `log`, in order."""

    def __init__(self, lead: str = LEAD) -> None:
        super().__init__()
        self.lead = lead
        self.lead_gate: asyncio.Event | None = None
        self.agent_gate: asyncio.Event | None = None

    async def validate_client(self, client_id: int) -> bool:
        self.log.append(("client", client_id))
        return client_id == CLIENT

    async def validate_agent(self, client_id: int, agent_id: str) -> bool:
        self.log.append(("agent", client_id, agent_id))
        if self.agent_gate is not None:
            await self.agent_gate.wait()
        return agent_id == AGENT

    async def validate_lead(self, client_id: int, agent_id: str, lead: str) -> dict[str, Any]:
        self.log.append(("lead", client_id, agent_id, lead))
        if self.lead_gate is not None:
            await self.lead_gate.wait()
        if lead == self.lead:
            return json.loads(REAL_LEAD.read_text(encoding="utf-8"))
        return {"status": "success", "isValid": False}

    @property
    def leads(self) -> list[str]:
        return [item[3] for item in self.of("lead")]


class RepCall(CustomerCall):
    """Starts at the opening. Short waits, so a test runs in tenths of a second."""

    def __init__(self, lead: str = LEAD, **overrides: Any) -> None:
        values = {
            "lead_ready_seconds": 0.15,
            "lead_short_ready_seconds": 0.6,
            "rep_max_attempts": 3,
            **overrides,
        }
        super().__init__(customer_settings(**values))
        self.tpv = CallTPVFake(lead)

    async def __aenter__(self) -> RepCall:
        self._run = asyncio.create_task(self.runner.run())
        await self.runner.add_workers(self.worker)
        await self.wait(lambda: any(isinstance(f, StartFrame) for f in self.sink.frames))
        self.flow = FlowManager(
            worker=self.worker, llm=self.llm, context_aggregator=self.pair, transport=None
        )
        self.speech.attach(self.worker)
        attach_turn_events(self.pair.user(), self.flow, self.worker, "CA1")
        self.holder["flow"] = self.flow
        self.flow.state.update(
            call_sid="CA1",
            worker=self.worker,
            mute=self.mute,
            speech=self.speech,
            nova=self.nova,
            settings=self.settings,
            tpv=self.tpv,
            calls=self.calls,
            attempts={},
        )
        await self.flow.initialize(opening_node(self.settings))
        await self.worker.queue_frames([BotStartedSpeakingFrame(), BotStoppedSpeakingFrame()])
        await self.wait(
            lambda: any(isinstance(f, BotStoppedSpeakingFrame) for f in self.sink.frames)
        )
        return self

    async def start_speaking(self) -> None:
        mark = len(self.sink.frames)
        await self.worker.queue_frames([ProposedUserStartedSpeakingFrame()])
        await self.wait(
            lambda: any(isinstance(f, UserStartedSpeakingFrame) for f in self.sink.frames[mark:])
        )

    async def finish_speaking(self, text: str, nova: str = "") -> None:
        self.nova.next_text = nova
        await self.worker.queue_frames(
            [
                TranscriptionFrame(text=text, user_id="", timestamp="t", finalized=True),
                ProposedUserStoppedSpeakingFrame(),
            ]
        )

    async def say(self, text: str, nova: str = "", settle: float = 0.05) -> None:
        """Speak without expecting Claire to answer."""
        await self.start_speaking()
        await self.finish_speaking(text, nova)
        await asyncio.sleep(settle)

    async def to_agent(self) -> None:
        await self.say("one six one")
        await self.wait(lambda: self.node == "agent_id")

    async def to_lead(self) -> None:
        await self.to_agent()
        await self.say("A one three zero nine")
        await self.wait(lambda: self.node == "lead_reference")

    async def handed_over(self) -> None:
        await self.wait(lambda: self.node == "handover")
        await asyncio.sleep(0.05)
