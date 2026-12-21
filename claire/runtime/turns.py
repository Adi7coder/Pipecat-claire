"""What the caller said, tied to the prompt they were answering.

Every final transcript becomes a `HeardTurn` with the prompt key that was pending when the
caller STARTED to speak. Three rules follow, and nothing else in the runtime decides them:

- Speech that began before the current customer question was asked never answers it (`is_stale`).
- A reply that arrives while another turn is being handled waits, in order, and is then handled
  against the prompt it belongs to. It is never replaced by a repeated question.
- Turns the model has not acted on yet (the caller went on speaking and cut it off) are read
  together, so an answer given in two breaths is one answer.

Transcripts stay in memory for the call and are never logged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from claire.runtime.node_ref import current_node

MAX_WAITING = 6


@dataclass
class HeardTurn:
    text: str
    node: str
    key: str
    confidence: float = 0.0
    hearing: dict[str, Any] | None = None  # the side recognizer's evidence for this turn

    @property
    def nova_text(self) -> str:
        hearing = self.hearing or {}
        text = hearing.get("nova_text")
        return text if isinstance(text, str) else ""


@dataclass
class TurnBook:
    open: list[HeardTurn] = field(default_factory=list)  # heard, no handler has used them yet
    waiting: list[HeardTurn] = field(default_factory=list)  # arrived while busy
    started_key: str | None = None
    started_at: float | None = None
    muted: bool = False
    seen: int = 0
    dropped: int = 0

    def started(self, key: str, at: float) -> None:
        self.started_key, self.started_at = key, at

    def finish(
        self,
        text: str,
        *,
        node: str,
        key: str,
        confidence: float = 0.0,
        hearing: dict[str, Any] | None = None,
    ) -> HeardTurn:
        """The final transcript of the turn that `started` announced."""
        turn = HeardTurn(text, node, self.started_key or key, confidence, hearing)
        self.started_key = None
        self.seen += 1
        return turn

    def wait(self, turn: HeardTurn) -> None:
        self.waiting.append(turn)
        if len(self.waiting) > MAX_WAITING:
            del self.waiting[0]
            self.dropped += 1

    def take_waiting(self) -> list[HeardTurn]:
        turns, self.waiting = self.waiting, []
        return turns

    def take_open(self) -> HeardTurn | None:
        turns, self.open = self.open, []
        return merge(turns)


def turn_book(flow: Any) -> TurnBook:
    book = flow.state.get("turns")
    if not isinstance(book, TurnBook):
        book = TurnBook()
        flow.state["turns"] = book
    return book


def merge(turns: list[HeardTurn]) -> HeardTurn | None:
    """Turns answering the same prompt, in the order said, as one."""
    if not turns:
        return None
    if len(turns) == 1:
        return turns[0]
    last = turns[-1]
    nova = " ".join(t.nova_text or t.text for t in turns)
    return HeardTurn(
        text=" ".join(t.text.strip() for t in turns if t.text.strip()),
        node=last.node,
        key=last.key,
        confidence=min(t.confidence for t in turns),
        hearing={**(last.hearing or {}), "nova_text": nova},
    )


def prompt_key(flow: Any) -> str:
    """The prompt pending right now. In the customer stage it is the engine's, which moves on
    the moment an answer is accepted, before the next node is set up."""
    engine = flow.state.get("engine")
    if engine is not None and not getattr(engine, "finished", True):
        return f"customer:{engine.turn_key}"
    return current_node(flow)


def is_stale(flow: Any, turn: HeardTurn) -> bool:
    """Customer speech that began under an earlier prompt. Rep IDs are not judged here:
    TPV360 decides each value, whenever it was said."""
    key = prompt_key(flow)
    return key.startswith("customer:") and bool(turn.key) and turn.key != key
