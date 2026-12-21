"""Turn routing, fast-path tasks, waiting replies and the silence watchdog.

Nothing here runs a TPV call or a node change inside a pipeline frame.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from loguru import logger

from claire.runtime.node_ref import current_node
from claire.runtime.turns import HeardTurn, is_stale, merge, prompt_key, turn_book

SILENCE_WATCHDOG_S = 3.0
# A model run that has produced nothing by now failed: code reads the answer itself.
LLM_WATCHDOG_S = 6.0
SILENCE_LINE = "Sorry, one moment."


def turn_kind(flow: Any, text: str, confidence: float = 0.0) -> str:
    """The code path for these words on the pending prompt; "" leaves them to the model."""
    from claire.runtime.nova_id import KIND_FOR_NODE

    if prompt_key(flow).startswith("customer:"):
        from claire.runtime.customer_stage import customer_fast_kind

        hearing = flow.state.get("id_hearing")
        turn = HeardTurn(text, "", "", confidence, hearing if isinstance(hearing, dict) else None)
        return customer_fast_kind(flow, turn)
    return KIND_FOR_NODE.get(current_node(flow), "")


def route_turn(flow: Any, turn: HeardTurn, kind: str) -> None:
    """Mark how the turn's own LLM run is treated when it reaches the gate: dropped for code,
    dropped for good (an answer to an earlier prompt), or passed on."""
    if is_stale(flow, turn) or _is_echo(flow, turn):
        flow.state.pop("id_hearing", None)
        flow.state.update(suppress_llm=True, fast_claimed=False, llm_skipped=True)
        _info(flow, "late speech for an earlier prompt ignored")
        return
    _hear(flow, turn)
    fast = _is_fast(flow, kind, turn.text)
    flow.state.update(suppress_llm=fast, fast_claimed=fast, llm_skipped=fast)
    if fast:
        flow.state["fast_kind"] = kind


def _hear(flow: Any, turn: HeardTurn) -> None:
    """Make this turn the one the handlers read."""
    flow.state["last_transcript"] = turn.text
    if turn.hearing is not None:
        flow.state["id_hearing"] = turn.hearing
    key = prompt_key(flow)
    if key.startswith("customer:"):
        book = turn_book(flow)
        book.open = [*(t for t in book.open if t.key == key), turn]


def _is_fast(flow: Any, kind: str, text: str) -> bool:
    from claire.runtime.id_fast import should_take_fast_path

    if kind not in ("client", "agent", "lead"):
        return bool(kind)
    if should_take_fast_path(text):
        return True
    if kind == "lead":
        from claire.runtime.rep_stage import lead_turn_is_code

        return lead_turn_is_code(flow, text)
    return False


def _is_echo(flow: Any, turn: HeardTurn) -> bool:
    """The rep says the ID TPV360 has just accepted once more. It is not the next ID."""
    from claire.runtime.ids import normalize_spoken_id

    if turn.key == prompt_key(flow):
        return False
    for nodes, kind, key in (
        (("opening", "client_id"), "client", "client_id"),
        (("agent_id",), "agent", "agent_id"),
        (("lead_reference",), "lead", "lead_reference"),
    ):
        accepted = flow.state.get(key)
        if turn.key in nodes and accepted is not None:
            return normalize_spoken_id(turn.text, kind) == str(accepted)
    return False


def spawn_fast(flow: Any, kind: str) -> asyncio.Task[None]:
    """Keep a reference so the task is not collected, and so a later turn can see it."""
    task = asyncio.create_task(run_fast_turn(flow, kind))
    tasks = flow.state.setdefault("fast_tasks", set())
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return task


def fast_busy(flow: Any) -> bool:
    tasks = flow.state.get("fast_tasks")
    return isinstance(tasks, set) and any(not task.done() for task in tasks)


def arm_silence_watchdog(flow: Any) -> None:
    """One watchdog per handled turn. A newer turn replaces the previous wait."""
    _watch(flow, _silence_watchdog(flow))


def watch_llm(flow: Any) -> None:
    """A customer turn went to the model. If nothing comes back, code answers for it."""
    if prompt_key(flow).startswith("customer:"):
        _watch(flow, _llm_watchdog(flow))


def _watch(flow: Any, waiting: Any) -> None:
    previous = flow.state.get("silence_watchdog")
    if isinstance(previous, asyncio.Task) and not previous.done():
        previous.cancel()
    flow.state["silence_watchdog"] = asyncio.create_task(waiting)


async def cancel_call_tasks(flow: Any, *, keep: asyncio.Task[Any] | None = None) -> None:
    """Call end cancels the fast-path task and the watchdog. A new turn does not.

    The task that is ending the call (`keep`, or the current task) is never cancelled:
    it still has to speak the goodbye and move to the end node.
    """
    flow.state["call_closing"] = True
    spared = {asyncio.current_task(), keep}
    watch = flow.state.get("silence_watchdog")
    if isinstance(watch, asyncio.Task) and not watch.done() and watch not in spared:
        watch.cancel()
    tasks = [task for task in list(flow.state.get("fast_tasks") or []) if task not in spared]
    for task in tasks:
        if not task.done():
            task.cancel()
    for task in tasks:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    if isinstance(watch, asyncio.Task) and watch not in spared:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await watch


async def run_fast_turn(flow: Any, kind: str) -> None:
    arm_silence_watchdog(flow)
    try:
        await _submit_fast(flow, kind)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log(flow, "fast path failed: {}", type(exc).__name__)
    tasks = flow.state.get("fast_tasks")
    current = asyncio.current_task()
    if isinstance(tasks, set) and current is not None:
        tasks.discard(current)
    if flow.state.get("call_closing") or flow.state.get("ended") or flow.state.get("closed"):
        return
    await _start_deferred(flow)


async def _submit_fast(flow: Any, kind: str) -> None:
    from claire.runtime.rep_stage import (
        _handler_failed,
        _surface_node,
        submit_agent_id,
        submit_client_id,
        submit_lead_reference,
    )

    if kind not in ("client", "agent", "lead"):
        from claire.runtime.customer_stage import customer_handler_failed, submit_fast

        try:
            result = await submit_fast(flow, kind)
        except Exception as exc:
            _log(flow, "fast path failed: {}", type(exc).__name__)
            result = await customer_handler_failed(flow, exc)
        from claire.runtime.customer_stage import surface_customer

        await surface_customer(flow, result)
        return
    handler = {
        "client": submit_client_id,
        "agent": submit_agent_id,
        "lead": submit_lead_reference,
    }[kind]
    try:
        result = await handler({}, flow)
    except Exception as exc:
        _log(flow, "fast path failed: {}", type(exc).__name__)
        result = await _handler_failed(flow, exc)
    await _surface_node(flow, result)


async def _start_deferred(flow: Any) -> None:
    """Handle what the caller said while the last turn was being handled, once, in order.

    Customer: words for the prompt still pending are handled as one answer; words for a prompt
    that has moved on are dropped (the next question is already being asked). Rep: the next ID
    may be said early, so an ID-shaped turn is checked against the current field."""
    book = turn_book(flow)
    waiting = book.take_waiting()
    if not waiting:
        return
    if prompt_key(flow).startswith("customer:"):
        from claire.runtime.customer_stage import customer_fast_kind

        live = [turn for turn in waiting if not is_stale(flow, turn)]
        if len(live) < len(waiting):
            _info(flow, "late speech for an earlier prompt ignored")
        turn = merge(live)
        if turn is not None:
            await _replay(flow, turn, customer_fast_kind(flow, turn))
        return
    from claire.runtime.nova_id import KIND_FOR_NODE

    node = current_node(flow)
    kind = KIND_FOR_NODE.get(node, "")
    live = [turn for turn in waiting if not _is_echo(flow, turn)]
    ids = [turn for turn in live if kind and _is_fast(flow, kind, turn.text)]
    others = [turn for turn in live if turn not in ids and turn.node == node]
    if ids:
        book.waiting = others  # after the ID, if the question is still the same
        await _replay(flow, merge(ids) if kind == "lead" else ids[-1], kind)
    elif others:
        await _replay(flow, others[-1], "")


async def _replay(flow: Any, turn: HeardTurn, kind: str) -> None:
    """Run a waiting turn now. Its own LLM run was dropped, so the model is asked again."""
    _hear(flow, turn)
    if kind:
        spawn_fast(flow, kind)
        return
    if flow.state.get("suppress_llm"):  # its own run has not reached the gate yet: let it pass
        flow.state["suppress_llm"] = False
        return
    from pipecat.frames.frames import LLMMessagesAppendFrame

    worker = flow.state.get("worker")
    if worker is None:
        return
    message = {"role": "user", "content": turn.text}
    await worker.queue_frame(LLMMessagesAppendFrame(messages=[message], run_llm=True))


async def _llm_watchdog(flow: Any) -> None:
    try:
        await asyncio.sleep(LLM_WATCHDOG_S)
        if turn_book(flow).started_key is not None:  # speaking again: their next turn decides
            await asyncio.sleep(LLM_WATCHDOG_S)
    except asyncio.CancelledError:
        return
    if flow.state.get("call_closing") or flow.state.get("ended") or flow.state.get("closed"):
        return
    if not turn_book(flow).open or fast_busy(flow):
        return
    _log(flow, "no model reply node={}", current_node(flow) or "unknown")
    from claire.runtime.customer_stage import recover_customer_silence

    # Its own task: the recovery arms the ordinary watchdog, which would cancel this one.
    task = asyncio.create_task(recover_customer_silence(flow))
    tasks = flow.state.setdefault("fast_tasks", set())
    tasks.add(task)
    task.add_done_callback(tasks.discard)


async def _silence_watchdog(flow: Any) -> None:
    speech = flow.state.get("speech")
    arm = getattr(speech, "arm_watch", None)
    if callable(arm):
        arm()
    try:
        await asyncio.sleep(SILENCE_WATCHDOG_S)
    except asyncio.CancelledError:
        return
    if flow.state.get("call_closing") or flow.state.get("ended") or flow.state.get("closed"):
        return
    if flow.state.get("lead_hold_token"):
        return  # the rep is still giving the Lead Reference: silence is right
    started = getattr(speech, "bot_has_started", None)
    if callable(started) and started():
        return
    node = current_node(flow) or "unknown"
    _log(flow, "silence_watchdog node={}", node)
    from claire.runtime.rep_stage import _speak, node_question

    question = node_question(flow)
    text = SILENCE_LINE if not question else f"{SILENCE_LINE} {question}"
    await _speak(flow, text)


def _log(flow: Any, message: str, *args: object) -> None:
    call_sid = flow.state.get("call_sid")
    if not isinstance(call_sid, str):
        call_sid = ""
    logger.bind(call_sid=call_sid).error(message, *args)


def _info(flow: Any, message: str) -> None:
    call_sid = flow.state.get("call_sid")
    logger.bind(call_sid=call_sid if isinstance(call_sid, str) else "").info(message)
