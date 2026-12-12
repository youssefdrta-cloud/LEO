"""Conversation orchestration: one turn, from message to streamed reply."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from core import brain, memory, persona

Event = dict[str, Any]


def store_facts(user_text: str, conversation_id: int) -> list[str]:
    stored: list[str] = []
    for fact in memory.extract_candidate_facts(user_text):
        created = memory.add_memory(
            fact, kind="semantic", conversation_id=conversation_id, importance=0.8
        )
        if created is not None:
            stored.append(fact)
    return stored


def stream_reply(
    user_text: str,
    conversation_id: int,
    history: list[dict[str, str]],
    model: str,
    temperature: float = 0.7,
    num_ctx: int = 2048,
    num_thread: int = 0,
    memories_limit: int = 8,
) -> Iterator[Event]:
    """Yield streaming events for one conversational turn.

    Events: {"type": "token", "content"} while generating, then
    {"type": "done", "reply"} or {"type": "error", "message"}.
    """
    facts = store_facts(user_text, conversation_id)
    memories = memory.search_memories(user_text, limit=memories_limit)
    system = persona.build_system_prompt(
        memories=memories,
        facts=[fact for fact in facts if fact not in {m["content"] for m in memories}],
    )
    messages = [
        {"role": "system", "content": system},
        *brain.trim_history(history),
        {"role": "user", "content": user_text},
    ]
    parts: list[str] = []
    try:
        for chunk in brain.chat_stream(
            messages,
            model=model,
            temperature=temperature,
            num_ctx=num_ctx,
            num_thread=num_thread,
        ):
            parts.append(chunk)
            yield {"type": "token", "content": chunk}
    except brain.BrainError as error:
        yield {"type": "error", "message": str(error)}
        return
    reply = "".join(parts).strip()
    if reply:
        memory.add_message(conversation_id, "max", reply)
    yield {"type": "done", "reply": reply}
