"""Recognise inter-agent dialogue before boundary detection and after each cut.

Only assistant chat lines count. A shared transcript can use one storage id
and a stable speaker name per agent; names are never used as storage keys.
"""

from __future__ import annotations

from collections.abc import Iterable

from everalgo.types import ChatMessage, ConversationItem

from everos.memory.models import CanonicalMessage


def inter_agent_senders(
    items: Iterable[CanonicalMessage | ConversationItem],
) -> list[str]:
    """Return the distinct owners in speaking order, or none without two agents."""
    owners: dict[str, None] = {}
    names: set[str] = set()
    for item in items:
        if isinstance(item, CanonicalMessage):
            if item.tool_calls:
                continue
            text = item.text
        elif isinstance(item, ChatMessage):
            text = item.content
        else:
            continue  # Tool requests and results are not speakers.
        if item.role == "user":
            return []
        if item.role != "assistant" or not item.sender_id.strip() or not text.strip():
            continue
        owners[item.sender_id] = None
        if name := (item.sender_name or "").strip():
            names.add(name)
    return list(owners) if len(owners) >= 2 or len(names) >= 2 else []
