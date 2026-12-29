"""Recognise inter-agent dialogue before boundary detection and after each cut.

Only assistant chat lines count. A shared transcript can use one storage id
and a stable speaker name per agent; names are never used as storage keys.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from everalgo.types import ChatMessage, ConversationItem, MemCell

from everos.memory.models import CanonicalMessage


def inter_agent_senders(
    items: Iterable[CanonicalMessage | ConversationItem],
    inferred_name_ids: frozenset[str] = frozenset(),
) -> dict[str, set[str]]:
    """Speaking IDs in order and their explicit names, or empty without two agents."""
    speakers: dict[str, set[str]] = {}
    for item in items:
        if isinstance(item, CanonicalMessage):
            if item.tool_calls:
                continue
            text = item.text
            label = item.sender_name if item.sender_name_explicit else None
        elif isinstance(item, ChatMessage):
            text = item.content
            label = None if item.id in inferred_name_ids else item.sender_name
        else:
            continue  # Tool requests and results are not speakers.
        if item.role == "user":
            return {}
        if item.role != "assistant" or not item.sender_id.strip() or not text.strip():
            continue
        names = speakers.setdefault(item.sender_id, set())
        if name := (label or "").strip():
            names.add(name)
    if len(speakers) >= 2 or any(len(names) >= 2 for names in speakers.values()):
        return speakers
    return {}


def agent_view(
    cell: MemCell,
    speakers: Mapping[str, set[str]],
    inferred_name_ids: frozenset[str],
) -> MemCell:
    """Label an already eligible cell for the model, without editing the source.

    An ID with one explicit name in this cell keeps it on unnamed turns.
    With several, a cached name cannot tell us which agent spoke.
    """
    items: list[ConversationItem] = []
    owners: dict[str, str] = {}
    ambiguous = False
    for item in cell.items:
        if isinstance(item, ChatMessage):
            if not item.content.strip() or item.sender_id not in speakers:
                continue
            names = speakers[item.sender_id]
            name = None if item.id in inferred_name_ids else item.sender_name
            if len(names) == 1:
                name = next(iter(names))
            label = name or item.sender_id
            if owners.setdefault(label, item.sender_id) != item.sender_id:
                ambiguous = True
            item = item.model_copy(update={"sender_name": name})
        items.append(item)

    # EverAlgo renders name OR ID. If labels collide, qualify every name:
    # decorating just the duplicate can collide with another original name.
    if ambiguous:
        for i, item in enumerate(items):
            if isinstance(item, ChatMessage) and item.sender_name:
                items[i] = item.model_copy(
                    update={"sender_name": f"{item.sender_name} [{item.sender_id}]"}
                )
    return cell.model_copy(update={"items": items})
