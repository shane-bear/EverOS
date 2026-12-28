"""Keep the logical conversation separate from individual HTTP request IDs.

Background workers rebind from the persisted event because the originating
request context does not survive scheduling and process restarts.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .request import resolve_request_id

_scope: ContextVar[tuple[str, ...] | None] = ContextVar("conversation", default=None)


@contextmanager
def conversation_scope(
    session_id: str | None,
    app_id: str | None,
    project_id: str | None,
    *,
    event_id: str | None = None,
) -> Iterator[None]:
    if session_id:
        scope = ("memory", app_id or "default", project_id or "default", session_id)
    elif event_id:
        scope = ("event", event_id)
    else:
        raise ValueError("A conversation needs a session or event ID")
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)


def conversation_identity() -> tuple[str, ...]:
    """Standalone operations such as a single search belong to their request."""
    return _scope.get() or ("request", resolve_request_id())
