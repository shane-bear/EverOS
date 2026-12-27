"""Receipts for opt-in, single-owner deferred Episode batches.

An empty cell list means the messages are still buffered. Cell ids are
committed with the buffer drain, before any extraction. Keep the assigned
Markdown date stable across retries, including retries after midnight.
A completed receipt survives delivery failure; it contains no message text.
"""

from __future__ import annotations

import datetime as dt

from everos.core.persistence.sqlite import BaseTable, Field


class DeferredBatch(BaseTable, table=True):
    __tablename__ = "deferred_batch"

    app_id: str = Field(primary_key=True)
    project_id: str = Field(primary_key=True)
    session_id: str = Field(primary_key=True)
    batch_id: str = Field(primary_key=True)
    owner_id: str
    payload_digest: str
    message_count: int
    cell_ids_json: str = "[]"
    episode_date: dt.date | None = None
    completed: bool = False

    @property
    def track(self) -> str:
        return f"batch:{self.batch_id}"
