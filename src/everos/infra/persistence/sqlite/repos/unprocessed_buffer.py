"""Repository for ``unprocessed_buffer`` — chat message accumulator.

Singleton bound to the process-wide ``sqlite_manager`` session factory.

Pure SQLModel persistence: row ↔ domain conversion lives in
``everos.memory.extract.pipeline`` (the only caller that needs it).

Exposes:

- :meth:`list_for_track` — load all rows of (session_id, track), ordered by ts.
- :meth:`replace` — atomically swap all rows of (session_id, track) for a
  freshly-built list of :class:`UnprocessedBuffer` rows.
"""

from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from everos.core.persistence.sqlite import RepoBase, session_scope

from ..sqlite_manager import get_session_factory
from ..tables import DeferredBatch, Memcell, UnprocessedBuffer


class _UnprocessedBufferRepo(RepoBase[UnprocessedBuffer]):
    model = UnprocessedBuffer

    def _factory_lookup(self) -> async_sessionmaker[AsyncSession]:
        return get_session_factory()

    async def get_batch(
        self, app_id: str, project_id: str, session_id: str, batch_id: str
    ) -> DeferredBatch | None:
        async with session_scope(self._factory) as s:
            return await s.get(
                DeferredBatch, (app_id, project_id, session_id, batch_id)
            )

    async def accept_batch(
        self, batch: DeferredBatch, rows: list[UnprocessedBuffer]
    ) -> None:
        """Insert, never overwrite a different batch with the same key."""
        async with session_scope(self._factory) as s:
            s.add(batch)
            s.add_all(rows)
            await s.commit()

    async def complete_batch(self, batch: DeferredBatch) -> None:
        async with session_scope(self._factory) as s:
            receipt = await s.merge(batch)
            receipt.completed = True
            await s.commit()

    async def list_for_track(
        self,
        session_id: str,
        track: str,
        *,
        app_id: str = "default",
        project_id: str = "default",
    ) -> list[UnprocessedBuffer]:
        """Return all rows of (app, project, session, track), ts asc."""
        async with session_scope(self._factory) as s:
            stmt = (
                select(UnprocessedBuffer)
                .where(
                    UnprocessedBuffer.app_id == app_id,
                    UnprocessedBuffer.project_id == project_id,
                    UnprocessedBuffer.session_id == session_id,
                    UnprocessedBuffer.track == track,
                )
                .order_by(UnprocessedBuffer.timestamp.asc())  # type: ignore[union-attr]
            )
            return list((await s.execute(stmt)).scalars().all())

    async def replace(
        self,
        session_id: str,
        track: str,
        rows: list[UnprocessedBuffer],
        *,
        app_id: str = "default",
        project_id: str = "default",
        staged: tuple[DeferredBatch, list[Memcell]] | None = None,
    ) -> None:
        """Atomically rewrite all rows of (app, project, session, track).

        Delete-then-insert in one transaction. Empty ``rows`` clears the slice.
        The delete is scoped to the same (app, project) as the incoming rows so
        one space's buffer never wipes another's.
        """
        async with session_scope(self._factory) as s:
            await s.execute(
                delete(UnprocessedBuffer).where(
                    UnprocessedBuffer.app_id == app_id,
                    UnprocessedBuffer.project_id == project_id,
                    UnprocessedBuffer.session_id == session_id,
                    UnprocessedBuffer.track == track,
                )
            )
            if rows:
                s.add_all(rows)
            if staged:
                # The session lock serializes callers. A crash must leave
                # either the buffer or a complete replay plan, never neither.
                batch, cells = staged
                s.add_all(cells)
                await s.merge(batch)
            await s.commit()


unprocessed_buffer_repo = _UnprocessedBufferRepo()
