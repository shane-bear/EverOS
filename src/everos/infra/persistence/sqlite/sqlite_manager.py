"""The system database: one engine and session factory per application.

:class:`SqliteDatabase` is built by the application bootstrap and handed to
every repository; nothing in the process reaches for a global engine.
Building it opens nothing and writes nothing -- the engine connects, and the
database directory is created, on first use.
"""

from __future__ import annotations

__all__ = ["SqliteDatabase"]

from uuid import uuid4

from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from everos.config import SqliteSettings
from everos.core.observability.logging import get_logger
from everos.infra.persistence.memory_root import MemoryRoot
from everos.infra.persistence.sqlite._base.engine import create_system_engine
from everos.infra.persistence.sqlite._base.session import create_session_factory
from everos.infra.persistence.sqlite._tables.sender_name import SenderName
from everos.infra.persistence.sqlite.schema import create_schema

logger = get_logger(__name__)


class SqliteDatabase:
    """The ``system.db`` under one memory root.

    Args:
        root: Memory root whose ``system_db`` this is.
        settings: The ``[sqlite]`` tunables.
    """

    def __init__(self, root: MemoryRoot, settings: SqliteSettings) -> None:
        self._root = root
        self._engine = create_system_engine(root.system_db, settings)
        self._session_factory = create_session_factory(self._engine)

    @property
    def engine(self) -> AsyncEngine:
        """The async engine; it connects lazily, on the first statement."""
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        """Opens sessions bound to :attr:`engine`."""
        return self._session_factory

    async def create_schema(self) -> int:
        """Create every registered table and add columns an older file lacks.

        Returns:
            The number of registered tables.
        """
        return await create_schema(self._engine)

    async def probe_write(self) -> None:
        """Exercise the same pooled database and table as /add, never commit.

        A SELECT or a filesystem permission check cannot detect a connection
        that SQLite itself considers read-only. Explicit BEGIN also makes the
        rollback independent of the driver's implicit transaction policy.
        """
        async with self._engine.connect() as conn:
            await conn.exec_driver_sql("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    insert(SenderName).values(
                        app_id="health",
                        project_id="probe",
                        sender_id=uuid4().hex,
                        sender_name="probe",
                    )
                )
            finally:
                await conn.rollback()

    async def dispose(self) -> None:
        """Close every pooled connection. Idempotent; the engine stays usable."""
        await self._engine.dispose()
        logger.info("sqlite_engine_disposed", db_path=str(self._root.system_db))
