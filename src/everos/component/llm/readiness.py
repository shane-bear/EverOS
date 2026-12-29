"""Outcomes of completed calls to one LLM provider, never synthetic probes.

Each provider belongs to its application's event loop. An update contains no
await point and records only the final verdict after any internal retries;
request contents and provider exception messages never enter the health DTO.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from everos.core.utils.datetime import get_utc_now


@dataclass(slots=True)
class LLMReadiness:
    """Unknown until the first real call; a success ends the failure streak."""

    healthy: bool | None = None
    last_success_at: datetime | None = None
    last_failure_at: datetime | None = None
    consecutive_failures: int = 0
    last_error_type: str | None = None

    def record_success(self) -> None:
        self.healthy = True
        self.last_success_at = get_utc_now()
        self.consecutive_failures = 0
        self.last_error_type = None

    def record_failure(self, error: Exception) -> None:
        self.healthy = False
        self.last_failure_at = get_utc_now()
        self.consecutive_failures += 1
        self.last_error_type = type(error).__name__
