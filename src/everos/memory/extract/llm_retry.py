"""Host-side retry of an everalgo operator whose reply was unusable.

everalgo operators make one model call and raise ``LLMOutputError`` when the
reply fails its schema or business checks; whether to call again is the
host's decision (everalgo ``docs/concepts/llm-contract.md`` section 5). This
is the one place EverOS makes it. An operator may supply a corrected request
for retries. Transport retries belong to the SDK; never restart its budget
after it gives up (its errors also include rejected credentials).
"""

from __future__ import annotations

__all__ = ["OUTPUT_ATTEMPTS", "retry_llm_output"]

from collections.abc import Awaitable, Callable

from everalgo.llm import LLMOutputError

from everos.component.llm import LLMCallError
from everos.core.observability.logging import get_logger

logger = get_logger(__name__)

OUTPUT_ATTEMPTS = 3
"""Attempts per operator call, the first included."""


async def retry_llm_output[T](
    call: Callable[[], Awaitable[T]],
    *,
    operator: str,
    attempts: int = OUTPUT_ATTEMPTS,
    repair: Callable[[], Awaitable[T]] | None = None,
    **context: object,
) -> T:
    """Retry rejected output, never a failed transport or a truncated reply.

    Args:
        call: Makes one operator call; invoked once per attempt.
        operator: Names the operator in the retry log line.
        attempts: Attempts in all, at least one.
        repair: Switch to this request after rejected output. If the provider
            itself already exhausted validation retries, only a change of
            request justifies another call, and only once.
        **context: Extra fields for the retry log line (ids, mode).

    Returns:
        The first successful result.

    Raises:
        LLMOutputError: The last attempt's, when every attempt failed.
        LLMCallError: The provider failed and no repair applies.
    """
    for attempt in range(1, attempts):
        try:
            return await call()
        except (LLMOutputError, LLMCallError) as err:
            if isinstance(err, LLMCallError) and (
                err.reason != "invalid_reply" or repair is None
            ):
                raise
            if repair is not None:
                call, repair = repair, None
            logger.warning(
                "llm_output_retry",
                operator=operator,
                attempt=attempt,
                max_attempts=attempts,
                error_type=type(err).__name__,
                **context,
            )
    return await call()
