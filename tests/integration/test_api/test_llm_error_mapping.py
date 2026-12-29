"""Real memory routes and service map upstream LLM failures to a safe 503."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from everalgo.llm import LLMOutputError
from httpx import ASGITransport, AsyncClient

from everos.component.llm import LLMCallError
from everos.entrypoints.api.app import create_app
from tests.fakes import make_application, make_memory_service, make_stores


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        pytest.param(
            "/api/v2/memory/add",
            {
                "session_id": "session-1",
                "messages": [
                    {
                        "sender_id": "user-1",
                        "role": "user",
                        "timestamp": 1_700_000_000_000,
                        "content": "hello",
                    }
                ],
            },
            id="add",
        ),
        pytest.param(
            "/api/v2/memory/flush",
            {"session_id": "session-1"},
            id="flush",
        ),
    ],
)
@pytest.mark.parametrize(
    "failure",
    [
        LLMCallError("provider detail: unauthorized", reason="transport"),
        LLMCallError("provider detail: truncated", reason="cut_short"),
        LLMOutputError("provider detail: invalid boundary"),
    ],
)
async def test_memory_route_returns_safe_external_service_error(
    path: str, payload: dict, failure: Exception
) -> None:
    inbox = AsyncMock()
    inbox.count_pending.return_value = 0
    boundary = AsyncMock()
    boundary.detect.side_effect = failure
    memory = make_memory_service(
        stores=make_stores(memorize_inbox=inbox), boundary=boundary
    )
    app = create_app(application=make_application(memory=memory))
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(path, json=payload)

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "EXTERNAL_SERVICE_UNAVAILABLE"
    assert body["error"]["message"] == "Upstream LLM request failed."
    assert "provider detail" not in response.text
