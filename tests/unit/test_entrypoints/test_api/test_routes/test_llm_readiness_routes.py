"""GET /health observes the episode client, not a probe or another model."""

from __future__ import annotations

import httpx
import pytest
from everalgo.llm import LLMMessage, StrictOutputModel

from everos.component.llm import LLMCallError, OpenAIProvider
from everos.config import load_settings
from everos.entrypoints.api.app import create_app
from everos.service import build_application
from tests.fakes import make_providers
from tests.fakes.deps import llm_clients


class _Reply(StrictOutputModel):
    text: str


async def test_readiness_tracks_terminal_provider_outcomes_without_probing() -> None:
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "episode.test" and calls.count("episode.test") <= 2:
            return httpx.Response(503, json={"error": "private provider detail"})
        return httpx.Response(
            200,
            json={
                "id": "ok",
                "model": "test",
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"text":"ok"}'},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:

        def provider(host: str) -> OpenAIProvider:
            return OpenAIProvider(
                model="test",
                api_key="test",
                base_url=f"https://{host}.test/v1",
                max_retries=0,
                http_client=http,
            )

        episode = provider("episode")
        language = provider("language")
        providers = make_providers(llms=llm_clients(episode=episode, language=language))
        async with build_application(load_settings(), providers=providers) as app:
            transport = httpx.ASGITransport(app=create_app(application=app))
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as api:
                result = await api.get("/health")
                assert result.json()["llm_readiness"] == {
                    "healthy": None,
                    "last_success_at": None,
                    "last_failure_at": None,
                    "consecutive_failures": 0,
                    "last_error_type": None,
                }
                assert not calls
                prompt = [LLMMessage(role="user", content="hello")]
                for _ in range(2):
                    with pytest.raises(LLMCallError):
                        await episode.achat(prompt, response_format=_Reply)
                await language.achat(prompt, response_format=_Reply)
                result = await api.get("/health")
                assert result.status_code == 200
                assert result.json()["status"] == "ok"
                failed = result.json()["llm_readiness"]
                assert failed["healthy"] is False
                assert failed["consecutive_failures"] == 2
                assert failed["last_failure_at"] is not None
                assert failed["last_error_type"] == "LLMCallError"
                assert "private provider detail" not in result.text

                await episode.achat(prompt, response_format=_Reply)
                recovered = (await api.get("/health")).json()["llm_readiness"]
                assert recovered["healthy"] is True
                assert recovered["consecutive_failures"] == 0
                assert recovered["last_success_at"] is not None
                assert recovered["last_failure_at"] == failed["last_failure_at"]
                assert recovered["last_error_type"] is None
                assert calls == [
                    "episode.test",
                    "episode.test",
                    "language.test",
                    "episode.test",
                ]
