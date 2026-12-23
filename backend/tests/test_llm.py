from types import SimpleNamespace

import pytest

from app import llm


@pytest.mark.asyncio
async def test_generate_retries_transient_server_error(monkeypatch):
    calls = 0

    class TemporaryServerError(Exception):
        code = 503

    class Models:
        async def generate_content(self, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise TemporaryServerError("temporary server error")
            return SimpleNamespace(text="Generated answer")

    client = SimpleNamespace(aio=SimpleNamespace(models=Models()))
    monkeypatch.setattr(llm, "get_settings", lambda: SimpleNamespace(
        gemini_api_key="test-key", gemini_model="test-model"))
    monkeypatch.setattr(llm.genai, "Client", lambda **_kwargs: client)

    answer = await llm.generate("test prompt")

    assert answer == "Generated answer"
    assert calls == 2


@pytest.mark.asyncio
async def test_generate_fails_fast_when_api_key_is_missing(monkeypatch):
    def unexpected_client(**_kwargs):
        raise AssertionError("A client must not be created without an API key")

    monkeypatch.setattr(llm, "get_settings", lambda: SimpleNamespace(
        gemini_api_key="", gemini_model="test-model"))
    monkeypatch.setattr(llm.genai, "Client", unexpected_client)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        await llm.generate("test prompt")


@pytest.mark.asyncio
async def test_generate_with_tools_configures_bounded_function_calls(monkeypatch):
    observed = {}

    class Models:
        async def generate_content(self, **kwargs):
            observed.update(kwargs)
            return SimpleNamespace(text="A tool-grounded response")

    client = SimpleNamespace(aio=SimpleNamespace(models=Models()))
    monkeypatch.setattr(llm, "get_settings", lambda: SimpleNamespace(
        gemini_api_key="test-key", gemini_model="test-model"))
    monkeypatch.setattr(llm.genai, "Client", lambda **_kwargs: client)

    async def sample_tool(query: str) -> dict:
        return {"query": query}

    answer = await llm.generate_with_tools("Use the research tools", [sample_tool], 6)

    assert answer == "A tool-grounded response"
    assert observed["config"].tools == [sample_tool]
    assert observed["config"].automatic_function_calling.maximum_remote_calls == 7
