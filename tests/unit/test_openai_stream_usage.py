"""Streaming reports token usage, which OpenAI sends in a final empty chunk."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from app.core.llm import LLMMessage, OpenAIClient


async def test_stream_records_usage(monkeypatch):
    async def _chunks():
        delta = SimpleNamespace(delta=SimpleNamespace(content="Hi"))
        yield SimpleNamespace(choices=[delta], usage=None, model="gpt-4o")
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12)
        yield SimpleNamespace(choices=[], usage=usage, model="gpt-4o")

    create = AsyncMock(return_value=_chunks())
    openai = MagicMock()
    openai.chat.completions.create = create
    monkeypatch.setattr("app.core.llm.openai_client.AsyncOpenAI", lambda **_: openai)
    client = OpenAIClient()

    tokens = [t async for t in client.stream([LLMMessage(role="user", content="Hello")])]

    assert tokens == ["Hi"]
    assert create.await_args.kwargs["stream_options"] == {"include_usage": True}
    assert client.last_stream.input_tokens == 10
    assert client.last_stream.output_tokens == 2
    assert client.last_stream.total_tokens == 12
