"""The prompt reports exactly which search results it contains."""

from app.core.llm import prompt_builder
from app.core.llm.base import LLMMessage
from app.core.llm.prompt_builder import PromptBuilder
from app.core.vector_store import SearchResult


def _result(content):
    return SearchResult("chunk", "document", "tenant", content, 0.5)


def _builder(monkeypatch, max_context_tokens):
    """A builder where every context entry costs 10 tokens."""
    monkeypatch.setattr(prompt_builder.settings, "max_context_tokens", max_context_tokens)
    builder = PromptBuilder()
    monkeypatch.setattr(builder, "count_tokens", lambda _text: 10)
    return builder


def test_results_cut_for_length_are_not_reported(monkeypatch):
    results = [_result("first"), _result("second"), _result("third")]

    prompt = _builder(monkeypatch, 25).build("Question?", results)

    assert prompt.results == results[:2]
    question = prompt.messages[-1].content
    assert "[2] Source 2\nsecond" in question
    assert "third" not in question


def test_all_results_are_reported_when_they_fit(monkeypatch):
    results = [_result("first"), _result("second")]

    prompt = _builder(monkeypatch, 100).build("Question?", results)

    assert prompt.results == results


def test_no_results_fit(monkeypatch):
    prompt = _builder(monkeypatch, 5).build("Question?", [_result("first")])

    assert prompt.results == []
    assert "No relevant documents were found." in prompt.messages[-1].content


def test_chat_history_is_included(monkeypatch):
    history = [
        LLMMessage(role="user", content="Earlier question"),
        LLMMessage(role="assistant", content="Earlier answer"),
    ]

    prompt = _builder(monkeypatch, 100).build("Question?", [_result("first")], chat_history=history)

    assert prompt.messages[1:3] == history
    assert prompt.messages[-1].role == "user"
