"""Low-confidence rule-based results are reclassified by the LLM; failures keep the rules."""

from types import SimpleNamespace

import pytest

from app.core.query_intelligence import router as router_module
from app.core.query_intelligence.classifier import QueryType, parse_llm_classification
from app.core.query_intelligence.router import QueryRouter


class StubLLM:
    def __init__(self, content="", error=None):
        self.content = content
        self.error = error
        self.prompts = []

    async def generate(self, messages, temperature, max_tokens):
        self.prompts.append(messages[0].content)
        if self.error:
            raise self.error
        return SimpleNamespace(content=self.content)


class StubRewriter:
    def needs_rewrite(self, query, chat_history=None):
        return False

    async def rewrite(self, query, chat_history=None):
        return query


def _router(llm, monkeypatch, enabled=True, threshold=0.75):
    settings = SimpleNamespace(
        classifier_llm_fallback=enabled,
        classifier_llm_threshold=threshold,
        rerank_enabled=False,
    )
    monkeypatch.setattr(router_module, "get_settings", lambda: settings)
    router = QueryRouter.__new__(QueryRouter)  # Skips the real OpenAI clients
    router.classifier_llm = llm
    router.rewriter = StubRewriter()
    return router


def _llm_step(plan):
    return next((s for s in plan.trace.steps if s.method == "llm_classifier"), None)


# ─── Parsing ───────────────────────────────────────────────────


def test_parses_a_reply_with_type_defaults():
    result = parse_llm_classification('{"type": "meta", "confidence": 0.9}')

    assert result.query_type == QueryType.META
    assert result.confidence == 0.9
    assert result.suggested_chunks == 0


def test_parses_a_fenced_reply_and_clamps_confidence():
    result = parse_llm_classification('```json\n{"type": "Analytical", "confidence": 7}\n```')

    assert result.query_type == QueryType.ANALYTICAL
    assert result.confidence == 1.0
    assert result.suggested_chunks == 8


@pytest.mark.parametrize("reply", ["not json", '{"type": "weather"}', '{"confidence": 1}', "[]"])
def test_unusable_replies_raise(reply):
    with pytest.raises(ValueError):
        parse_llm_classification(reply)


# ─── Routing ───────────────────────────────────────────────────


async def test_low_confidence_uses_the_llm_result(monkeypatch):
    llm = StubLLM('{"type": "meta", "confidence": 0.9}')
    router = _router(llm, monkeypatch)

    plan = await router.plan("How many documents do I have and how are you?")

    assert plan.classification.query_type == QueryType.META
    assert plan.skip_retrieval
    assert '"How many documents do I have and how are you?"' in llm.prompts[0]
    assert '"reasoning"' not in llm.prompts[0]  # Not asked for; see _LLM_PROMPT
    step = _llm_step(plan)
    assert step.status == "completed"
    assert step.details["rule_based_type"] == "factual"


async def test_llm_result_sets_chunks_for_retrieval(monkeypatch):
    router = _router(StubLLM('{"type": "summarization", "confidence": 0.8}'), monkeypatch)

    plan = await router.plan("Leave policy in a nutshell")

    assert plan.classification.query_type == QueryType.SUMMARIZATION
    assert plan.num_chunks == 10


async def test_confident_rules_skip_the_llm(monkeypatch):
    llm = StubLLM('{"type": "meta"}')
    router = _router(llm, monkeypatch)

    plan = await router.plan("Summarize the leave policy")

    assert plan.classification.query_type == QueryType.SUMMARIZATION
    assert llm.prompts == []
    assert _llm_step(plan) is None


async def test_disabled_fallback_skips_the_llm(monkeypatch):
    llm = StubLLM('{"type": "meta"}')
    router = _router(llm, monkeypatch, enabled=False)

    plan = await router.plan("What is the meal limit?")

    assert plan.classification.query_type == QueryType.FACTUAL
    assert llm.prompts == []


@pytest.mark.parametrize(
    "llm",
    [StubLLM(error=RuntimeError("timeout")), StubLLM("not json")],
    ids=["call-fails", "bad-reply"],
)
async def test_llm_failure_keeps_the_rule_based_result(llm, monkeypatch):
    router = _router(llm, monkeypatch)

    plan = await router.plan("What is the meal limit?")

    assert plan.classification.query_type == QueryType.FACTUAL
    assert plan.num_chunks == 3
    step = _llm_step(plan)
    assert step.status == "fallback"
    assert "error" in step.details
