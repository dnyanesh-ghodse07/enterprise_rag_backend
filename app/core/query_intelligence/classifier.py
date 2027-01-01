"""
Query classifier — determines the type of user question.

THE CLASSIFIER DECIDES HOW THE RAG CHAIN BEHAVES:
- Factual → minimal retrieval, extraction-focused
- Analytical → broad retrieval, reasoning-focused
- Comparison → multi-document retrieval
- Summary → comprehensive retrieval
- Conversational → skip retrieval entirely
- Meta → database query instead of document search

TWO APPROACHES:
1. Rule-based (keywords + patterns): Fast, no API cost, ~80% accuracy
2. LLM-based: Slower, costs ~$0.001 per query, ~95% accuracy

WE USE: Rule-based FIRST, LLM as fallback for ambiguous cases.
This saves API costs for obvious cases (greetings, simple facts)
while using the LLM for nuanced classification.
"""

import json
import logging
import re
from dataclasses import dataclass
from enum import Enum

from app.core.llm import LLMMessage, OpenAIClient

logger = logging.getLogger(__name__)


class QueryType(str, Enum):
    """Classification of user queries."""

    FACTUAL = "factual"  # "What was X?" "How much?"
    ANALYTICAL = "analytical"  # "Why?" "How does X work?"
    COMPARISON = "comparison"  # "Compare X and Y"
    SUMMARIZATION = "summarization"  # "Summarize" "Overview"
    CONVERSATIONAL = "conversational"  # "Hello" "Thanks"
    META = "meta"  # "What documents?" "How many files?"


@dataclass
class QueryClassification:
    """Result of query classification."""

    query_type: QueryType
    confidence: float  # 0.0 - 1.0
    reasoning: str  # Why this classification
    suggested_chunks: int  # Recommended number of chunks
    suggested_temperature: float  # Recommended LLM temperature


# ─── Rule-Based Classification ──────────────────────────────

# Patterns for each query type (checked in order)
# Conversational messages skip retrieval, so the whole message must be small talk.
# "hi" matches; "Hiring policy" and "Hi, what is the travel limit?" do not.
_SMALL_TALK = (
    r"(?:hi+|hello|hey+|good ?(?:morning|afternoon|evening)"
    r"|thanks|thank you|thx|ty"
    r"|bye|goodbye|see you"
    r"|how are you|whats up"
    r"|ok|okay|sure|great|nice|cool|got it)"
)
_SMALL_TALK_ENDING = r"(?:there|rio|ai|so much|very much|a lot|again|later|soon|today)"
CONVERSATIONAL_MESSAGE = re.compile(rf"{_SMALL_TALK}(?: (?:{_SMALL_TALK}|{_SMALL_TALK_ENDING}))*")


# Meta messages are answered with the document list instead of a search, so the
# whole message must ask for that list. "What documents do I have?" matches;
# "What documents do I need for a visa?" does not.
_DOCUMENTS = r"(?:documents?|docs?|files?)"
_STORED = r"(?:uploaded|stored|available)"
_LIBRARY = r"(?:in|on) (?:here|(?:my|our|the) (?:account|library|system|knowledge base))"
_OWNED = rf"(?:all )?(?:of )?(?:(?:my|our|the) )?(?:{_STORED} )?{_DOCUMENTS}"
_I_HAVE = r"(?:i|we) (?:have(?: (?:uploaded|stored|added))?|uploaded|stored|added)"
META_MESSAGE = re.compile(
    r"(?:(?:hi|hello|hey)(?: there| rio(?: ai)?)? )?"
    r"(?:(?:can|could) you )?(?:please )?(?:"
    # "What documents do I have?", "How many files are there?"
    rf"(?:what|which|how many) {_DOCUMENTS}"
    rf"(?: (?:do (?:i|we|you) have|have (?:i|we) (?:uploaded|stored|added)"
    rf"|did (?:i|we) (?:upload|store|add)|are there|are))?"
    # "Do I have any documents?"
    rf"|do (?:i|we) have (?:any )?{_DOCUMENTS}"
    # "What are my documents?"
    rf"|what are {_OWNED}"
    # "Tell me what documents I have"
    rf"|tell me (?:what|which|how many) {_DOCUMENTS} {_I_HAVE}"
    # "List all my documents", "Give me a list of the files I uploaded"
    rf"|(?:(?:list|show)(?: me)?|(?:give|show) me (?:a|the) list of) {_OWNED}"
    rf"(?: {_I_HAVE})?"
    # "My documents", "available files"
    rf"|(?:my|our|all) {_DOCUMENTS}|{_STORED} {_DOCUMENTS}"
    rf")(?: {_STORED})?(?: {_LIBRARY})?(?: please)?"
)


def _normalize(query_lower: str) -> str:
    """Reduce a message to words separated by single spaces."""
    without_apostrophes = re.sub(r"['’]", "", query_lower)
    return re.sub(r"\W+", " ", without_apostrophes).strip()


COMPARISON_PATTERNS = [
    r"(compare|contrast|versus|vs\.?|difference|differ)",
    r"(better|worse|higher|lower)\s*(than|compared)",
    r"(pros?\s*and\s*cons?|advantages?\s*and\s*disadvantages?)",
]

SUMMARIZATION_PATTERNS = [
    r"(summarize|summarise|summary|overview|key\s*points?|main\s*(points?|ideas?|findings?))",
    r"(brief|short|quick)\s*(summary|overview|recap)",
    r"(what\s*are\s*the\s*(main|key|important))",
    r"(give\s*me\s*(a|an)?\s*(overview|summary|recap))",
    r"(tl;?dr|tldr)",
]

ANALYTICAL_PATTERNS = [
    r"^why\s",
    r"^how\s+(does|do|did|can|could|would|should|is|are)",
    r"(explain|describe|elaborate|analyze|discuss)",
    r"(cause[sd]?|reason|because|factor|impact|effect|result|consequence)",
    r"(what\s*(led|caused|resulted|contributed))",
    r"(implications?|significance|importance)",
]


def classify_query(query: str) -> QueryClassification:
    """
    Classify a query using rule-based pattern matching.

    Checks patterns in priority order:
    1. Conversational (skip search entirely)
    2. Meta (database query)
    3. Comparison (multi-document)
    4. Summarization (broad retrieval)
    5. Analytical (reasoning)
    6. Factual (default — simple extraction)

    Returns classification with confidence and recommendations.
    """
    query_lower = query.lower().strip()
    words = _normalize(query_lower)

    # Check each type in priority order
    if CONVERSATIONAL_MESSAGE.fullmatch(words):
        return QueryClassification(
            query_type=QueryType.CONVERSATIONAL,
            confidence=0.95,
            reasoning="Whole message is conversational",
            suggested_chunks=0,
            suggested_temperature=0.7,
        )

    if META_MESSAGE.fullmatch(words):
        return QueryClassification(
            query_type=QueryType.META,
            confidence=0.90,
            reasoning="Question about documents/system, not content",
            suggested_chunks=0,
            suggested_temperature=0.3,
        )

    for pattern in COMPARISON_PATTERNS:
        if re.search(pattern, query_lower):
            return QueryClassification(
                query_type=QueryType.COMPARISON,
                confidence=0.85,
                reasoning="Contains comparison keywords",
                suggested_chunks=8,
                suggested_temperature=0.1,
            )

    for pattern in SUMMARIZATION_PATTERNS:
        if re.search(pattern, query_lower):
            return QueryClassification(
                query_type=QueryType.SUMMARIZATION,
                confidence=0.90,
                reasoning="Requesting summary or overview",
                suggested_chunks=10,
                suggested_temperature=0.3,
            )

    for pattern in ANALYTICAL_PATTERNS:
        if re.search(pattern, query_lower):
            return QueryClassification(
                query_type=QueryType.ANALYTICAL,
                confidence=0.80,
                reasoning="Requires reasoning or explanation",
                suggested_chunks=8,
                suggested_temperature=0.2,
            )

    # Default: factual
    return QueryClassification(
        query_type=QueryType.FACTUAL,
        confidence=0.70,
        reasoning="Default classification (simple factual query)",
        suggested_chunks=3,
        suggested_temperature=0.0,
    )


# Chunk count and temperature for each type, as the rule-based results use
_TYPE_DEFAULTS = {
    QueryType.FACTUAL: (3, 0.0),
    QueryType.ANALYTICAL: (8, 0.2),
    QueryType.COMPARISON: (8, 0.1),
    QueryType.SUMMARIZATION: (10, 0.3),
    QueryType.CONVERSATIONAL: (0, 0.7),
    QueryType.META: (0, 0.3),
}

_LLM_PROMPT = """Classify this user message into exactly one category.

Categories:
- factual: A question about facts in the user's documents (what, when, who, how much)
- analytical: A question needing reasoning over the documents (why, how, explain)
- comparison: Comparing two or more things in the documents
- summarization: Asking for a summary or overview of document content
- conversational: Only greetings, thanks or small talk, with no question about documents
- meta: Asking which or how many documents or files exist, not about their content

If the message mixes small talk with a document question, use the document question's category.
The message may be a follow-up in a conversation; a follow-up about an earlier topic is a
document question, never conversational.

Message: {query}

Respond with ONLY a JSON object:
{{"type": "category_name", "confidence": 0.0-1.0}}"""


def parse_llm_classification(content: str) -> QueryClassification:
    """Parse the classifier LLM's JSON reply. Raises ValueError if it is unusable."""
    text = content.strip()
    if text.startswith("```"):  # Models sometimes wrap JSON in a code fence
        text = text.strip("`").removeprefix("json").strip()

    try:
        result = json.loads(text)
        query_type = QueryType(str(result["type"]).strip().lower())
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Unusable classifier reply: {content[:200]!r}") from exc

    try:
        confidence = min(max(float(result.get("confidence", 0.8)), 0.0), 1.0)
    except TypeError, ValueError:
        confidence = 0.8
    chunks, temperature = _TYPE_DEFAULTS[query_type]

    return QueryClassification(
        query_type=query_type,
        confidence=confidence,
        # Not asked for: it is written after the type, so it cannot improve it, and costs ~400 ms
        reasoning="LLM classification",
        suggested_chunks=chunks,
        suggested_temperature=temperature,
    )


async def classify_query_llm(query: str, llm: OpenAIClient | None = None) -> QueryClassification:
    """
    Classify a query using the LLM, for messages the rules are unsure about.

    Costs one small LLM call. Raises if the call fails or the reply is
    unusable, so the caller can keep the rule-based result and record why.
    """
    llm = llm or OpenAIClient(model="gpt-4o-mini")
    # json.dumps quotes the message, so it cannot break out of the prompt's structure
    prompt = _LLM_PROMPT.format(query=json.dumps(query))
    response = await llm.generate(
        messages=[LLMMessage(role="user", content=prompt)],
        temperature=0.0,
        max_tokens=100,
    )
    return parse_llm_classification(response.content)
