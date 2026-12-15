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

import logging
import re
from dataclasses import dataclass
from enum import Enum

from app.core.llm import LLMMessage, OpenAIClient

logger = logging.getLogger(__name__)


class QueryType(str, Enum):
    """Classification of user queries."""
    FACTUAL = "factual"             # "What was X?" "How much?"
    ANALYTICAL = "analytical"       # "Why?" "How does X work?"
    COMPARISON = "comparison"       # "Compare X and Y"
    SUMMARIZATION = "summarization" # "Summarize" "Overview"
    CONVERSATIONAL = "conversational"  # "Hello" "Thanks"
    META = "meta"                   # "What documents?" "How many files?"


@dataclass
class QueryClassification:
    """Result of query classification."""
    query_type: QueryType
    confidence: float       # 0.0 - 1.0
    reasoning: str          # Why this classification
    suggested_chunks: int   # Recommended number of chunks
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
CONVERSATIONAL_MESSAGE = re.compile(
    rf"{_SMALL_TALK}(?: (?:{_SMALL_TALK}|{_SMALL_TALK_ENDING}))*"
)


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


async def classify_query_llm(query: str) -> QueryClassification:
    """
    Classify a query using the LLM (for ambiguous cases).
    
    More accurate than rule-based but costs ~$0.001 per call.
    Used when rule-based confidence is below threshold.
    """
    llm = OpenAIClient(model="gpt-4o-mini")
    
    prompt = f"""Classify this user query into exactly one category.

Categories:
- factual: Simple fact extraction (what, when, who, how much)
- analytical: Requires reasoning (why, how, explain, analyze)
- comparison: Comparing two or more things
- summarization: Requesting a summary or overview
- conversational: Greetings, thanks, small talk (NOT document questions)
- meta: Questions about documents/system themselves

Query: "{query}"

Respond with ONLY a JSON object:
{{"type": "category_name", "confidence": 0.0-1.0, "reasoning": "brief explanation"}}"""
    
    try:
        response = await llm.generate(
            messages=[LLMMessage(role="user", content=prompt)],
            temperature=0.0,
            max_tokens=100,
        )
        
        import json
        result = json.loads(response.content)
        query_type = QueryType(result["type"])
        
        # Map to chunk recommendations
        chunk_map = {
            QueryType.FACTUAL: (3, 0.0),
            QueryType.ANALYTICAL: (8, 0.2),
            QueryType.COMPARISON: (8, 0.1),
            QueryType.SUMMARIZATION: (10, 0.3),
            QueryType.CONVERSATIONAL: (0, 0.7),
            QueryType.META: (0, 0.3),
        }
        chunks, temp = chunk_map.get(query_type, (5, 0.1))
        
        return QueryClassification(
            query_type=query_type,
            confidence=result.get("confidence", 0.8),
            reasoning=result.get("reasoning", "LLM classification"),
            suggested_chunks=chunks,
            suggested_temperature=temp,
        )
    except Exception as e:
        logger.warning(f"LLM classification failed: {e}, using rule-based")
        return classify_query(query)
