"""Chat API request and response schemas."""

from uuid import UUID
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Schema for chat messages."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="The question to ask",
        examples=["What was Q4 revenue?"],
    )
    conversation_id: UUID | None = Field(
        default=None,
        description="Continue an existing conversation (omit for new)",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Restrict search to specific documents",
    )
    stream: bool = Field(
        default=False,
        description="Stream the response token-by-token",
    )


class SourceReference(BaseModel):
    """A source reference in a chat response."""

    index: int
    document_id: str
    document_title: str | None = None
    page_number: int | None = None
    section_heading: str | None = None
    relevance_score: float
    content: str | None = None  # Text of the cited chunk


class TokenUsage(BaseModel):
    """
    Tokens used to generate the answer.

    Excludes helper calls (rewrite, multi-query, HyDE, compression).
    """

    input: int = 0
    output: int = 0
    total: int = 0
    cost_estimate_usd: float = 0.0


class ChatMetadata(BaseModel):
    """How a question was answered, for tracing a request."""

    tokens: TokenUsage = Field(default_factory=TokenUsage)
    model: str | None = None  # None when no LLM answer was needed
    query_type: str
    rewritten_query: str | None = None  # None when the question was not changed
    # "hybrid" (meaning and keywords), "keyword" if semantic search was unavailable
    # for any query, or None when nothing was searched. See hyde_used for HyDE.
    search_type: str | None = None
    chunks_retrieved: int = 0  # Chunks given to the model
    multi_query_used: bool = False
    hyde_used: bool = False
    compression_used: bool = False
    rerank_used: bool = False
    total_time_ms: float


class ChatResponse(BaseModel):
    """Complete chat response."""

    answer: str
    conversation_id: str
    sources: list[SourceReference]
    metadata: ChatMetadata


class ConversationListItem(BaseModel):
    """A conversation in the list view."""

    id: str
    title: str
    message_count: int
    created_at: str | None = None
    updated_at: str | None = None
