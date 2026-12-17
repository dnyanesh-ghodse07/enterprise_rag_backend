"""Agent API request and response schemas."""

from pydantic import BaseModel, Field


class AgentStepTrace(BaseModel):
    """Trace of a single reasoning or tool step."""

    step: int
    action: str  # "think", "tool_call", "answer", "error"
    tool: str | None = None
    input: dict | None = None
    output: str | None = None
    duration_ms: float = 0.0


class AgentMetadata(BaseModel):
    """Execution stats for the agent run."""

    total_steps: int
    total_tokens: int
    total_cost: float
    total_duration_ms: float
    was_truncated: bool
    tools_used: list[str] = Field(default_factory=list)


class AgentResponse(BaseModel):
    """Full non-streaming agent response."""

    answer: str
    conversation_id: str
    trace: list[AgentStepTrace]
    metadata: AgentMetadata


class ToolParameterSchema(BaseModel):
    name: str
    type: str
    description: str
    required: bool = True


class ToolInfoSchema(BaseModel):
    name: str
    description: str
    parameters: list[ToolParameterSchema]
