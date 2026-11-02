"""
Tool definitions for the Cognix AI agent.

A TOOL is a function the agent can call during reasoning.
Each tool has:
  - name: unique identifier
  - description: tells the LLM WHEN to use this tool
  - parameters: JSON schema for the function arguments
  - handler: the actual Python function

GOOD TOOL DESCRIPTIONS ARE CRITICAL.
The LLM reads the description to decide which tool to use.
  Bad:  "Search documents"
  Good: "Search the knowledge base for documents relevant to a query.
         Use this when you need to find specific information from
         uploaded documents. Returns the top matching passages with
         source citations."

Think of tool descriptions as API documentation for the LLM.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine


@dataclass
class ToolParameter:
    """A single parameter for a tool."""
    name: str
    type: str               # "string", "number", "integer", "boolean", "array"
    description: str
    required: bool = True
    default: Any = None
    enum: list[str] | None = None


@dataclass
class Tool:
    """
    A tool that the agent can use.
    
    The tool definition is sent to OpenAI as a function schema.
    The handler is the Python function that actually executes.
    """
    name: str
    description: str
    parameters: list[ToolParameter] = field(default_factory=list)
    handler: Callable[..., Coroutine[Any, Any, str]] | None = None
    is_destructive: bool = False   # Requires confirmation
    
    def to_openai_schema(self) -> dict:
        """
        Convert to OpenAI function calling format.
        
        This is what gets sent in the API request.
        """
        properties = {}
        required = []
        
        for param in self.parameters:
            prop: dict[str, Any] = {
                "type": param.type,
                "description": param.description,
            }
            if param.enum:
                prop["enum"] = param.enum
            if param.default is not None:
                prop["default"] = param.default
            
            properties[param.name] = prop
            
            if param.required:
                required.append(param.name)
        
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }
