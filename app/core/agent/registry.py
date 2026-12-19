"""
Tool registry — registers and manages all available tools.

The registry is the "toolbox" that the agent can reach into.
Each tool is registered with its handler function.

ADDING A NEW TOOL:
  1. Define the Tool (name, description, parameters)
  2. Write the async handler function
  3. Register it: registry.register(tool)

That's it. The agent automatically sees the new tool.
"""

import json
import logging
from typing import Any

from openinference.semconv.trace import SpanAttributes

from app.core.agent.tools import Tool
from app.core.tracing import SpanKind, set_error, set_output, span

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Registry of tools available to the agent.

    Thread-safe, singleton pattern.
    """

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        if tool.name in self._tools:
            logger.warning(f"Tool '{tool.name}' already registered, overwriting")
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """List all registered tools."""
        return list(self._tools.values())

    def get_openai_schemas(self) -> list[dict]:
        """Get all tools in OpenAI function calling format."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """
        Execute a tool by name with the given arguments.

        Returns the result as a string (sent back to the LLM).
        """
        tool = self._tools.get(name)

        if not tool:
            return f"Error: Tool '{name}' not found."

        if not tool.handler:
            return f"Error: Tool '{name}' has no handler."

        parameters = json.dumps(arguments, default=str)
        with span(
            name,
            SpanKind.TOOL,
            {
                SpanAttributes.TOOL_NAME: name,
                SpanAttributes.TOOL_PARAMETERS: parameters,
                SpanAttributes.INPUT_VALUE: parameters,
            },
        ):
            try:
                result = str(await tool.handler(**arguments))
                logger.info(f"Tool '{name}' executed successfully")
            except Exception as e:
                logger.error(f"Tool '{name}' failed: {e}")
                set_error(e)
                return f"Error executing {name}: {str(e)}"
            set_output(result)
            return result
