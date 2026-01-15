"""Core definitions for tools."""

from __future__ import annotations

import time
from typing import Any, Protocol

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """Represents a request to execute a tool."""

    name: str
    args: dict[str, Any]
    call_id: str = Field(default_factory=lambda: f"call_{int(time.time() * 1000)}")


class ToolResult(BaseModel):
    """Represents the result of a tool execution."""

    name: str
    call_id: str
    ok: bool
    output_text: str
    error: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    # Support for multimodal content (text + images)
    # Each item is a content part, e.g., {"type": "text", "text": "..."} or {"type": "image_url", ...}
    content: list[dict[str, Any]] | None = None


class Tool(Protocol):
    """Protocol for tools.

    Tools must implement a run method that takes a dictionary of arguments
    and returns a ToolResult.
    """

    name: str
    description: str

    @property
    def parameters(self) -> dict[str, Any]:
        """JSON schema for tool arguments."""
        ...

    def run(self, args: dict[str, Any]) -> ToolResult:
        """Run the tool with the given arguments."""
        ...


class ToolRegistry:
    """Registry for managing available tools."""

    def __init__(self, tools: list[Tool]):
        self._tools: dict[str, Tool] = {t.name: t for t in tools}

    def get(self, name: str) -> Tool:
        """Get a tool by name."""
        if name not in self._tools:
            raise KeyError(
                f"Tool not found: {name}. Available: {list(self._tools.keys())}"
            )
        return self._tools[name]

    def list_specs(self) -> list[dict[str, Any]]:
        """List specifications of all available tools."""
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self._tools.values()
        ]


class ToolAPI:
    """Interface for agents to interact with tools.

    Handles implementation details like logging, retries, etc.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        max_retries: int = 1,
        enable_logging: bool = True,
    ):
        self.registry = registry
        self.max_retries = max_retries
        self.enable_logging = enable_logging
        self.trace: list[tuple[ToolCall, ToolResult]] = []

    def call(
        self, name: str, args: dict[str, Any], *, call_id: str | None = None
    ) -> ToolResult:
        """Execute a tool by name."""
        try:
            tool = self.registry.get(name)
        except KeyError as e:
            return ToolResult(
                name=name,
                call_id=call_id or f"call_{int(time.time() * 1000)}",
                ok=False,
                output_text="",
                error=str(e),
            )

        tool_call = ToolCall(
            name=name, args=args, call_id=call_id or f"call_{int(time.time() * 1000)}"
        )

        last_err: str | None = None
        for _ in range(self.max_retries + 1):
            try:
                result = tool.run(tool_call.args)
                # Ensure name and call_id are set
                result.name = name
                result.call_id = tool_call.call_id

                if self.enable_logging:
                    self.trace.append((tool_call, result))
                return result
            except Exception as e:
                last_err = repr(e)

        result = ToolResult(
            name=name,
            call_id=tool_call.call_id,
            ok=False,
            output_text="",
            error=last_err or "Unknown tool error",
        )
        if self.enable_logging:
            self.trace.append((tool_call, result))
        return result
