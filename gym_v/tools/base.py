from abc import ABC, abstractmethod
from typing import Any

from gym_v.core import Observation


class BaseTool(ABC):
    """Base class for all tools."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    @abstractmethod
    def execute(self, **kwargs) -> Observation:
        """
        Execute the tool with the given arguments.

        Returns:
            Observation: The result of the tool execution wrapped as an Observation.
        """
        pass

    @property
    def schema(self) -> dict[str, Any]:
        """Return the JSON schema for the tool (OpenAI function calling format)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
