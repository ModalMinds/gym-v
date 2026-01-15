"""Base agent definition."""

from __future__ import annotations

from typing import Any, Protocol

from gym_v.core import Observation


class Agent(Protocol):
    """Protocol for agents."""

    def act(self, observation: Observation) -> dict[str, Any]:
        """Choose an action based on the observation.

        Args:
            observation: The current environment observation.

        Returns:
            A dictionary representing the action to take.
        """
        ...

    def reset(self) -> None:
        """Reset the agent's internal state for a new episode."""
        ...
