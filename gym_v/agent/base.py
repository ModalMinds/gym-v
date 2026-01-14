from abc import ABC, abstractmethod
from typing import Any

from gym_v.core import Observation


class BaseAgent(ABC):
    """Base class for agents."""

    @abstractmethod
    def rollout(self, observation: Observation) -> Any:
        """
        Define the rollout logic.

        Args:
            observation: The observation from the environment.

        Returns:
            The action to be taken in the environment.
        """
        pass
