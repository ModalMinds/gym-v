"""Parameter controllers for difficulty-based environment configuration.

This module provides base classes for managing environment parameters that
change based on difficulty levels. Controllers implement progressive
difficulty scaling through different strategies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ParameterController(ABC):
    """Stateless difficulty-to-parameter mapping.

    Subclasses implement get_parameters() as a static method that directly
    computes parameter values from the difficulty level.

    Example:
        >>> class MyController(ParameterController):
        ...     @staticmethod
        ...     def get_parameters(difficulty: int) -> dict[str, Any]:
        ...         return {"grid_size": min(10, 3 + difficulty)}
        ...
        >>> MyController.get_parameters(5)
        {'grid_size': 8}
    """

    @staticmethod
    @abstractmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        """Return parameters for the given difficulty level.

        Args:
            difficulty: Non-negative integer difficulty level.

        Returns:
            Dictionary mapping parameter names to their values.
        """
        pass


def linear_scale(
    difficulty: int, min_val: float, max_val: float, step: float = 1.0
) -> float:
    """Linearly scale value based on difficulty.

    Formula: min(max_val, min_val + difficulty * step)

    This is useful for parameters that should grow linearly with difficulty,
    but have a maximum cap (e.g., grid size, number of objects).

    Args:
        difficulty: Current difficulty level (typically 0-10+).
        min_val: Minimum value (at difficulty 0).
        max_val: Maximum value (cap, won't exceed this).
        step: Increment per difficulty level (default 1.0).

    Returns:
        Scaled value, capped at max_val.

    Examples:
        >>> linear_scale(5, 3, 10, 1)  # difficulty 5: 3 + 5*1 = 8
        8
        >>> linear_scale(10, 3, 10, 1)  # difficulty 10: capped at 10
        10
        >>> linear_scale(3, 0.2, 0.8, 0.1)  # works with floats too
        0.5
    """
    return min(max_val, min_val + difficulty * step)


def staged_value(difficulty: int, stages: list[tuple[int, Any]]) -> Any:
    """Return value from highest stage where difficulty >= threshold.

    This is useful for discrete difficulty levels (Easy/Medium/Hard)
    rather than continuous scaling.

    Args:
        difficulty: Current difficulty level.
        stages: List of (threshold, value) tuples, sorted by threshold ascending.
                Format: [(min_difficulty, value), ...]

    Returns:
        Value from the highest applicable stage.

    Examples:
        >>> # Typical game difficulty mapping
        >>> stages = [(0, "Easy"), (3, "Medium"), (6, "Hard")]
        >>> staged_value(0, stages)
        'Easy'
        >>> staged_value(4, stages)  # >= 3, so Medium
        'Medium'
        >>> staged_value(10, stages)  # >= 6, so Hard
        'Hard'

        >>> # Works with any value type
        >>> stages = [(0, 5), (3, 10), (6, 20)]
        >>> staged_value(4, stages)
        10
    """
    result = stages[0][1]
    for threshold, value in stages:
        if difficulty >= threshold:
            result = value
    return result
