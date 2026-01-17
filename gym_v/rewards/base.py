"""
Shared abstractions for reward implementations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class RewardResult:
    scores: list[float]
    rewards: list[float] | None = None
    reasoning: list[str] | None = None
    strict_rewards: list[float] | None = None
    group_rewards: dict[str, list[float]] | None = None
    group_strict_rewards: dict[str, list[float]] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class BaseReward(ABC):
    """Base class for local reward implementations."""

    def __init__(self, device: torch.device | str | None = None, **_: Any) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    @abstractmethod
    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        """Compute reward for a batch of images."""

    def __call__(self, images, prompts=None, metadata=None) -> RewardResult:
        return self.score(images, prompts=prompts, metadata=metadata)
