"""
Shared abstractions for reward implementations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class RewardResult:
    scores: List[float]
    rewards: Optional[List[float]] = None
    reasoning: Optional[List[str]] = None
    strict_rewards: Optional[List[float]] = None
    group_rewards: Optional[Dict[str, List[float]]] = None
    group_strict_rewards: Optional[Dict[str, List[float]]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseReward(ABC):
    """Base class for local reward implementations."""

    def __init__(self, device: Optional[torch.device | str] = None, **_: Any) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @abstractmethod
    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        """Compute reward for a batch of images."""

    def __call__(self, images, prompts=None, metadata=None) -> RewardResult:
        return self.score(images, prompts=prompts, metadata=metadata)
