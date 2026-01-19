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

    def to_item_list(self) -> list[dict[str, Any]]:
        if not self.scores:
            return []
        items: list[dict[str, Any]] = []
        for idx, score in enumerate(self.scores):
            item: dict[str, Any] = {
                "scores": score,
                "rewards": _safe_index(self.rewards, idx),
                "reasoning": _safe_index(self.reasoning, idx),
                "strict_rewards": _safe_index(self.strict_rewards, idx),
                "group_rewards": _group_item(self.group_rewards, idx),
                "group_strict_rewards": _group_item(self.group_strict_rewards, idx),
                "extra": _extra_item(self.extra, idx),
            }
            items.append(item)
        return items


def _safe_index(values: list[Any] | None, idx: int) -> Any:
    if values is None:
        return None
    if idx >= len(values):
        return None
    return values[idx]


def _group_item(values: dict[str, list[Any]] | None, idx: int) -> dict[str, Any] | None:
    if not values:
        return None
    item: dict[str, Any] = {}
    for key, group_values in values.items():
        item[key] = _safe_index(group_values, idx)
    return item


def _extra_item(extra: dict[str, Any], idx: int) -> dict[str, Any]:
    if not extra:
        return {}
    item: dict[str, Any] = {}
    for key, value in extra.items():
        if isinstance(value, list | tuple):
            item[key] = _safe_index(list(value), idx)
        else:
            item[key] = value
    return item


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
