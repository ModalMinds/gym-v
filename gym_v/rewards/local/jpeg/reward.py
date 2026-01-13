from __future__ import annotations

from typing import Any

import numpy as np

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.jpeg.score import JPEGSizeScorer


class _JPEGBaseReward(BaseReward):
    def __init__(self, quality: int = 95, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scorer = JPEGSizeScorer(quality=quality)

    def _compress_sizes(self, images) -> list[float]:
        return self.scorer(images)


class JPEGIncompressibilityReward(_JPEGBaseReward):
    """Higher sizes -> larger reward."""

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        sizes = self._compress_sizes(images)
        return RewardResult(scores=sizes, rewards=sizes, extra={})


class JPEGCompressibilityReward(_JPEGBaseReward):
    """Smaller sizes -> larger reward (negative of incompressibility)."""

    def __init__(self, scale: float = 500.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scale = scale

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        sizes = self._compress_sizes(images)
        rewards = list(-np.array(sizes) / self.scale)
        return RewardResult(scores=rewards, rewards=rewards, extra={})
