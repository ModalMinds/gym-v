from __future__ import annotations

from typing import Any

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.unifiedreward.score import UnifiedRewardScorer
from flow_grpo.rewards.utils import to_pil_list


class UnifiedRewardSGLang(BaseReward):
    def __init__(
        self,
        device: torch.device | str | None = "cpu",
        base_url: str = "http://127.0.0.1:17140/v1",
        api_key: str = "flowgrpo",
        model: str = "UnifiedReward-7b-v1.5",
        max_concurrency: int | None = None,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        backoff_jitter: float = 0.2,
        **kwargs: Any,
    ) -> None:
        super().__init__(device=device, **kwargs)
        self.scorer = UnifiedRewardScorer(
            base_url=base_url,
            api_key=api_key,
            model=model,
            max_concurrency=max_concurrency,
            max_retries=max_retries,
            backoff_base=backoff_base,
            backoff_max=backoff_max,
            backoff_jitter=backoff_jitter,
        )

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        images_pil = [img.resize((512, 512)) for img in to_pil_list(images)]
        prompt_list = list(prompts or [])
        scores = self.scorer(images_pil, prompt_list)
        return RewardResult(scores=scores, rewards=scores, extra={})
