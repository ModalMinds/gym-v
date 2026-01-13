from __future__ import annotations

from typing import Any

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.hpsv3.score import HPSv3Scorer


class HPSv3Reward(BaseReward):
    def __init__(self, device: str | torch.device = "cuda", config_path=None, checkpoint_path=None, **kwargs: Any) -> None:
        super().__init__(device=device, **kwargs)
        self.scorer = HPSv3Scorer(
            device=str(self.device),
            config_path=config_path,
            checkpoint_path=checkpoint_path,
        )

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        prompts = [prompt if isinstance(prompt, str) else str(prompt) for prompt in (prompts or [])]
        aggregated_scores, frame_scores = self.scorer(images, prompts)
        return RewardResult(
            scores=aggregated_scores,
            rewards=aggregated_scores,
            extra={"hpsv3_frame_scores": frame_scores},
        )
