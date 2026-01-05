from __future__ import annotations

from typing import Any

import torch

from flow_grpo.rewards.local.scorers.imagereward_scorer import ImageRewardScorer
from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.utils import to_pil_list


class ImageRewardReward(BaseReward):
    def __init__(
        self,
        dtype: torch.dtype = torch.float32,
        model_name_or_path: str = "ImageReward-v1.0",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.scorer = ImageRewardScorer(dtype=dtype, device=self.device, model_name_or_path=model_name_or_path)

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        prompts = [p for p in (prompts or [])]
        pil_images = to_pil_list(images)
        scores = self.scorer(prompts, pil_images)
        if hasattr(scores, "detach"):
            scores_list = scores.detach().cpu().view(-1).tolist()
        else:
            scores_list = list(scores)
        return RewardResult(scores=scores_list, rewards=scores_list, extra={})
