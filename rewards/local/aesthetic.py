from __future__ import annotations

from typing import Any

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.utils import to_nchw_uint8_tensor
from flow_grpo.rewards.local.scorers.aesthetic_scorer import AestheticScorer


class AestheticReward(BaseReward):
    def __init__(self, dtype: torch.dtype = torch.float32, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scorer = AestheticScorer(dtype=dtype).to(self.device)

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        tensor = to_nchw_uint8_tensor(images, device=self.device)
        scores = self.scorer(tensor)
        scores_list = scores.detach().cpu().view(-1).tolist()
        return RewardResult(scores=scores_list, rewards=scores_list, extra={})
