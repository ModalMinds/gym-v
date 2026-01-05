from __future__ import annotations

from typing import Any

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.geneval.gen_eval import load_geneval
from flow_grpo.rewards.utils import to_pil_list


class GenevalReward(BaseReward):
    """
    Local Geneval reward wrapper. Uses vendored gen_eval under rewards/local/geneval.
    """

    def __init__(self, device: torch.device | str = "cpu", **kwargs: Any) -> None:
        super().__init__(device=device, **kwargs)
        self.inference_fn = load_geneval()

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        pil_images = to_pil_list(images)
        meta_datas = []
        only_strict = True
        if metadata:
            meta_datas = metadata.get("meta_datas", meta_datas)
            only_strict = metadata.get("only_strict", only_strict)

        scores, rewards, strict_rewards, group_rewards, group_strict_rewards = self.inference_fn(
            pil_images, meta_datas, only_strict
        )
        return RewardResult(
            scores=scores,
            rewards=rewards,
            strict_rewards=strict_rewards,
            group_rewards=group_rewards,
            group_strict_rewards=group_strict_rewards,
        )
