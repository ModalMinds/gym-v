from __future__ import annotations

from typing import Any

import torch

from gym_v.deploy.rewards.base import BaseReward, RewardResult
from gym_v.deploy.rewards.local.geneval.gen_eval import load_geneval
from gym_v.deploy.rewards.utils import to_pil_list


class GenevalReward(BaseReward):
    """
    Local Geneval reward wrapper. Uses vendored gen_eval under rewards/local/geneval.
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        config_path: str | None = None,
        ckpt_root: str | None = None,
        object_names_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(device=device, **kwargs)
        self.inference_fn = load_geneval(
            device=str(self.device),
            config_path=config_path,
            ckpt_root=ckpt_root,
            object_names_path=object_names_path,
        )

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        pil_images = to_pil_list(images)
        meta_datas = []
        only_strict = True
        if metadata:
            if isinstance(metadata, dict):
                meta_datas = metadata.get("meta_datas", meta_datas)
                only_strict = metadata.get("only_strict", only_strict)
            else:
                meta_datas = metadata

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
