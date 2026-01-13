from __future__ import annotations

from typing import Any

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.utils import to_pil_list
from flow_grpo.rewards.local.qwenvl.score import QwenVLScorer


class QwenVLReward(BaseReward):
    def __init__(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        **kwargs: Any,
    ) -> None:
        model_name_or_path = kwargs.pop("model_name_or_path", "Qwen/Qwen2.5-VL-7B-Instruct")
        processor_name_or_path = kwargs.pop("processor_name_or_path", model_name_or_path)
        super().__init__(device=device, **kwargs)

        self.scorer = QwenVLScorer(
            dtype=dtype,
            device=self.device,
            model_name_or_path=model_name_or_path,
            processor_name_or_path=processor_name_or_path,
        )

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        pil_images = to_pil_list(images)
        prompt_list = list(prompts or [])
        scores = self.scorer(prompt_list, pil_images)
        scores_list = list(scores)
        return RewardResult(scores=scores_list, rewards=scores_list, extra={})
