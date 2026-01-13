from __future__ import annotations

from typing import Any

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.geneval2.score import Geneval2Scorer
from flow_grpo.rewards.utils import to_pil_list


class Geneval2Reward(BaseReward):
    def __init__(
        self,
        method: str = "soft_tifa_am",
        model_name_or_path: str = "Qwen/Qwen3-VL-8B-Instruct",
        dtype: torch.dtype | str = "auto",
        device_map: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.method = method
        self.scorer = Geneval2Scorer(
            model_name_or_path=model_name_or_path,
            device=self.device,
            torch_dtype=dtype,
            device_map=device_map,
        )

    def _normalize_metadata(self, metadata, expected: int) -> list[dict | None]:
        if metadata is None:
            return [None] * expected
        if isinstance(metadata, dict) and "meta_datas" in metadata:
            meta_list = metadata["meta_datas"]
        elif isinstance(metadata, list):
            meta_list = metadata
        else:
            meta_list = [metadata] * expected
        if len(meta_list) != expected:
            raise ValueError("metadata length must match number of images for geneval2.")
        return meta_list

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        pil_images = to_pil_list(images)
        prompt_list = list(prompts or [])
        if len(prompt_list) != len(pil_images):
            raise ValueError("Number of prompts must match number of images for geneval2.")
        meta_list = self._normalize_metadata(metadata, len(pil_images))
        scores, score_lists = self.scorer.evaluate(pil_images, prompt_list, meta_list, self.method)
        return RewardResult(
            scores=scores,
            rewards=scores,
            extra={"geneval2_score_lists": score_lists, "geneval2_method": self.method},
        )
