from __future__ import annotations

from typing import Any, List

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.scorers.clip_scorer import ClipScorer
from flow_grpo.rewards.utils import to_nchw_float_tensor


class ClipScoreReward(BaseReward):
    def __init__(
        self,
        model_name_or_path: str = "openai/clip-vit-large-patch14",
        processor_name_or_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.scorer = ClipScorer(
            device=self.device,
            model_name_or_path=model_name_or_path,
            processor_name_or_path=processor_name_or_path,
        )

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        prompts = list(prompts or [])
        tensor = to_nchw_float_tensor(images, device=self.device, dtype=torch.float32, normalize="auto")
        scores = self.scorer(tensor, prompts)
        scores_list = scores.detach().cpu().view(-1).tolist()
        return RewardResult(scores=scores_list, rewards=scores_list, extra={})


class ImageSimilarityReward(BaseReward):
    def __init__(
        self,
        model_name_or_path: str = "openai/clip-vit-large-patch14",
        processor_name_or_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.scorer = ClipScorer(
            device=self.device,
            model_name_or_path=model_name_or_path,
            processor_name_or_path=processor_name_or_path,
        )

    def _to_torch(self, images) -> torch.Tensor:
        return to_nchw_float_tensor(
            images,
            device=self.device,
            dtype=torch.float32,
            normalize="auto",
            flatten_video=True,
        )

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        if metadata is None or "ref_images" not in metadata:
            raise ValueError("metadata must contain 'ref_images' for image similarity reward.")
        ref_images = metadata["ref_images"]
        img_tensor = self._to_torch(images)
        ref_tensor = self._to_torch(ref_images)
        scores = self.scorer.image_similarity(img_tensor, ref_tensor)
        scores_list: List[float] = scores.detach().cpu().view(-1).tolist()
        return RewardResult(scores=scores_list, rewards=scores_list, extra={})
