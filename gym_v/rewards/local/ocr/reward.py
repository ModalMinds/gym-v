from __future__ import annotations

from typing import Any

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.ocr.score import OcrScorer, OcrScorer_video_or_image
from flow_grpo.rewards.utils import to_nfhwc_uint8_numpy, to_pil_list


class OCRReward(BaseReward):
    def __init__(
        self,
        device: torch.device | str | None = None,
        use_gpu: bool | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(device=device or "cpu", **kwargs)

        if use_gpu is None:
            resolved = torch.device(self.device) if isinstance(self.device, str) else self.device
            use_gpu = resolved.type == "cuda"
        self.scorer = OcrScorer(use_gpu=use_gpu)

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        pil_images = to_pil_list(images)
        prompt_list = list(prompts or [])
        scores = self.scorer(pil_images, prompt_list)
        return RewardResult(scores=scores, rewards=scores, extra={})


class VideoOCRReward(BaseReward):
    def __init__(
        self,
        device: torch.device | str | None = None,
        use_gpu: bool | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(device=device or "cpu", **kwargs)

        if use_gpu is None:
            resolved = torch.device(self.device) if isinstance(self.device, str) else self.device
            use_gpu = resolved.type == "cuda"
        self.scorer = OcrScorer_video_or_image(use_gpu=use_gpu)

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        prompt_list = list(prompts or [])
        ocr_inputs = to_nfhwc_uint8_numpy(images) if getattr(images, "ndim", None) == 5 else to_pil_list(images)
        scores = self.scorer(ocr_inputs, prompt_list)
        return RewardResult(scores=scores, rewards=scores, extra={})
