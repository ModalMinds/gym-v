from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.utils import to_pil_list


def load_deqascore(
    model_name_or_path: str = "zhiyuanyou/DeQA-Score-Mix3",
    *,
    device: torch.device | str = "cuda",
    torch_dtype: torch.dtype | None = None,
):
    resolved_device = torch.device(device) if isinstance(device, str) else device
    if torch_dtype is None:
        torch_dtype = torch.float16 if resolved_device.type == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        attn_implementation="eager",
        torch_dtype=torch_dtype,
        device_map=None,
    ).to(resolved_device)
    model.requires_grad_(False)

    @torch.no_grad()
    def compute_deqascore(images):
        score = model.score(images)
        score = score / 5
        if torch.is_tensor(score):
            return score.detach().cpu().flatten().tolist()
        return [float(sc) for sc in score]

    return compute_deqascore


class DeqaReward(BaseReward):
    """
    Local DeQA reward wrapper using the vendored DeQA model.
    """

    def __init__(
        self,
        model_name_or_path: str = "zhiyuanyou/DeQA-Score-Mix3",
        *,
        model_name: str | None = None,
        torch_dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        **kwargs: Any,
    ) -> None:
        if model_name is not None:
            model_name_or_path = model_name
        super().__init__(device=device, **kwargs)
        self.inference_fn = load_deqascore(
            model_name_or_path=model_name_or_path,
            device=self.device,
            torch_dtype=torch_dtype,
        )

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        pil_images = to_pil_list(images)
        outputs = self.inference_fn(pil_images)
        return RewardResult(scores=outputs, rewards=outputs)
