from __future__ import annotations

from typing import Any

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.rise.score import RiseScorer
from flow_grpo.rewards.utils import to_pil_list


def _normalize_metadata(metadata, expected: int) -> list[dict]:
    if metadata is None:
        raise ValueError("rise reward requires metadata per sample.")
    if isinstance(metadata, dict) and "meta_datas" in metadata:
        meta_list = metadata["meta_datas"]
    elif isinstance(metadata, list):
        meta_list = metadata
    else:
        meta_list = [metadata] * expected
    if len(meta_list) != expected:
        raise ValueError("metadata length must match number of images for rise reward.")
    return meta_list


class RiseReward(BaseReward):
    def __init__(
        self,
        rise_root: str | None = None,
        model: str = "gpt-4.1-2025-04-14",
        azure_endpoint: str | None = None,
        api_version: str | None = "2024-03-01-preview",
        api_key: str | None = None,
        base_url: str | None = None,
        max_concurrency: int | None = None,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        backoff_jitter: float = 0.2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.scorer = RiseScorer(
            rise_root=rise_root,
            model=model,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
            api_key=api_key,
            base_url=base_url,
            max_concurrency=max_concurrency,
            max_retries=max_retries,
            backoff_base=backoff_base,
            backoff_max=backoff_max,
            backoff_jitter=backoff_jitter,
        )

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        pil_images = to_pil_list(images)
        prompt_list = list(prompts or [])
        if len(prompt_list) != len(pil_images):
            raise ValueError("Number of prompts must match number of images for rise reward.")
        meta_list = _normalize_metadata(metadata, len(pil_images))
        scores, extras = self.scorer(pil_images, prompt_list, meta_list)
        return RewardResult(scores=scores, rewards=scores, extra={"rise_details": extras})
