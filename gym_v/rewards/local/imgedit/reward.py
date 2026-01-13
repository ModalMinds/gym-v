from __future__ import annotations

from typing import Any

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.imgedit.score import ImgEditScorer
from flow_grpo.rewards.utils import to_pil_list


def _extract_source_images(metadata, expected: int):
    if metadata is None:
        raise ValueError("imgedit reward requires metadata with source images and edit types.")
    if isinstance(metadata, dict):
        if "source_images" not in metadata or "edit_types" not in metadata:
            raise ValueError("metadata must include 'source_images' and 'edit_types' for imgedit reward.")
        source_images = metadata["source_images"]
        edit_types = metadata["edit_types"]
        return source_images, edit_types
    if isinstance(metadata, list):
        source_images = []
        edit_types = []
        for item in metadata:
            if not isinstance(item, dict):
                raise ValueError("metadata list entries must be dicts for imgedit reward.")
            if "source_image" not in item or "edit_type" not in item:
                raise ValueError("metadata entries must include 'source_image' and 'edit_type' for imgedit reward.")
            source_images.append(item["source_image"])
            edit_types.append(item["edit_type"])
        if len(source_images) != expected:
            raise ValueError("metadata length must match number of images for imgedit reward.")
        return source_images, edit_types
    raise ValueError("metadata must be a dict or list for imgedit reward.")


class ImgEditReward(BaseReward):
    def __init__(
        self,
        prompts: dict | None = None,
        prompts_path: str | None = None,
        model: str = "gpt-4o-2024-11-20",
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
        self.scorer = ImgEditScorer(
            prompts=prompts,
            prompts_path=prompts_path,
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
        edited_images = to_pil_list(images)
        source_images, edit_types = _extract_source_images(metadata, len(edited_images))
        source_images = to_pil_list(source_images)
        prompt_list = list(prompts or [])
        if len(prompt_list) != len(edited_images):
            raise ValueError("Number of prompts must match number of images for imgedit reward.")
        scores, raw_outputs = self.scorer(source_images, edited_images, prompt_list, edit_types)
        return RewardResult(scores=scores, rewards=scores, extra={"imgedit_outputs": raw_outputs})
