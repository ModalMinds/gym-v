from __future__ import annotations

from typing import Any

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.gedit.score import GEditScorer
from flow_grpo.rewards.utils import to_pil_list


def _extract_source_images(metadata, expected: int):
    if metadata is None:
        raise ValueError("gedit reward requires metadata with source images.")
    if isinstance(metadata, dict):
        if "source_images" in metadata:
            source_images = metadata["source_images"]
        elif "ref_images" in metadata:
            source_images = metadata["ref_images"]
        else:
            raise ValueError("metadata must include 'source_images' or 'ref_images' for gedit reward.")
        return source_images
    if isinstance(metadata, list):
        source_images = []
        for item in metadata:
            if not isinstance(item, dict):
                raise ValueError("metadata list entries must be dicts for gedit reward.")
            if "source_image" in item:
                source_images.append(item["source_image"])
            elif "ref_image" in item:
                source_images.append(item["ref_image"])
            else:
                raise ValueError("metadata entries must include 'source_image' or 'ref_image' for gedit reward.")
        if len(source_images) != expected:
            raise ValueError("metadata length must match number of images for gedit reward.")
        return source_images
    raise ValueError("metadata must be a dict or list for gedit reward.")


class GEditReward(BaseReward):
    def __init__(
        self,
        gedit_root: str | None = None,
        backbone: str = "gpt4o",
        task: str = "tie",
        key_path: str | None = None,
        azure_endpoint: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.scorer = GEditScorer(
            gedit_root=gedit_root,
            backbone=backbone,
            task=task,
            key_path=key_path,
            azure_endpoint=azure_endpoint,
        )

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        edited_images = to_pil_list(images)
        source_images = _extract_source_images(metadata, len(edited_images))
        source_images = to_pil_list(source_images)
        prompt_list = list(prompts or [])
        if len(prompt_list) != len(edited_images):
            raise ValueError("Number of prompts must match number of images for gedit reward.")
        score_lists = self.scorer(source_images, edited_images, prompt_list)
        semantics = [scores[0] for scores in score_lists]
        quality = [scores[1] for scores in score_lists]
        overall = [scores[2] for scores in score_lists]
        return RewardResult(
            scores=overall,
            rewards=overall,
            extra={
                "gedit_semantics": semantics,
                "gedit_quality": quality,
                "gedit_overall": overall,
            },
        )
