from __future__ import annotations

from typing import Any

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.local.wise.score import WiseScorer
from flow_grpo.rewards.utils import to_pil_list


def _extract_explanations(metadata, expected: int) -> list[str]:
    if metadata is None:
        raise ValueError("wise reward requires metadata with explanations.")
    if isinstance(metadata, dict):
        if "explanations" not in metadata:
            raise ValueError("metadata must include 'explanations' for wise reward.")
        explanations = metadata["explanations"]
    elif isinstance(metadata, list):
        explanations = []
        for item in metadata:
            if not isinstance(item, dict):
                raise ValueError("metadata list entries must be dicts for wise reward.")
            if "explanation" not in item:
                raise ValueError("metadata entries must include 'explanation' for wise reward.")
            explanations.append(item["explanation"])
    else:
        raise ValueError("metadata must be a dict or list for wise reward.")
    if len(explanations) != expected:
        raise ValueError("metadata length must match number of images for wise reward.")
    return explanations


class WiseReward(BaseReward):
    def __init__(
        self,
        model: str = "gpt-4o-2024-11-20",
        azure_endpoint: str | None = None,
        api_version: str | None = "2024-03-01-preview",
        api_key: str | None = None,
        base_url: str | None = None,
        weights: tuple[float, float, float] = (0.7, 0.2, 0.1),
        max_concurrency: int | None = None,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        backoff_jitter: float = 0.2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.scorer = WiseScorer(
            model=model,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
            api_key=api_key,
            base_url=base_url,
            weights=weights,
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
            raise ValueError("Number of prompts must match number of images for wise reward.")
        explanations = _extract_explanations(metadata, len(pil_images))
        scores, components, outputs = self.scorer(pil_images, prompt_list, explanations)
        return RewardResult(
            scores=scores,
            rewards=scores,
            extra={"wise_components": components, "wise_outputs": outputs},
        )
