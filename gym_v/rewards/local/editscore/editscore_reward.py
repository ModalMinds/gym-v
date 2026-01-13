from __future__ import annotations

from typing import Any, Dict, List

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.utils import to_pil_list


class EditScoreReward(BaseReward):
    """
    Local EditScore wrapper. Expects the `editscore` package to be installed.

    Args:
        config: Dict matching EditScore init kwargs (backbone, model_name_or_path, score_range, temperature,
                tensor_parallel_size, max_model_len, max_num_seqs, max_num_batched_tokens,
                num_pass, lora_path, seed, ...)
    """

    def __init__(self, config: Dict[str, Any], device: torch.device | str = "cuda", **kwargs: Any) -> None:
        super().__init__(device=device, **kwargs)

        from flow_grpo.rewards.local.editscore.editscore import EditScore

        self.scorer = EditScore(**config)

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        # images: list of output images; metadata must include input_images (list[list[Image]]) and per-sample dicts
        if metadata is None or "input_images" not in metadata:
            raise ValueError("metadata must include 'input_images' for EditScoreReward.")
        input_images = metadata["input_images"]
        meta_list: List[Dict[str, Any]] = metadata.get("meta_datas", [])

        output_images = to_pil_list(images)
        if len(output_images) != len(input_images):
            raise ValueError("input_images and output images batch size must match.")

        # Ensure nested list of PIL images for inputs
        input_batches: List[List[Any]] = []
        for imgs in input_images:
            input_batches.append(to_pil_list(imgs))

        # Instructions per sample
        instructions = []
        for idx in range(len(output_images)):
            meta = meta_list[idx] if idx < len(meta_list) else {}
            instructions.append(meta.get("instruction", meta.get("prompt", "")))

        image_prompts = []
        for inp, out in zip(input_batches, output_images):
            image_prompts.append(inp + [out])

        results = self.scorer.batch_evaluate(image_prompts, instructions)

        rewards = []
        scores = []
        reasoning_list = []
        group_rewards: Dict[str, List[float]] = {}
        group_strict_rewards: Dict[str, List[float]] = {}
        for idx, result in enumerate(results):
            reward = result.get("O_score", 0.0) / 10.0
            rewards.append(reward)
            scores.append(1.0 if reward >= 0.5 else 0.0)
            reasoning = (
                f"SC_score: {result.get('SC_score')}\n"
                f"SC_score_reasoning: {result.get('SC_score_reasoning')}\n"
                f"PQ_score: {result.get('PQ_score')}\n"
                f"PQ_score_reasoning: {result.get('PQ_score_reasoning')}\n"
                f"SC_raw_output: {result.get('SC_raw_output')}\n"
                f"PQ_raw_output: {result.get('PQ_raw_output')}\n"
            )
            reasoning_list.append(reasoning)
            tag = meta_list[idx].get("tag", "editscore") if idx < len(meta_list) else "editscore"
            group_rewards.setdefault(tag, []).append(reward)
            group_strict_rewards.setdefault(tag, []).append(reward)

        return RewardResult(
            scores=scores,
            rewards=rewards,
            reasoning=reasoning_list,
            strict_rewards=rewards,
            group_rewards=group_rewards,
            group_strict_rewards=group_strict_rewards,
        )
