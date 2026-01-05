from __future__ import annotations

from typing import Any, List

import numpy as np
import torch
from PIL import Image

from flow_grpo.rewards.base import BaseReward, RewardResult
from flow_grpo.rewards.utils import to_nchw_uint8_tensor


def _frames_from_sample(sample) -> List[Image.Image]:
    if isinstance(sample, Image.Image):
        return [sample.convert("RGB")]
    if torch.is_tensor(sample) or isinstance(sample, np.ndarray):
        tensor = to_nchw_uint8_tensor(sample, device="cpu")
        return [
            Image.fromarray(tensor[i].permute(1, 2, 0).contiguous().numpy()).convert("RGB")
            for i in range(tensor.shape[0])
        ]
    if isinstance(sample, (list, tuple)):
        frames: List[Image.Image] = []
        for element in sample:
            frames.extend(_frames_from_sample(element))
        return frames
    raise TypeError(f"Unsupported image type: {type(sample)}")


class HPSv3Reward(BaseReward):
    def __init__(self, device: str | torch.device = "cuda", config_path=None, checkpoint_path=None, **kwargs: Any) -> None:
        super().__init__(device=device, **kwargs)
        from hpsv3 import HPSv3RewardInferencer

        self.inferencer = HPSv3RewardInferencer(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            device=str(self.device),
        )

    def _prepare_samples(self, images, expected: int):
        if isinstance(images, (list, tuple)):
            samples = list(images)
        elif isinstance(images, (torch.Tensor, np.ndarray)):
            samples = list(images)
            if len(samples) != expected:
                samples = [images]
        else:
            samples = [images]
        if len(samples) != expected:
            raise ValueError("Number of image samples does not match number of prompts.")
        frame_batches = []
        for sample in samples:
            frames = _frames_from_sample(sample)
            if not frames:
                raise ValueError("Each sample must contain at least one frame.")
            frame_batches.append(frames)
        return frame_batches

    def score(self, images, prompts=None, metadata=None) -> RewardResult:
        prompts = [prompt if isinstance(prompt, str) else str(prompt) for prompt in (prompts or [])]
        frame_batches = self._prepare_samples(images, len(prompts))

        flat_frames = []
        flat_prompts = []
        counts = []
        for frames, prompt in zip(frame_batches, prompts):
            counts.append(len(frames))
            flat_frames.extend(frames)
            flat_prompts.extend([prompt] * len(frames))

        if not flat_frames:
            zeros = [0.0 for _ in prompts]
            return RewardResult(scores=zeros, rewards=zeros, extra={"hpsv3_frame_scores": []})

        frame_rewards = self.inferencer.reward(flat_prompts, image_paths=flat_frames)
        if isinstance(frame_rewards, torch.Tensor):
            tensor_scores = frame_rewards.detach().cpu()
            if tensor_scores.ndim == 0:
                frame_scores = [tensor_scores.item()]
            elif tensor_scores.ndim == 1:
                frame_scores = tensor_scores.tolist()
            else:
                frame_scores = tensor_scores[:, 0].tolist()
        else:
            frame_scores = []
            for score in frame_rewards:
                if isinstance(score, torch.Tensor):
                    value = score.detach().cpu().flatten()
                    frame_scores.append(float(value[0].item()))
                elif isinstance(score, np.ndarray):
                    flat = score.ravel()
                    frame_scores.append(float(flat[0]))
                elif isinstance(score, (list, tuple)):
                    frame_scores.append(float(score[0]))
                else:
                    frame_scores.append(float(score))

        aggregated_scores = []
        idx = 0
        for count in counts:
            if count == 0:
                aggregated_scores.append(0.0)
                continue
            sample_scores = frame_scores[idx : idx + count]
            idx += count
            aggregated_scores.append(sum(sample_scores) / len(sample_scores))

        return RewardResult(
            scores=aggregated_scores,
            rewards=aggregated_scores,
            extra={"hpsv3_frame_scores": frame_scores},
        )
