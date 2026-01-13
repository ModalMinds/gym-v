"""
Reward API.

- Individual reward implementations live in `flow_grpo/rewards/local`.
- `multi_score(...)` builds a callable that computes per-reward scores and a weighted average.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any, Dict, Mapping, MutableMapping

import torch

from flow_grpo.rewards.base import BaseReward, RewardResult


def _reward_values(result: RewardResult) -> list[float]:
    return result.rewards if result.rewards is not None else result.scores


_DTYPE_ALIASES: Dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}

_DEFAULT_REWARD_DEVICES: Dict[str, torch.device] = {
    # Keep behavior consistent: these rewards are CPU by default unless explicitly overridden.
    "ocr": torch.device("cpu"),
    "video_ocr": torch.device("cpu"),
    "geneval": torch.device("cpu"),
    "geneval2": torch.device("cpu"),
    "unifiedreward": torch.device("cpu"),
    "gedit": torch.device("cpu"),
    "imgedit": torch.device("cpu"),
    "rise": torch.device("cpu"),
    "wise": torch.device("cpu"),
}


def _parse_device(value: Any) -> torch.device | None:
    if value is None:
        return None
    if isinstance(value, torch.device):
        return value
    if isinstance(value, str):
        if value.lower() == "auto":
            return None
        return torch.device(value)
    raise TypeError(f"Unsupported device type: {type(value)}")


def _parse_dtype(value: Any) -> torch.dtype | None:
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        key = value.lower()
        if key not in _DTYPE_ALIASES:
            raise ValueError(f"Unknown dtype '{value}'. Supported: {sorted(_DTYPE_ALIASES.keys())}")
        return _DTYPE_ALIASES[key]
    raise TypeError(f"Unsupported dtype type: {type(value)}")


def _build_reward(
    name: str,
    *,
    device: torch.device | None,
    dtype: torch.dtype | None,
    init_kwargs: MutableMapping[str, Any],
) -> BaseReward:
    # Prefer local registry for local rewards.
    from flow_grpo.rewards.local import LOCAL_REWARD_REGISTRY, build_local_reward

    kwargs = dict(init_kwargs)

    if name == "hpsv3":
        if "cfg" in kwargs and "config_path" not in kwargs:
            kwargs["config_path"] = kwargs.pop("cfg")
        if "config" in kwargs and "config_path" not in kwargs:
            kwargs["config_path"] = kwargs.pop("config")
        if "ckpt" in kwargs and "checkpoint_path" not in kwargs:
            kwargs["checkpoint_path"] = kwargs.pop("ckpt")
        if "checkpoint" in kwargs and "checkpoint_path" not in kwargs:
            kwargs["checkpoint_path"] = kwargs.pop("checkpoint")

    if name in {"deqa", "qwenvl", "clipscore", "pickscore", "imagereward", "geneval2"}:
        if "model" in kwargs and "model_name_or_path" not in kwargs:
            kwargs["model_name_or_path"] = kwargs.pop("model")
        if "processor" in kwargs and "processor_name_or_path" not in kwargs:
            kwargs["processor_name_or_path"] = kwargs.pop("processor")
    if device is not None:
        kwargs.setdefault("device", device)
    if dtype is not None:
        kwargs.setdefault("torch_dtype" if name == "deqa" else "dtype", dtype)

    if name in LOCAL_REWARD_REGISTRY:
        if name == "editscore" and "config" not in kwargs:
            raise ValueError("editscore reward requires `config` in reward spec.")
        if name == "deqa":
            if "model_name" in kwargs and "model_name_or_path" not in kwargs:
                kwargs["model_name_or_path"] = kwargs.pop("model_name")
        return build_local_reward(name, **kwargs)

    raise ValueError(f"Unknown reward '{name}'.")


@dataclass(frozen=True)
class _RewardSpec:
    weight: float
    device: torch.device | None
    dtype: torch.dtype | None
    init: Dict[str, Any]


def _parse_spec(value: Any) -> _RewardSpec:
    if isinstance(value, (int, float)):
        return _RewardSpec(weight=float(value), device=None, dtype=None, init={})
    if isinstance(value, Mapping):
        raw: Dict[str, Any] = dict(value)
        weight = float(raw.pop("weight", raw.pop("w", 1.0)))
        device = _parse_device(raw.pop("device", None))
        dtype = _parse_dtype(raw.pop("dtype", None))

        init = raw.pop("init", None)
        if init is None:
            init_kwargs = raw
        else:
            if not isinstance(init, Mapping):
                raise TypeError("Reward spec 'init' must be a mapping.")
            init_kwargs = dict(init)
            if raw:
                # Allow legacy flat keys, but let `init` override them.
                merged = dict(raw)
                merged.update(init_kwargs)
                init_kwargs = merged

        # Support putting device/dtype inside init as well (top-level wins).
        init_device = _parse_device(init_kwargs.pop("device", None))
        init_dtype = _parse_dtype(init_kwargs.pop("dtype", None))
        if device is None:
            device = init_device
        if dtype is None:
            dtype = init_dtype

        return _RewardSpec(weight=weight, device=device, dtype=dtype, init=init_kwargs)
    raise TypeError(f"Unsupported reward spec type: {type(value)}")


@dataclass(frozen=True)
class _WeightedReward:
    name: str
    weight: float
    reward: BaseReward


class MultiScore:
    """Callable that computes multiple rewards and a weighted sum.

    `score_dict` supports:
    - `{"aesthetic": 1.0, "clipscore": 0.5}` (weight only)
    - `{"deqa": {"weight": 1.0, "device": "cuda:0", "model_name_or_path": "..."}}` (flat per-reward init)
    - `{"hpsv3": {"w": 1.0, "cfg": "...", "ckpt": "..."}}` (`w/cfg/ckpt` aliases)
    """

    def __init__(self, device: torch.device | str, score_dict: Mapping[str, Any]) -> None:
        self.device = torch.device(device) if isinstance(device, str) else device
        self.components: list[_WeightedReward] = []
        for name, spec in score_dict.items():
            parsed = _parse_spec(spec)
            reward_device = parsed.device or _DEFAULT_REWARD_DEVICES.get(name) or self.device
            reward = _build_reward(name, device=reward_device, dtype=parsed.dtype, init_kwargs=parsed.init)
            weight = parsed.weight
            self.components.append(_WeightedReward(name=name, weight=weight, reward=reward))

    @staticmethod
    def _is_video_batch(batch) -> bool:
        if isinstance(batch, torch.Tensor):
            return batch.dim() == 5
        if getattr(batch, "ndim", None) == 5:
            return True
        if isinstance(batch, (list, tuple)):
            for item in batch:
                if isinstance(item, (list, tuple)):
                    return True
                if torch.is_tensor(item) and item.dim() == 4:
                    return True
                if getattr(item, "ndim", None) == 4:
                    return True
        return False

    def __call__(self, images, prompts=None, metadata=None, ref_images=None, only_strict: bool = True):
        is_video = self._is_video_batch(images)
        if is_video:
            supported = {"hpsv3", "video_ocr"}
            unsupported = [component.name for component in self.components if component.name not in supported]
            if unsupported:
                raise ValueError(
                    f"Video inputs only supported for {sorted(supported)}; got unsupported rewards {unsupported}."
                )

        # Keep inputs in their original format (tensor / numpy / PIL / list) and let each reward
        # implementation adapt via `rewards/utils.py`. This matches the legacy behavior more closely
        # (e.g. avoids an extra tensor->PIL->tensor quantization hop for CLIP-based rewards).
        images_input = images
        ref_images_input = None if (is_video or ref_images is None) else ref_images
        prompt_list = list(prompts or [])

        total_scores: list[float] = []
        score_details: Dict[str, list[float]] = {}

        for component in self.components:
            name = component.name
            weight = component.weight

            if name == "geneval":
                meta_datas = []
                if isinstance(metadata, dict) and "meta_datas" in metadata:
                    meta_datas = metadata["meta_datas"]
                elif metadata is not None:
                    meta_datas = metadata
                result = component.reward.score(
                    images_input,
                    prompts=prompt_list,
                    metadata={"meta_datas": meta_datas, "only_strict": only_strict},
                )
                scores = list(result.scores)
                rewards = _reward_values(result)
                strict_rewards = result.strict_rewards if result.strict_rewards is not None else rewards
                group_rewards = result.group_rewards or {}
                group_strict_rewards = result.group_strict_rewards or {}

                score_details["accuracy"] = list(rewards)
                score_details["strict_accuracy"] = list(strict_rewards)
                for key, value in group_strict_rewards.items():
                    score_details[f"{key}_strict_accuracy"] = list(value)
                for key, value in group_rewards.items():
                    score_details[f"{key}_accuracy"] = list(value)

            elif name == "image_similarity":
                if ref_images_input is None:
                    raise ValueError("ref_images is required for image_similarity reward.")
                result = component.reward.score(images_input, metadata={"ref_images": ref_images_input})
                scores = list(_reward_values(result))

            else:
                result = component.reward.score(images_input, prompts=prompt_list, metadata=metadata)
                scores = list(_reward_values(result))

            score_details[name] = scores
            weighted_scores = [weight * score for score in scores]
            if not total_scores:
                total_scores = weighted_scores
            else:
                total_scores = [total + weighted for total, weighted in zip(total_scores, weighted_scores)]

        score_details["avg"] = total_scores
        return score_details, {}


def multi_score(device: torch.device | str, score_dict: Mapping[str, Any]) -> MultiScore:
    """Build a `MultiScore` callable from a reward spec mapping."""
    return MultiScore(device=device, score_dict=score_dict)


_LAZY_EXPORTS: Dict[str, str] = {
    "QwenVLReward": "flow_grpo.rewards.local.qwenvl.reward:QwenVLReward",
    "OCRReward": "flow_grpo.rewards.local.ocr.reward:OCRReward",
    "VideoOCRReward": "flow_grpo.rewards.local.ocr.reward:VideoOCRReward",
    "UnifiedRewardSGLang": "flow_grpo.rewards.local.unifiedreward.reward:UnifiedRewardSGLang",
    "Geneval2Reward": "flow_grpo.rewards.local.geneval2.reward:Geneval2Reward",
    "GEditReward": "flow_grpo.rewards.local.gedit.reward:GEditReward",
    "ImgEditReward": "flow_grpo.rewards.local.imgedit.reward:ImgEditReward",
    "RiseReward": "flow_grpo.rewards.local.rise.reward:RiseReward",
    "WiseReward": "flow_grpo.rewards.local.wise.reward:WiseReward",
}


def _load_lazy_export(value: str):
    module_path, sep, attr = value.partition(":")
    if not sep:
        raise ValueError(f"Invalid export import string '{value}', expected 'module.path:AttrName'.")
    module = import_module(module_path)
    export = getattr(module, attr)
    return export


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        export = _load_lazy_export(_LAZY_EXPORTS[name])
        globals()[name] = export
        return export
    raise AttributeError(name)


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS.keys()))


__all__ = [
    "MultiScore",
    "multi_score",
]
