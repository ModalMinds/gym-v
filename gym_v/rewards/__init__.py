"""
Reward API.

- Individual reward implementations live in `gym_v/rewards`.
- `multi_score(...)` builds a callable that computes per-reward scores and a weighted average.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import torch

from gym_v.rewards.base import BaseReward, RewardResult

RewardFactory = type[BaseReward] | Callable[..., BaseReward]
RewardRegistryValue = str | RewardFactory

LOCAL_REWARD_REGISTRY: dict[str, RewardRegistryValue] = {
    "geneval": "gym_v.rewards.geneval.geneval_reward:GenevalReward",
}


_LAZY_EXPORTS: dict[str, str] = {
    "GenevalReward": "gym_v.rewards.geneval.geneval_reward:GenevalReward",
}


def _load_lazy_export(value: str):
    module_path, sep, attr = value.partition(":")
    if not sep:
        raise ValueError(
            f"Invalid export import string '{value}', expected 'module.path:AttrName'."
        )
    module = import_module(module_path)
    export = getattr(module, attr)
    return export


def _load_reward_factory(value: RewardRegistryValue) -> RewardFactory:
    if not isinstance(value, str):
        return value
    module_path, sep, attr = value.partition(":")
    if not sep:
        raise ValueError(
            f"Invalid reward import string '{value}', expected 'module.path:AttrName'."
        )
    module = import_module(module_path)
    factory = getattr(module, attr)
    return factory


def build_local_reward(name: str, **kwargs: Any) -> BaseReward:
    if name not in LOCAL_REWARD_REGISTRY:
        raise ValueError(
            f"Unknown reward '{name}'. Available: {sorted(LOCAL_REWARD_REGISTRY.keys())}"
        )
    factory = _load_reward_factory(LOCAL_REWARD_REGISTRY[name])
    return factory(**kwargs)


def _reward_values(result: RewardResult) -> list[float]:
    return result.rewards if result.rewards is not None else result.scores


_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}

_DEFAULT_REWARD_DEVICES: dict[str, torch.device] = {
    "geneval": torch.device("cpu"),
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
            raise ValueError(
                f"Unknown dtype '{value}'. Supported: {sorted(_DTYPE_ALIASES.keys())}"
            )
        return _DTYPE_ALIASES[key]
    raise TypeError(f"Unsupported dtype type: {type(value)}")


def _build_reward(
    name: str,
    *,
    device: torch.device | None,
    dtype: torch.dtype | None,
    init_kwargs: MutableMapping[str, Any],
) -> BaseReward:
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
    init: dict[str, Any]


def _parse_spec(value: Any) -> _RewardSpec:
    if isinstance(value, int | float):
        return _RewardSpec(weight=float(value), device=None, dtype=None, init={})
    if isinstance(value, Mapping):
        raw: dict[str, Any] = dict(value)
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
    - `{"geneval": 1.0}` (weight only)
    - `{"geneval": {"weight": 1.0, "device": "cuda:0"}}` (per-reward init)
    """

    def __init__(
        self, device: torch.device | str, score_dict: Mapping[str, Any]
    ) -> None:
        self.device = torch.device(device) if isinstance(device, str) else device
        self.components: list[_WeightedReward] = []
        for name, spec in score_dict.items():
            parsed = _parse_spec(spec)
            reward_device = (
                parsed.device or _DEFAULT_REWARD_DEVICES.get(name) or self.device
            )
            reward = _build_reward(
                name, device=reward_device, dtype=parsed.dtype, init_kwargs=parsed.init
            )
            weight = parsed.weight
            self.components.append(
                _WeightedReward(name=name, weight=weight, reward=reward)
            )

    @staticmethod
    def _is_video_batch(batch) -> bool:
        if isinstance(batch, torch.Tensor):
            return batch.dim() == 5
        if getattr(batch, "ndim", None) == 5:
            return True
        if isinstance(batch, list | tuple):
            for item in batch:
                if isinstance(item, list | tuple):
                    return True
                if torch.is_tensor(item) and item.dim() == 4:
                    return True
                if getattr(item, "ndim", None) == 4:
                    return True
        return False

    def __call__(self, images, prompts=None, metadata=None):
        is_video = self._is_video_batch(images)
        if is_video:
            raise ValueError("GenEval reward does not support video inputs.")

        # Keep inputs in their original format (tensor / numpy / PIL / list) and let each reward
        # implementation adapt via `rewards/utils.py`. This matches the legacy behavior more closely
        # (e.g. avoids an extra tensor->PIL->tensor quantization hop for CLIP-based rewards).
        images_input = images
        prompt_list = list(prompts or [])

        only_strict = True
        ref_images_input = None
        meta_datas = []
        metadata_dict: dict[str, Any] | None = None
        if isinstance(metadata, Mapping):
            metadata_dict = dict(metadata)
            if "only_strict" in metadata_dict:
                only_strict = bool(metadata_dict.get("only_strict"))
            ref_images_input = metadata_dict.get("ref_images")
            if "meta_datas" in metadata_dict:
                meta_datas = metadata_dict["meta_datas"]
            elif "metadatas" in metadata_dict:
                meta_datas = metadata_dict["metadatas"]
        elif metadata is not None:
            meta_datas = metadata

        total_scores: list[float] = []
        score_details: dict[str, Any] = {}

        for component in self.components:
            name = component.name
            weight = component.weight

            if name == "geneval":
                geneval_metadata: dict[str, Any]
                if metadata_dict is None:
                    geneval_metadata = {
                        "meta_datas": meta_datas,
                        "only_strict": only_strict,
                    }
                else:
                    geneval_metadata = dict(metadata_dict)
                    geneval_metadata["meta_datas"] = meta_datas
                    geneval_metadata["only_strict"] = only_strict
                result = component.reward.score(
                    images_input,
                    prompts=prompt_list,
                    metadata=geneval_metadata,
                )
                scores = list(result.scores)
                rewards = _reward_values(result)
                strict_rewards = (
                    result.strict_rewards
                    if result.strict_rewards is not None
                    else rewards
                )
                group_rewards = result.group_rewards or {}
                group_strict_rewards = result.group_strict_rewards or {}

                score_details["scores"] = list(result.scores)
                score_details["rewards"] = list(rewards)
                score_details["strict_rewards"] = list(strict_rewards)
                score_details["group_rewards"] = group_rewards
                score_details["group_strict_rewards"] = group_strict_rewards

                score_details["accuracy"] = list(rewards)
                score_details["strict_accuracy"] = list(strict_rewards)
                for key, value in group_strict_rewards.items():
                    score_details[f"{key}_strict_accuracy"] = list(value)
                for key, value in group_rewards.items():
                    score_details[f"{key}_accuracy"] = list(value)

            elif name == "image_similarity":
                if ref_images_input is None:
                    raise ValueError(
                        "ref_images is required for image_similarity reward."
                    )
                image_metadata: dict[str, Any]
                if metadata_dict is None:
                    image_metadata = {"ref_images": ref_images_input}
                else:
                    image_metadata = dict(metadata_dict)
                    image_metadata["ref_images"] = ref_images_input
                result = component.reward.score(images_input, metadata=image_metadata)
                scores = list(_reward_values(result))

            else:
                forward_metadata = (
                    metadata_dict if metadata_dict is not None else metadata
                )
                result = component.reward.score(
                    images_input, prompts=prompt_list, metadata=forward_metadata
                )
                scores = list(_reward_values(result))

            score_details[name] = scores
            weighted_scores = [weight * score for score in scores]
            if not total_scores:
                total_scores = weighted_scores
            else:
                total_scores = [
                    total + weighted
                    for total, weighted in zip(
                        total_scores, weighted_scores, strict=False
                    )
                ]

        score_details["avg"] = total_scores
        return score_details, {}


def multi_score(
    device: torch.device | str, score_dict: Mapping[str, Any]
) -> MultiScore:
    """Build a `MultiScore` callable from a reward spec mapping."""
    return MultiScore(device=device, score_dict=score_dict)


_LAZY_EXPORTS: dict[str, str] = {
    "GenevalReward": "gym_v.rewards.geneval.geneval_reward:GenevalReward",
}


def _load_lazy_export(value: str):
    module_path, sep, attr = value.partition(":")
    if not sep:
        raise ValueError(
            f"Invalid export import string '{value}', expected 'module.path:AttrName'."
        )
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
    "LOCAL_REWARD_REGISTRY",
    "build_local_reward",
    *_LAZY_EXPORTS.keys(),
]
