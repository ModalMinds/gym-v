"""
Registry of local reward implementations.

Local rewards can have heavy/optional dependencies (e.g. `transformers`, `ImageReward`, `hpsv3`).
Keep this module lightweight by registering import strings and importing on-demand.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Callable, Dict, Union

from flow_grpo.rewards.base import BaseReward

RewardFactory = Union[type[BaseReward], Callable[..., BaseReward]]
RewardRegistryValue = Union[str, RewardFactory]

LOCAL_REWARD_REGISTRY: Dict[str, RewardRegistryValue] = {
    "aesthetic": "flow_grpo.rewards.local.aesthetic:AestheticReward",
    "clipscore": "flow_grpo.rewards.local.clip:ClipScoreReward",
    "image_similarity": "flow_grpo.rewards.local.clip:ImageSimilarityReward",
    "imagereward": "flow_grpo.rewards.local.imagereward:ImageRewardReward",
    "pickscore": "flow_grpo.rewards.local.pickscore:PickScoreReward",
    "jpeg_incompressibility": "flow_grpo.rewards.local.jpeg:JPEGIncompressibilityReward",
    "jpeg_compressibility": "flow_grpo.rewards.local.jpeg:JPEGCompressibilityReward",
    "hpsv3": "flow_grpo.rewards.local.hpsv3:HPSv3Reward",
    "geneval": "flow_grpo.rewards.local.geneval.geneval_reward:GenevalReward",
    "deqa": "flow_grpo.rewards.local.deqa.deqa_reward:DeqaReward",
    "editscore": "flow_grpo.rewards.local.editscore.editscore_reward:EditScoreReward",
}

_LAZY_EXPORTS: Dict[str, str] = {
    "AestheticReward": "flow_grpo.rewards.local.aesthetic:AestheticReward",
    "ClipScoreReward": "flow_grpo.rewards.local.clip:ClipScoreReward",
    "ImageSimilarityReward": "flow_grpo.rewards.local.clip:ImageSimilarityReward",
    "ImageRewardReward": "flow_grpo.rewards.local.imagereward:ImageRewardReward",
    "PickScoreReward": "flow_grpo.rewards.local.pickscore:PickScoreReward",
    "JPEGIncompressibilityReward": "flow_grpo.rewards.local.jpeg:JPEGIncompressibilityReward",
    "JPEGCompressibilityReward": "flow_grpo.rewards.local.jpeg:JPEGCompressibilityReward",
    "HPSv3Reward": "flow_grpo.rewards.local.hpsv3:HPSv3Reward",
    "GenevalReward": "flow_grpo.rewards.local.geneval.geneval_reward:GenevalReward",
    "DeqaReward": "flow_grpo.rewards.local.deqa.deqa_reward:DeqaReward",
    "EditScoreReward": "flow_grpo.rewards.local.editscore.editscore_reward:EditScoreReward",
}


def _load_reward_factory(value: RewardRegistryValue) -> RewardFactory:
    if not isinstance(value, str):
        return value
    module_path, sep, attr = value.partition(":")
    if not sep:
        raise ValueError(f"Invalid reward import string '{value}', expected 'module.path:AttrName'.")
    module = import_module(module_path)
    factory = getattr(module, attr)
    return factory


def build_local_reward(name: str, **kwargs: Any) -> BaseReward:
    if name not in LOCAL_REWARD_REGISTRY:
        raise ValueError(f"Unknown reward '{name}'. Available: {sorted(LOCAL_REWARD_REGISTRY.keys())}")
    factory = _load_reward_factory(LOCAL_REWARD_REGISTRY[name])
    return factory(**kwargs)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        factory = _load_reward_factory(_LAZY_EXPORTS[name])
        globals()[name] = factory
        return factory
    raise AttributeError(name)


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS.keys()))


__all__ = [
    "LOCAL_REWARD_REGISTRY",
    "build_local_reward",
    *_LAZY_EXPORTS.keys(),
]
