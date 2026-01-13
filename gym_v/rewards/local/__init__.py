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
    "aesthetic": "flow_grpo.rewards.local.aesthetic.reward:AestheticReward",
    "clipscore": "flow_grpo.rewards.local.clip.reward:ClipScoreReward",
    "image_similarity": "flow_grpo.rewards.local.clip.reward:ImageSimilarityReward",
    "imagereward": "flow_grpo.rewards.local.imagereward.reward:ImageRewardReward",
    "pickscore": "flow_grpo.rewards.local.pickscore.reward:PickScoreReward",
    "jpeg_incompressibility": "flow_grpo.rewards.local.jpeg.reward:JPEGIncompressibilityReward",
    "jpeg_compressibility": "flow_grpo.rewards.local.jpeg.reward:JPEGCompressibilityReward",
    "hpsv3": "flow_grpo.rewards.local.hpsv3.reward:HPSv3Reward",
    "geneval": "flow_grpo.rewards.local.geneval.geneval_reward:GenevalReward",
    "geneval2": "flow_grpo.rewards.local.geneval2.reward:Geneval2Reward",
    "deqa": "flow_grpo.rewards.local.deqa.deqa_reward:DeqaReward",
    "qwenvl": "flow_grpo.rewards.local.qwenvl.reward:QwenVLReward",
    "ocr": "flow_grpo.rewards.local.ocr.reward:OCRReward",
    "video_ocr": "flow_grpo.rewards.local.ocr.reward:VideoOCRReward",
    "unifiedreward": "flow_grpo.rewards.local.unifiedreward.reward:UnifiedRewardSGLang",
    "gedit": "flow_grpo.rewards.local.gedit.reward:GEditReward",
    "imgedit": "flow_grpo.rewards.local.imgedit.reward:ImgEditReward",
    "rise": "flow_grpo.rewards.local.rise.reward:RiseReward",
    "wise": "flow_grpo.rewards.local.wise.reward:WiseReward",
    "editscore": "flow_grpo.rewards.local.editscore.editscore_reward:EditScoreReward",
}

_LAZY_EXPORTS: Dict[str, str] = {
    "AestheticReward": "flow_grpo.rewards.local.aesthetic.reward:AestheticReward",
    "ClipScoreReward": "flow_grpo.rewards.local.clip.reward:ClipScoreReward",
    "ImageSimilarityReward": "flow_grpo.rewards.local.clip.reward:ImageSimilarityReward",
    "ImageRewardReward": "flow_grpo.rewards.local.imagereward.reward:ImageRewardReward",
    "PickScoreReward": "flow_grpo.rewards.local.pickscore.reward:PickScoreReward",
    "JPEGIncompressibilityReward": "flow_grpo.rewards.local.jpeg.reward:JPEGIncompressibilityReward",
    "JPEGCompressibilityReward": "flow_grpo.rewards.local.jpeg.reward:JPEGCompressibilityReward",
    "HPSv3Reward": "flow_grpo.rewards.local.hpsv3.reward:HPSv3Reward",
    "GenevalReward": "flow_grpo.rewards.local.geneval.geneval_reward:GenevalReward",
    "Geneval2Reward": "flow_grpo.rewards.local.geneval2.reward:Geneval2Reward",
    "DeqaReward": "flow_grpo.rewards.local.deqa.deqa_reward:DeqaReward",
    "QwenVLReward": "flow_grpo.rewards.local.qwenvl.reward:QwenVLReward",
    "OCRReward": "flow_grpo.rewards.local.ocr.reward:OCRReward",
    "VideoOCRReward": "flow_grpo.rewards.local.ocr.reward:VideoOCRReward",
    "UnifiedRewardSGLang": "flow_grpo.rewards.local.unifiedreward.reward:UnifiedRewardSGLang",
    "GEditReward": "flow_grpo.rewards.local.gedit.reward:GEditReward",
    "ImgEditReward": "flow_grpo.rewards.local.imgedit.reward:ImgEditReward",
    "RiseReward": "flow_grpo.rewards.local.rise.reward:RiseReward",
    "WiseReward": "flow_grpo.rewards.local.wise.reward:WiseReward",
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
