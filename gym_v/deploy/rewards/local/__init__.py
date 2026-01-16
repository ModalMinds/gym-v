"""
Registry of local reward implementations.

Local rewards can have heavy/optional dependencies (e.g. `transformers`, `ImageReward`, `hpsv3`).
Keep this module lightweight by registering import strings and importing on-demand.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Callable, Dict, Union

from gym_v.deploy.rewards.base import BaseReward

RewardFactory = Union[type[BaseReward], Callable[..., BaseReward]]
RewardRegistryValue = Union[str, RewardFactory]

LOCAL_REWARD_REGISTRY: Dict[str, RewardRegistryValue] = {
    "geneval": "gym_v.deploy.rewards.local.geneval.geneval_reward:GenevalReward",
}

_LAZY_EXPORTS: Dict[str, str] = {
    "GenevalReward": "gym_v.deploy.rewards.local.geneval.geneval_reward:GenevalReward",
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
