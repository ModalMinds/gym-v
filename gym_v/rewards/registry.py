from __future__ import annotations

from collections.abc import Callable
from typing import Any

RewardFactory = type | Callable[..., Any]

REWARD_REGISTRY: dict[str, RewardFactory] = {}


def register_reward(name: str):
    def decorator(factory: RewardFactory):
        REWARD_REGISTRY[name] = factory
        return factory

    return decorator
