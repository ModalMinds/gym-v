"""
Shared abstractions for reward implementations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


class BaseReward(ABC):
    """Base class for local reward implementations."""

    def __init__(self, device: torch.device | str | None = None, **_: Any) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    @abstractmethod
    def __call__(self, images, prompts=None, metadata=None) -> Any:
        """Compute reward for a batch of images."""
