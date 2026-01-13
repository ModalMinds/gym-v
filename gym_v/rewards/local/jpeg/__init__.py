"""
JPEG local reward wrapper.
"""

from flow_grpo.rewards.local.jpeg.reward import (
    JPEGCompressibilityReward,
    JPEGIncompressibilityReward,
    _JPEGBaseReward,
)

__all__ = ["JPEGCompressibilityReward", "JPEGIncompressibilityReward"]
