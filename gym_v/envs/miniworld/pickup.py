"""MiniWorld PickupObjects environment wrapper."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldPickupObjectsEnv(MiniWorldBaseEnv):
    """Navigate and pick up boxes of the target color.

    The agent must navigate through the environment to locate and collect
    boxes that match the target color. This combines navigation with object
    manipulation and requires identifying the correct objects.

    Available actions: turn_left, turn_right, move_forward, move_back, pickup
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-PickupObjects-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate the environment to find and pick up boxes of the "
            "target color. Use turns to look around, move forward or back "
            "to navigate, and use pickup when standing next to a target box. "
            "Identify the correct color before picking up objects."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward", "move_back", "pickup"]
