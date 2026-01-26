"""MiniWorld PutNext environment wrapper."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldPutNextEnv(MiniWorldBaseEnv):
    """Pick up a box and place it next to the target box.

    The agent must locate a movable box, pick it up, navigate to the target
    box, and place the carried box next to it. This requires sequential
    manipulation, navigation, and spatial reasoning.

    Available actions: turn_left, turn_right, move_forward, move_back, pickup, drop, toggle, done
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-PutNext-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Pick up a box and place it next to the target box. First, "
            "navigate to a movable box and use pickup. Then navigate to "
            "the target box and use drop to place your box next to it. "
            "Use done when the task is complete."
        )

    def get_available_actions(self) -> list[str]:
        return [
            "turn_left",
            "turn_right",
            "move_forward",
            "move_back",
            "pickup",
            "drop",
            "toggle",
            "done",
        ]
