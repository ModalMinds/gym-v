"""MiniWorld Hallway environment wrapper."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldHallwayEnv(MiniWorldBaseEnv):
    """Navigate to the red box at the end of a hallway.

    The agent starts in a long hallway and must navigate forward to reach
    a red box placed at the end. This is a simple navigation task that tests
    basic forward movement and orientation.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-Hallway-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the hallway to reach the red box at the end. "
            "Turn left or right to adjust your direction, and move forward "
            "to progress down the hallway."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
