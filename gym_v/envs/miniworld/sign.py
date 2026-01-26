"""MiniWorld Sign environment wrapper."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldSignEnv(MiniWorldBaseEnv):
    """Read a sign and navigate to the indicated location.

    The agent must read text displayed on a sign that indicates where the
    goal is located, then navigate to that location. This tests visual
    understanding of text and following directional instructions.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-Sign-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Read the sign to learn where the goal is located, then navigate "
            "to that location. First, look for and read the sign's text to "
            "understand the directions. Then follow those directions to reach "
            "the goal."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
