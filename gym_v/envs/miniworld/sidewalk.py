"""MiniWorld Sidewalk environment wrapper."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldSidewalkEnv(MiniWorldBaseEnv):
    """Navigate along a sidewalk while avoiding obstacles.

    The agent must follow a sidewalk path to reach the goal while avoiding
    obstacles placed along the route. This tests path following and obstacle
    avoidance in a constrained navigation scenario.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-Sidewalk-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate along the sidewalk to reach the goal while avoiding "
            "obstacles. Stay on the sidewalk path and maneuver around any "
            "obstacles blocking your way. Use turns to adjust direction and "
            "move forward to progress."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
