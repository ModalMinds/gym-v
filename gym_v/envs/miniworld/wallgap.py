"""MiniWorld WallGap environment wrapper."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldWallGapEnv(MiniWorldBaseEnv):
    """Find and navigate through a gap in a wall.

    The agent starts on one side of a wall with a gap and must locate the
    opening, then navigate through it to reach the goal on the other side.
    This tests exploration and precision navigation through narrow passages.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-WallGap-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Find the gap in the wall and navigate through it to reach the "
            "goal. Explore along the wall to locate the opening, then "
            "carefully navigate through the gap to the other side."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
