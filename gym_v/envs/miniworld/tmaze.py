"""MiniWorld TMaze environment wrappers."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldTMazeEnv(MiniWorldBaseEnv):
    """Navigate through a T-shaped maze to reach the goal.

    The agent starts at the bottom of a T-shaped maze and must navigate
    forward to the intersection, then turn left or right to find the goal.
    This tests basic decision-making at maze junctions.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-TMaze-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the T-shaped maze to find the goal. Move "
            "forward to the T-junction, then decide whether to turn left "
            "or right to find and reach the goal location."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldTMazeLeftEnv(MiniWorldBaseEnv):
    """Navigate through a T-shaped maze with the goal on the left.

    A variant of the T-maze where the goal is always located on the left
    branch. The agent must learn to consistently choose the left path at
    the junction.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-TMazeLeft-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the T-shaped maze to reach the goal on the "
            "left branch. Move forward to the junction, then turn left and "
            "continue forward to reach the goal."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldTMazeRightEnv(MiniWorldBaseEnv):
    """Navigate through a T-shaped maze with the goal on the right.

    A variant of the T-maze where the goal is always located on the right
    branch. The agent must learn to consistently choose the right path at
    the junction.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-TMazeRight-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the T-shaped maze to reach the goal on the "
            "right branch. Move forward to the junction, then turn right "
            "and continue forward to reach the goal."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
