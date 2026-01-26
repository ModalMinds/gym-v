"""MiniWorld YMaze environment wrappers."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldYMazeEnv(MiniWorldBaseEnv):
    """Navigate through a Y-shaped maze to reach the goal.

    The agent starts at the bottom of a Y-shaped maze and must navigate
    to a three-way junction, then choose one of the branches to find the
    goal. This tests decision-making at multi-way intersections.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-YMaze-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the Y-shaped maze to find the goal. Move "
            "forward to the three-way junction, then choose a branch to "
            "explore and find the goal location."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldYMazeLeftEnv(MiniWorldBaseEnv):
    """Navigate through a Y-shaped maze with the goal on the left.

    A variant of the Y-maze where the goal is always located on the left
    branch. The agent must learn to consistently choose the left path at
    the three-way junction.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-YMazeLeft-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the Y-shaped maze to reach the goal on the "
            "left branch. Move forward to the three-way junction, turn "
            "left, and continue forward to reach the goal."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldYMazeRightEnv(MiniWorldBaseEnv):
    """Navigate through a Y-shaped maze with the goal on the right.

    A variant of the Y-maze where the goal is always located on the right
    branch. The agent must learn to consistently choose the right path at
    the three-way junction.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-YMazeRight-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the Y-shaped maze to reach the goal on the "
            "right branch. Move forward to the three-way junction, turn "
            "right, and continue forward to reach the goal."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
