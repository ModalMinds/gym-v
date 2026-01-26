"""MiniWorld Maze environment wrappers."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldMazeEnv(MiniWorldBaseEnv):
    """Navigate through a maze to reach the goal.

    The agent must explore a procedurally generated maze and find the goal
    location. The maze requires spatial reasoning and memory to navigate
    efficiently.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-Maze-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the maze to find and reach the goal. "
            "Use turns to explore corridors and move forward to progress "
            "through the maze. Remember paths you've taken to avoid "
            "getting lost."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldMazeS2Env(MiniWorldBaseEnv):
    """Navigate through a 2x2 maze to reach the goal.

    A smaller 2x2 variant of the maze environment. The compact size makes
    exploration faster while still requiring basic navigation skills.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-MazeS2-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the 2x2 maze to find and reach the goal. "
            "This smaller maze requires basic navigation and exploration "
            "to locate the goal position."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldMazeS3Env(MiniWorldBaseEnv):
    """Navigate through a 3x3 maze to reach the goal.

    A medium-sized 3x3 variant of the maze environment. The increased
    complexity requires more careful exploration and path planning.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-MazeS3-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the 3x3 maze to find and reach the goal. "
            "This larger maze requires systematic exploration and good "
            "spatial memory to navigate efficiently."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldMazeS3FastEnv(MiniWorldBaseEnv):
    """Navigate through a 3x3 maze with faster movement.

    A 3x3 maze variant with increased movement speed. The faster pace
    requires quicker decision-making and adaptation.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-MazeS3Fast-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the 3x3 maze to find and reach the goal. "
            "Movement is faster in this variant, requiring quick decisions "
            "and responsive navigation."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
