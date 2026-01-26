"""MiniWorld multi-room environment wrappers."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldFourRoomsEnv(MiniWorldBaseEnv):
    """Navigate through four connected rooms to reach the goal.

    The agent starts in one of four interconnected rooms and must navigate
    through doorways to explore the rooms and find the goal. This tests
    multi-room navigation and spatial memory.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-FourRooms-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the four connected rooms to find and reach "
            "the goal. Explore rooms by moving through doorways and use "
            "turns to orient yourself in each space."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldThreeRoomsEnv(MiniWorldBaseEnv):
    """Navigate through three connected rooms to reach the goal.

    The agent must explore three interconnected rooms to locate the goal.
    The layout requires strategic exploration to efficiently find the
    target location.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-ThreeRooms-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate through the three connected rooms to find and reach "
            "the goal. Move through doorways to explore each room and "
            "locate the target."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldRoomObjectsEnv(MiniWorldBaseEnv):
    """Navigate to the goal in a room with objects.

    The agent must navigate to the goal in a room containing various
    objects. The objects act as obstacles that must be navigated around,
    testing path planning in cluttered environments.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-RoomObjects-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate to the goal while avoiding objects in the room. "
            "The room contains various objects that block direct paths, "
            "requiring you to navigate around them to reach the goal."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
