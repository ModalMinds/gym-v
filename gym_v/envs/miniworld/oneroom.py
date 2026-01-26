"""MiniWorld OneRoom environment wrappers."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldOneRoomEnv(MiniWorldBaseEnv):
    """Navigate to the goal in a single room.

    The agent starts in a single room and must navigate to reach the goal
    location. This tests basic navigation and spatial orientation in an
    open environment.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-OneRoom-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate across the room to reach the goal. Turn to orient "
            "yourself toward the goal and move forward to reach it."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldOneRoomS6Env(MiniWorldBaseEnv):
    """Navigate to the goal in a 6x6 room.

    A larger 6x6 variant of the single room environment. The increased
    size requires longer navigation paths and better spatial reasoning.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-OneRoomS6-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate across the 6x6 room to reach the goal. The larger "
            "room size requires careful orientation and efficient path "
            "planning to reach the goal."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]


class MiniWorldOneRoomS6FastEnv(MiniWorldBaseEnv):
    """Navigate to the goal in a 6x6 room with faster movement.

    A 6x6 room variant with increased movement speed. The faster pace
    requires quicker decision-making while navigating the larger space.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-OneRoomS6Fast-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Navigate across the 6x6 room to reach the goal. Movement is "
            "faster in this variant, requiring quick orientation and "
            "responsive navigation."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
