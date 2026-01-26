"""MiniWorld CollectHealth environment wrapper."""

from __future__ import annotations

from gym_v.envs.miniworld.base import MiniWorldBaseEnv


class MiniWorldCollectHealthEnv(MiniWorldBaseEnv):
    """Collect health packs while avoiding lava.

    The agent must navigate through an environment with lava obstacles to
    collect health packs. Touching lava causes damage, so careful navigation
    is required to maximize health pack collection while staying safe.

    Available actions: turn_left, turn_right, move_forward
    """

    def __init__(self, **kwargs):
        super().__init__(env_id="MiniWorld-CollectHealth-v0", **kwargs)

    def get_task_description(self) -> str:
        return (
            "Collect health packs while avoiding lava. Navigate carefully "
            "to gather health packs without stepping on the lava, which "
            "will damage you. Use turns to orient yourself and move forward "
            "along safe paths."
        )

    def get_available_actions(self) -> list[str]:
        return ["turn_left", "turn_right", "move_forward"]
