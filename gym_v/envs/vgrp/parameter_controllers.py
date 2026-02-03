"""Parameter controllers for VGRP (Visual Grid Reasoning Puzzles) environments.

VGRP environments typically have grid_size and other puzzle-specific parameters.
"""

from __future__ import annotations

from typing import Any

from gym_v.utils.parameter_controller import (
    ParameterController,
    linear_scale_tight,
    tight_index,
)


class VGRPDefaultController(ParameterController):
    """Default controller for VGRP environments."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"size": int(linear_scale_tight(difficulty, 6, 12, 1))}


class VGRPBinairoController(ParameterController):
    """Controller for Binairo (even grid sizes only)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"size": int(linear_scale_tight(difficulty, 4, 12, 2))}


class VGRPBattleshipsController(ParameterController):
    """Controller for Battleships puzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [6, 7, 8, 9, 10]
        return {"size": tight_index(difficulty, options)}


class VGRPSudokuController(ParameterController):
    """Controller for Sudoku-like VGRP puzzles (Futoshiki, etc.)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"size": int(linear_scale_tight(difficulty, 4, 9, 1))}


class VGRPStarBattleController(ParameterController):
    """Controller for Star Battle puzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {"size": 6, "stars_per_group": 1},
            {"size": 7, "stars_per_group": 1},
            {"size": 8, "stars_per_group": 1},
            {"size": 9, "stars_per_group": 1},
            {"size": 10, "stars_per_group": 2},
        ]
        return tight_index(difficulty, options)


def get_controller_for_env(
    env_class_name: str,
) -> type[ParameterController]:
    """Get the appropriate controller for a VGRP environment."""
    controllers = {
        "VGRPBattleshipsEnv": VGRPBattleshipsController,
        "VGRPFutoshikiEnv": VGRPSudokuController,
        "VGRPBinairoEnv": VGRPBinairoController,
        "VGRPHitoriEnv": VGRPDefaultController,
        "VGRPRenzokuEnv": VGRPSudokuController,
        "VGRPStarBattleEnv": VGRPStarBattleController,
        "VGRPThermometersEnv": VGRPDefaultController,
    }

    return controllers.get(env_class_name, VGRPDefaultController)
