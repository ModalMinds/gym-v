"""Parameter controllers for TextArena environments.

TextArena environments have various game-specific parameters.
Controllers map difficulty levels to these parameters.
"""

from __future__ import annotations

from typing import Any

from gym_v.utils.parameter_controller import (
    ParameterController,
    linear_scale_tight,
    tight_index,
)


class TextArenaDefaultController(ParameterController):
    """Default controller for TextArena environments."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {}


class TextArenaSudokuController(ParameterController):
    """Controller for TextArena Sudoku environment.

    Controls number of clues (fewer clues = harder puzzle).
    """

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        # Clues decrease from 40 to 17
        clues = int(linear_scale_tight(difficulty, 40, 17, -2))
        return {"clues": max(17, clues)}


class TextArenaLightsOutController(ParameterController):
    """Controller for LightsOut environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"size": int(linear_scale_tight(difficulty, 3, 7, 1))}


class TextArenaGame2048Controller(ParameterController):
    """Controller for Game2048 environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        target_tiles = [128, 256, 512, 1024, 2048, 4096, 8192]
        return {"target_tile": tight_index(difficulty, target_tiles)}


class TextArenaSokobanController(ParameterController):
    """Controller for Sokoban environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        room_size = min(10, 6 + difficulty // 2)
        num_boxes = min(5, 2 + difficulty // 3)
        return {
            "dim_room": (room_size, room_size),
            "num_boxes": num_boxes,
        }


class TextArenaTowerOfHanoiController(ParameterController):
    """Controller for Tower of Hanoi environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"num_disks": int(linear_scale_tight(difficulty, 3, 8, 1))}


class TextArenaWordleController(ParameterController):
    """Controller for Wordle environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"word_length": int(linear_scale_tight(difficulty, 4, 7, 1))}


class TextArenaFifteenPuzzleController(ParameterController):
    """Controller for 15-Puzzle environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {}


class TextArenaFrozenLakeController(ParameterController):
    """Controller for FrozenLake environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "size": min(8, 4 + difficulty // 2),
            "num_holes": min(6, 2 + difficulty),
        }


class TextArenaMinesweeperController(ParameterController):
    """Controller for Minesweeper environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        size = min(12, 5 + difficulty // 2)
        return {
            "rows": size,
            "cols": size,
            "num_mines": min(20, 5 + difficulty * 2),
        }


class TextArenaWordSearchController(ParameterController):
    """Controller for WordSearch environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"hardcore": difficulty >= 3}


class TextArenaCrosswordsController(ParameterController):
    """Controller for Crosswords environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {"hardcore": False, "num_words": 3},
            {"hardcore": False, "num_words": 5},
            {"hardcore": True, "num_words": 7},
        ]
        return tight_index(difficulty, options)


class TextArenaPegJumpController(ParameterController):
    """Controller for PegJump environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        positions = [1, 4, 5, 13, 8, 7, 11, 12, 14, 15]
        return {"initial_empty": tight_index(difficulty, positions)}


class TextArenaRushHourController(ParameterController):
    """Controller for RushHour environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = ["easy", "medium", "hard"]
        return {"difficulty": tight_index(difficulty, options)}


def get_controller_for_env(
    env_class_name: str,
) -> type[ParameterController]:
    """Get the appropriate controller for a TextArena environment."""
    controllers = {
        "TextArenaSudokuEnv": TextArenaSudokuController,
        "TextArenaLightsOutEnv": TextArenaLightsOutController,
        "TextArenaGame2048Env": TextArenaGame2048Controller,
        "TextArenaSokobanEnv": TextArenaSokobanController,
        "TextArenaTowerOfHanoiEnv": TextArenaTowerOfHanoiController,
        "TextArenaWordleEnv": TextArenaWordleController,
        "TextArenaFifteenPuzzleEnv": TextArenaFifteenPuzzleController,
        "TextArenaFrozenLakeEnv": TextArenaFrozenLakeController,
        "TextArenaMinesweeperEnv": TextArenaMinesweeperController,
        "TextArenaWordSearchEnv": TextArenaWordSearchController,
        "TextArenaCrosswordsEnv": TextArenaCrosswordsController,
        "TextArenaPegJumpEnv": TextArenaPegJumpController,
        "TextArenaRushHourEnv": TextArenaRushHourController,
    }

    return controllers.get(env_class_name, TextArenaDefaultController)
