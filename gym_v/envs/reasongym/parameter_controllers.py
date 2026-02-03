"""Parameter controllers for ReasoningGym environments.

ReasoningGym environments use dataset_kwargs for configuration.
Controllers map difficulty levels to appropriate dataset_kwargs values.
"""

from __future__ import annotations

from typing import Any

from gym_v.utils.parameter_controller import (
    ParameterController,
    linear_scale_tight,
    tight_index,
)


class ReasoningGymDefaultController(ParameterController):
    """Default controller for ReasoningGym environments."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"dataset_kwargs": {}}


class ReasoningGymSudokuController(ParameterController):
    """Controller for Sudoku environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        # min_empty: 20 -> 45 (step 2)
        # max_empty: 30 -> 55 (step 2)
        return {
            "dataset_kwargs": {
                "min_empty": int(linear_scale_tight(difficulty, 20, 45, 2)),
                "max_empty": int(linear_scale_tight(difficulty, 30, 55, 2)),
            }
        }


class ReasoningGymMazeController(ParameterController):
    """Controller for Maze environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 5, 15, 1))
        return {
            "dataset_kwargs": {
                "min_grid_size": grid_size,
                "max_grid_size": grid_size,
            }
        }


class ReasoningGymNQueensController(ParameterController):
    """Controller for N-Queens environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        n = int(linear_scale_tight(difficulty, 4, 12, 1))
        return {"dataset_kwargs": {"n": n, "min_remove": 1, "max_remove": n - 1}}


class ReasoningGymTowerOfHanoiController(ParameterController):
    """Controller for Tower of Hanoi environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        num_disks = int(linear_scale_tight(difficulty, 3, 8, 1))
        return {
            "dataset_kwargs": {
                "min_disks": num_disks,
                "max_disks": num_disks,
            }
        }


class ReasoningGymGameOfLifeController(ParameterController):
    """Controller for Game of Life environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 5, 15, 1))
        return {
            "dataset_kwargs": {
                "grid_size_x": grid_size,
                "grid_size_y": grid_size,
            }
        }


class ReasoningGymBinaryMatrixController(ParameterController):
    """Controller for Binary Matrix environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 3, 10, 1))
        return {
            "dataset_kwargs": {
                "min_grid_size": grid_size,
                "max_grid_size": grid_size,
            }
        }


class ReasoningGymRotateMatrixController(ParameterController):
    """Controller for Rotate Matrix environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        matrix_size = int(linear_scale_tight(difficulty, 2, 8, 1))
        return {
            "dataset_kwargs": {
                "min_size": matrix_size,
                "max_size": matrix_size,
            }
        }


class ReasoningGymSpiralMatrixController(ParameterController):
    """Controller for Spiral Matrix environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        matrix_size = int(linear_scale_tight(difficulty, 3, 10, 1))
        return {
            "dataset_kwargs": {
                "min_rows": matrix_size,
                "max_rows": matrix_size,
                "min_cols": matrix_size,
                "max_cols": matrix_size,
            }
        }


class ReasoningGymLargestIslandController(ParameterController):
    """Controller for Largest Island environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 4, 12, 1))
        return {
            "dataset_kwargs": {
                "min_rows": grid_size,
                "max_rows": grid_size,
                "min_cols": grid_size,
                "max_cols": grid_size,
            }
        }


class ReasoningGymRectangleCountController(ParameterController):
    """Controller for Rectangle Count environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 4, 10, 1))
        return {
            "dataset_kwargs": {
                "min_grid_size": grid_size,
                "max_grid_size": grid_size,
            }
        }


class ReasoningGymRottenOrangesController(ParameterController):
    """Controller for Rotten Oranges environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 3, 10, 1))
        return {
            "dataset_kwargs": {
                "min_n": grid_size,
                "max_n": grid_size,
            }
        }


class ReasoningGymShortestPathController(ParameterController):
    """Controller for Shortest Path environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 4, 15, 1))
        return {
            "dataset_kwargs": {
                "min_grid_size": grid_size,
                "max_grid_size": grid_size,
            }
        }


class ReasoningGymKakurasuController(ParameterController):
    """Controller for Kakurasu environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 3, 8, 1))
        return {
            "dataset_kwargs": {
                "min_n_rows": grid_size,
                "max_n_rows": grid_size,
                "min_n_cols": grid_size,
                "max_n_cols": grid_size,
            }
        }


class ReasoningGymSurvoController(ParameterController):
    """Controller for Survo environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 3, 8, 1))
        return {
            "dataset_kwargs": {
                "min_board_size": grid_size,
                "max_board_size": grid_size,
            }
        }


class ReasoningGymCircuitLogicController(ParameterController):
    """Controller for Circuit Logic environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {
                "dataset_kwargs": {
                    "min_inputs": 2,
                    "max_inputs": 2,
                    "min_gates": 3,
                    "max_gates": 3,
                }
            },
            {
                "dataset_kwargs": {
                    "min_inputs": 3,
                    "max_inputs": 3,
                    "min_gates": 5,
                    "max_gates": 5,
                }
            },
            {
                "dataset_kwargs": {
                    "min_inputs": 5,
                    "max_inputs": 5,
                    "min_gates": 8,
                    "max_gates": 8,
                }
            },
        ]
        return tight_index(difficulty, options)


class ReasoningGymKnightSwapController(ParameterController):
    """Controller for Knight Swap environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {
                "dataset_kwargs": {
                    "min_board_size": 3,
                    "max_board_size": 3,
                    "min_knights": 2,
                    "max_knights": 2,
                }
            },
            {
                "dataset_kwargs": {
                    "min_board_size": 4,
                    "max_board_size": 4,
                    "min_knights": 3,
                    "max_knights": 3,
                }
            },
            {
                "dataset_kwargs": {
                    "min_board_size": 5,
                    "max_board_size": 5,
                    "min_knights": 4,
                    "max_knights": 4,
                }
            },
        ]
        return tight_index(difficulty, options)


class ReasoningGymMiniSudokuController(ParameterController):
    """Controller for Mini Sudoku environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "dataset_kwargs": {
                "min_empty": int(linear_scale_tight(difficulty, 4, 10, 1)),
                "max_empty": int(linear_scale_tight(difficulty, 6, 12, 1)),
            }
        }


class ReasoningGymTsumegoController(ParameterController):
    """Controller for Tsumego (Go problems) environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {"dataset_kwargs": {"board_size": 9, "difficulty": "easy"}},
            {"dataset_kwargs": {"board_size": 13, "difficulty": "medium"}},
            {"dataset_kwargs": {"board_size": 19, "difficulty": "hard"}},
        ]
        return tight_index(difficulty, options)


class ReasoningGymArc1DController(ParameterController):
    """Controller for ARC 1D environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"dataset_kwargs": {}}


def get_controller_for_env(
    env_class_name: str,
) -> type[ParameterController]:
    """Get the appropriate controller for a ReasoningGym environment."""
    controllers = {
        "ReasoningGymSudokuEnv": ReasoningGymSudokuController,
        "ReasoningGymMazeEnv": ReasoningGymMazeController,
        "ReasoningGymNQueensEnv": ReasoningGymNQueensController,
        "ReasoningGymTowerOfHanoiEnv": ReasoningGymTowerOfHanoiController,
        "ReasoningGymGameOfLifeEnv": ReasoningGymGameOfLifeController,
        "ReasoningGymBinaryMatrixEnv": ReasoningGymBinaryMatrixController,
        "ReasoningGymRotateMatrixEnv": ReasoningGymRotateMatrixController,
        "ReasoningGymSpiralMatrixEnv": ReasoningGymSpiralMatrixController,
        "ReasoningGymLargestIslandEnv": ReasoningGymLargestIslandController,
        "ReasoningGymRectangleCountEnv": ReasoningGymRectangleCountController,
        "ReasoningGymRottenOrangesEnv": ReasoningGymRottenOrangesController,
        "ReasoningGymShortestPathEnv": ReasoningGymShortestPathController,
        "ReasoningGymKakurasuEnv": ReasoningGymKakurasuController,
        "ReasoningGymSurvoEnv": ReasoningGymSurvoController,
        "ReasoningGymCircuitLogicEnv": ReasoningGymCircuitLogicController,
        "ReasoningGymKnightSwapEnv": ReasoningGymKnightSwapController,
        "ReasoningGymMiniSudokuEnv": ReasoningGymMiniSudokuController,
        "ReasoningGymTsumegoEnv": ReasoningGymTsumegoController,
        "ReasoningGymArc1DEnv": ReasoningGymArc1DController,
    }

    return controllers.get(env_class_name, ReasoningGymDefaultController)
