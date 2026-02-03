"""Parameter controllers for GameRL environments.

Each controller maps difficulty levels to environment-specific parameters.
GameRL environments are Q&A-based games where difficulty controls:
- Game board/grid size
- Game-specific difficulty settings
- Question type complexity
"""

from __future__ import annotations

from typing import Any

from gym_v.utils.parameter_controller import (
    ParameterController,
    clamp_index,
    linear_scale,
)


class GameRLDefaultController(ParameterController):
    """Default controller for GameRL environments without specific mappings."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {}


class GameRLMinesweeperController(ParameterController):
    """Controller for Minesweeper Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = ["Easy", "Medium", "Hard"]
        return {"game_difficulty": clamp_index(difficulty, options)}


class GameRLRhythmGameController(ParameterController):
    """Controller for Rhythm Game Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = ["Easy", "Medium", "Hard"]
        return {"difficulty": clamp_index(difficulty, options)}


class GameRLSudokuController(ParameterController):
    """Controller for Sudoku Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = ["Easy", "Medium", "Hard"]
        return {"game_difficulty": clamp_index(difficulty, options)}


class GameRLMazeController(ParameterController):
    """Controller for Maze Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"maze_size": int(linear_scale(difficulty, 5, 15, 1))}


class GameRLSnakeController(ParameterController):
    """Controller for Snake Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"grid_size": int(linear_scale(difficulty, 6, 12, 1))}


class GameRLTetrisController(ParameterController):
    """Controller for Tetris Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"cols": int(linear_scale(difficulty, 6, 12, 1))}


class GameRLRubiksCubeController(ParameterController):
    """Controller for Rubik's Cube Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {"cube_size": 2, "scramble_depth": 3},
            {"cube_size": 2, "scramble_depth": 5},
            {"cube_size": 3, "scramble_depth": 3},
            {"cube_size": 3, "scramble_depth": 5},
            {"cube_size": 3, "scramble_depth": 8},
        ]
        return clamp_index(difficulty, options)


class GameRLSokobanController(ParameterController):
    """Controller for Sokoban Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        # Increase room size every 2 difficulty levels
        # min_room_size=6, max_room_size=10
        room_size = min(10, 6 + difficulty // 2)
        # Increase boxes every 3 difficulty levels
        # min_boxes=2, max_boxes=5
        num_boxes = min(5, 2 + difficulty // 3)
        return {"level": min(20, 1 + difficulty)}  # Original used 'level' param


class GameRLSokobanV2Controller(ParameterController):
    """Controller for Sokoban Q&A difficulty (using level directly as per old code)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"level": int(linear_scale(difficulty, 1, 20, 1))}


class GameRLLifegameController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"grid_size": int(linear_scale(difficulty, 5, 12, 1))}


class GameRLLangtonAntController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"grid_size": int(linear_scale(difficulty, 5, 12, 1))}


class GameRLFreecellController(ParameterController):
    """Controller for Freecell Q&A (cascade_number)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"cascade_number": int(linear_scale(difficulty, 4, 10, 1))}


class GameRLHueController(ParameterController):
    """Controller for Hue Q&A (board_size + num_lines)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "board_size": int(linear_scale(difficulty, 4, 10, 1)),
            "num_lines": int(linear_scale(difficulty, 4, 12, 1)),
        }


class GameRLJewel2Controller(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"size": int(linear_scale(difficulty, 4, 10, 1))}


class GameRLPacmanController(ParameterController):
    """Controller for Pacman Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "grid_size": int(linear_scale(difficulty, 12, 20, 1)),
            "wall_ratio": linear_scale(difficulty, 0.08, 0.2, 0.01),
        }


class GameRLSpiderSolitaireController(ParameterController):
    """Controller for SpiderSolitaire Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"num_waste": int(linear_scale(difficulty, 1, 5, 1))}


class GameRLTangramController(ParameterController):
    """Controller for Tangram Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "grid_size": int(linear_scale(difficulty, 6, 12, 1)),
            "num_seeds": int(linear_scale(difficulty, 2, 6, 1)),
            "num_pieces_to_remove": int(linear_scale(difficulty, 1, 4, 1)),
        }


class GameRLTentsController(ParameterController):
    """Controller for Tents Q&A (grid_size + num_trees)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid = int(linear_scale(difficulty, 6, 12, 1))
        trees = int(linear_scale(difficulty, 5, 20, 2))
        return {"grid_size": (grid, grid), "num_trees": trees}


class GameRLTuringMachineController(ParameterController):
    """Controller for TuringMachine2d Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid = int(linear_scale(difficulty, 5, 12, 1))
        return {
            "grid_size": (grid, grid),
            "num_states": int(linear_scale(difficulty, 2, 6, 1)),
            "num_symbols": int(linear_scale(difficulty, 2, 4, 1)),
            "max_steps": int(linear_scale(difficulty, 10, 40, 5)),
        }


class GameRLSpaceInvadersController(ParameterController):
    """Controller for SpaceInvaders Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "enemy_rows": int(linear_scale(difficulty, 3, 5, 1)),
            "enemy_cols": int(linear_scale(difficulty, 4, 8, 1)),
            "enemy_area_rows": int(linear_scale(difficulty, 6, 8, 1)),
        }


class GameRLStarBattleController(ParameterController):
    """Controller for StarBattle Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        # Custom logic from original:
        # grid_size: 5 -> 6 -> 8
        # stars_per_region: 1 -> 2 (when grid >= 8)
        if difficulty == 0:
            grid_size = 5
        elif difficulty == 1:
            grid_size = 6
        else:
            grid_size = 8

        stars = 2 if grid_size >= 8 else 1
        return {
            "grid_size": grid_size,
            "stars_per_region": stars,
        }


class GameRLWordSearchController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"grid_size": int(linear_scale(difficulty, 8, 16, 1))}


class GameRLZumaController(ParameterController):
    """Controller for Zuma Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"num_balls": int(linear_scale(difficulty, 15, 40, 3))}


class GameRLPlotLevelController(ParameterController):
    """Controller for plot_level-based GameRL QA envs."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = ["Easy", "Medium", "Hard"]
        return {"plot_level": clamp_index(difficulty, options)}


class GameRLChessRangerController(ParameterController):
    """Controller for ChessRanger Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"num_pieces": int(linear_scale(difficulty, 4, 10, 1))}


class GameRL3dMazeController(ParameterController):
    """Controller for 3D Maze QA (grid_size tuple)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        size = int(linear_scale(difficulty, 5, 10, 1))
        height = int(linear_scale(difficulty, 5, 8, 1))
        return {"grid_size": (size, size, height)}


def get_controller_for_env(
    env_class_name: str,
) -> type[ParameterController]:
    """Get the appropriate controller for a GameRL environment."""
    controllers = {
        "GameRLMinesweeperQAEnv": GameRLMinesweeperController,
        "GameRLSudokuQAEnv": GameRLSudokuController,
        "GameRLMazeQAEnv": GameRLMazeController,
        "GameRLSnakeQAEnv": GameRLSnakeController,
        "GameRLTetrisQAEnv": GameRLTetrisController,
        "GameRLRubiksCubeQAEnv": GameRLRubiksCubeController,
        "GameRLSokobanQAEnv": GameRLSokobanV2Controller,
        "GameRLRhythmGameQAEnv": GameRLRhythmGameController,
        "GameRL3dMazeQAEnv": GameRL3dMazeController,
        "GameRLLifegameQAEnv": GameRLLifegameController,
        "GameRLLangtonAntQAEnv": GameRLLangtonAntController,
        "GameRLFreecellQAEnv": GameRLFreecellController,
        "GameRLHueQAEnv": GameRLHueController,
        "GameRLJewel2QAEnv": GameRLJewel2Controller,
        "GameRLPacmanQAEnv": GameRLPacmanController,
        "GameRLSpiderSolitaireQAEnv": GameRLSpiderSolitaireController,
        "GameRLTangramQAEnv": GameRLTangramController,
        "GameRLTentsQAEnv": GameRLTentsController,
        "GameRL2dTuringMachineQAEnv": GameRLTuringMachineController,
        "GameRLSpaceInvadersQAEnv": GameRLSpaceInvadersController,
        "GameRLStarBattleQAEnv": GameRLStarBattleController,
        "GameRLWordSearchQAEnv": GameRLWordSearchController,
        "GameRLZumaQAEnv": GameRLZumaController,
        "GameRL3DReconstructionQAEnv": GameRLPlotLevelController,
        "GameRLPyramidChessQAEnv": GameRLPlotLevelController,
        "GameRLUltraTicTacToeQAEnv": GameRLPlotLevelController,
        "GameRLChessRangerQAEnv": GameRLChessRangerController,
    }

    return controllers.get(env_class_name, GameRLDefaultController)
