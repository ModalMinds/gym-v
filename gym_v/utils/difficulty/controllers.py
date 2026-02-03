"""All difficulty controllers for gym-v environments.

This module consolidates all parameter controllers from different domains
into a single file. Controllers are organized by their original domain
for readability, but the mapping is domain-agnostic.
"""

from __future__ import annotations

from typing import Any

from gym_v.utils.difficulty.base import (
    ParameterController,
    linear_scale_tight,
    tight_index,
)

# =============================================================================
# Default Controllers
# =============================================================================


class DefaultController(ParameterController):
    """Default controller that returns empty parameters."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {}


# =============================================================================
# GameRL Controllers
# =============================================================================


class GameRLMinesweeperController(ParameterController):
    """Controller for Minesweeper Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = ["Easy", "Medium", "Hard"]
        return {"game_difficulty": tight_index(difficulty, options)}


class GameRLRhythmGameController(ParameterController):
    """Controller for Rhythm Game Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = ["Easy", "Medium", "Hard"]
        return {"difficulty": tight_index(difficulty, options)}


class GameRLSudokuController(ParameterController):
    """Controller for Sudoku Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = ["Easy", "Medium", "Hard"]
        return {"game_difficulty": tight_index(difficulty, options)}


class GameRLMazeController(ParameterController):
    """Controller for Maze Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"maze_size": int(linear_scale_tight(difficulty, 5, 15, 1))}


class GameRLSnakeController(ParameterController):
    """Controller for Snake Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"grid_size": int(linear_scale_tight(difficulty, 6, 12, 1))}


class GameRLTetrisController(ParameterController):
    """Controller for Tetris Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"cols": int(linear_scale_tight(difficulty, 6, 12, 1))}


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
        return tight_index(difficulty, options)


class GameRLSokobanV2Controller(ParameterController):
    """Controller for Sokoban Q&A difficulty (using level directly)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"level": int(linear_scale_tight(difficulty, 1, 20, 1))}


class GameRLLifegameController(ParameterController):
    """Controller for Lifegame Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"grid_size": int(linear_scale_tight(difficulty, 5, 12, 1))}


class GameRLLangtonAntController(ParameterController):
    """Controller for Langton's Ant Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"grid_size": int(linear_scale_tight(difficulty, 5, 12, 1))}


class GameRLFreecellController(ParameterController):
    """Controller for Freecell Q&A (cascade_number)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"cascade_number": int(linear_scale_tight(difficulty, 4, 10, 1))}


class GameRLHueController(ParameterController):
    """Controller for Hue Q&A (board_size + num_lines)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "board_size": int(linear_scale_tight(difficulty, 4, 10, 1)),
            "num_lines": int(linear_scale_tight(difficulty, 4, 12, 1)),
        }


class GameRLJewel2Controller(ParameterController):
    """Controller for Jewel2 Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"size": int(linear_scale_tight(difficulty, 4, 10, 1))}


class GameRLPacmanController(ParameterController):
    """Controller for Pacman Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "grid_size": int(linear_scale_tight(difficulty, 12, 20, 1)),
            "wall_ratio": linear_scale_tight(difficulty, 0.08, 0.2, 0.01),
        }


class GameRLSpiderSolitaireController(ParameterController):
    """Controller for SpiderSolitaire Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"num_waste": int(linear_scale_tight(difficulty, 1, 5, 1))}


class GameRLTangramController(ParameterController):
    """Controller for Tangram Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "grid_size": int(linear_scale_tight(difficulty, 6, 12, 1)),
            "num_seeds": int(linear_scale_tight(difficulty, 2, 6, 1)),
            "num_pieces_to_remove": int(linear_scale_tight(difficulty, 1, 4, 1)),
        }


class GameRLTentsController(ParameterController):
    """Controller for Tents Q&A (grid_size + num_trees)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid = int(linear_scale_tight(difficulty, 6, 12, 1))
        trees = int(linear_scale_tight(difficulty, 5, 20, 2))
        return {"grid_size": (grid, grid), "num_trees": trees}


class GameRLTuringMachineController(ParameterController):
    """Controller for TuringMachine2d Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid = int(linear_scale_tight(difficulty, 5, 12, 1))
        return {
            "grid_size": (grid, grid),
            "num_states": int(linear_scale_tight(difficulty, 2, 6, 1)),
            "num_symbols": int(linear_scale_tight(difficulty, 2, 4, 1)),
            "max_steps": int(linear_scale_tight(difficulty, 10, 40, 5)),
        }


class GameRLSpaceInvadersController(ParameterController):
    """Controller for SpaceInvaders Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "enemy_rows": int(linear_scale_tight(difficulty, 3, 5, 1)),
            "enemy_cols": int(linear_scale_tight(difficulty, 4, 8, 1)),
            "enemy_area_rows": int(linear_scale_tight(difficulty, 6, 8, 1)),
        }


class GameRLStarBattleController(ParameterController):
    """Controller for StarBattle Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        if difficulty == 0:
            grid_size = 5
        elif difficulty == 1:
            grid_size = 6
        else:
            grid_size = 8
        stars = 2 if grid_size >= 8 else 1
        return {"grid_size": grid_size, "stars_per_region": stars}


class GameRLWordSearchController(ParameterController):
    """Controller for WordSearch Q&A difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"grid_size": int(linear_scale_tight(difficulty, 8, 16, 1))}


class GameRLZumaController(ParameterController):
    """Controller for Zuma Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"num_balls": int(linear_scale_tight(difficulty, 15, 40, 3))}


class GameRLPlotLevelController(ParameterController):
    """Controller for plot_level-based GameRL QA envs."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = ["Easy", "Medium", "Hard"]
        return {"plot_level": tight_index(difficulty, options)}


class GameRLChessRangerController(ParameterController):
    """Controller for ChessRanger Q&A."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"num_pieces": int(linear_scale_tight(difficulty, 4, 10, 1))}


class GameRL3dMazeController(ParameterController):
    """Controller for 3D Maze QA (grid_size tuple)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        size = int(linear_scale_tight(difficulty, 5, 10, 1))
        height = int(linear_scale_tight(difficulty, 5, 8, 1))
        return {"grid_size": (size, size, height)}


# =============================================================================
# RLVE Controllers
# =============================================================================


class RLVENumbrixController(ParameterController):
    """Controller for Numbrix puzzle difficulty."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {"max_n_m": 2, "sparsity": 0.3},
            {"max_n_m": 3, "sparsity": 0.3},
            {"max_n_m": 4, "sparsity": 0.3},
            {"max_n_m": 5, "sparsity": 0.3},
            {"max_n_m": 6, "sparsity": 0.35},
            {"max_n_m": 6, "sparsity": 0.4},
            {"max_n_m": 6, "sparsity": 0.45},
            {"max_n_m": 6, "sparsity": 0.5},
            {"max_n_m": 7, "sparsity": 0.52},
            {"max_n_m": 8, "sparsity": 0.54},
            {"max_n_m": 9, "sparsity": 0.56},
            {"max_n_m": 10, "sparsity": 0.58},
        ]
        return tight_index(difficulty, options)


class RLVEBinarioNoAdjacencyRequirementController(ParameterController):
    """Controller for BinarioNoAdjacencyRequirement."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {"max_n_m": 2, "sparsity": 0.3},
            {"max_n_m": 3, "sparsity": 0.3},
            {"max_n_m": 4, "sparsity": 0.3},
            {"max_n_m": 5, "sparsity": 0.3},
            {"max_n_m": 6, "sparsity": 0.3},
            {"max_n_m": 6, "sparsity": 0.4},
            {"max_n_m": 6, "sparsity": 0.5},
            {"max_n_m": 6, "sparsity": 0.6},
            {"max_n_m": 6, "sparsity": 0.7},
        ]
        return tight_index(difficulty, options)


class RLVECampsitePuzzleController(ParameterController):
    """Controller for CampsitePuzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {"max_n_m": 2, "sparsity": 0.3},
            {"max_n_m": 3, "sparsity": 0.3},
            {"max_n_m": 4, "sparsity": 0.3},
            {"max_n_m": 5, "sparsity": 0.3},
            {"max_n_m": 6, "sparsity": 0.3},
            {"max_n_m": 6, "sparsity": 0.4},
            {"max_n_m": 6, "sparsity": 0.5},
            {"max_n_m": 6, "sparsity": 0.6},
            {"max_n_m": 6, "sparsity": 0.7},
        ]
        return tight_index(difficulty, options)


class RLVEMagicSquarePuzzleController(ParameterController):
    """Controller for MagicSquarePuzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        options = [
            {"max_n": 3, "sparsity": 0.3},
            {"max_n": 4, "sparsity": 0.3},
            {"max_n": 5, "sparsity": 0.3},
            {"max_n": 6, "sparsity": 0.3},
            {"max_n": 7, "sparsity": 0.3},
            {"max_n": 7, "sparsity": 0.4},
            {"max_n": 7, "sparsity": 0.5},
            {"max_n": 7, "sparsity": 0.6},
            {"max_n": 7, "sparsity": 0.7},
        ]
        return tight_index(difficulty, options)


class RLVEBlockImageController(ParameterController):
    """Controller for BlockImage."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_m_n": int(linear_scale_tight(difficulty, 2, 6, 1))}


class RLVECirculatingGridController(ParameterController):
    """Controller for CirculatingGrid."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_r_c": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEGridBFSController(ParameterController):
    """Controller for GridBFS."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEGridComponentController(ParameterController):
    """Controller for GridComponent."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEGridLocalMinimumCountingController(ParameterController):
    """Controller for GridLocalMinimumCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVEHitoriPuzzleController(ParameterController):
    """Controller for HitoriPuzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 4, 8, 1))}


class RLVEKloBlocksController(ParameterController):
    """Controller for KloBlocks."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 6, 1))}


class RLVENinePuzzleController(ParameterController):
    """Controller for NinePuzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 2, 4, 1))}


class RLVESkyscraperPuzzleController(ParameterController):
    """Controller for SkyscraperPuzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 3, 7, 1))}


class RLVEGraphBaseController(ParameterController):
    """Base controller logic for graph environments."""

    @staticmethod
    def _get_graph_params(
        difficulty: int,
        min_n: int,
        max_n: int,
        min_density: float = 0.3,
        max_density: float = 0.7,
    ) -> dict[str, Any]:
        options = []
        for n in range(min_n, max_n + 1):
            options.append({"max_n": n, "edge_density": min_density})
        density_step = (max_density - min_density) / 10
        current_density = min_density + density_step
        while current_density <= max_density:
            options.append({"max_n": max_n, "edge_density": current_density})
            current_density += density_step
        return tight_index(difficulty, options)

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEColoringCountingController(RLVEGraphBaseController):
    """Controller for ColoringCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEGraphContainTreeCountingController(RLVEGraphBaseController):
    """Controller for GraphContainTreeCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEGraphIsomorphismController(RLVEGraphBaseController):
    """Controller for GraphIsomorphism."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 12, min_density=0.2, max_density=0.5
        )


class RLVEHamiltonianPathController(RLVEGraphBaseController):
    """Controller for HamiltonianPath."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVELongestPathController(RLVEGraphBaseController):
    """Controller for LongestPath."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEMaximumCliqueController(RLVEGraphBaseController):
    """Controller for MaximumClique."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEMaximumAchromaticNumberController(RLVEGraphBaseController):
    """Controller for MaximumAchromaticNumber."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 10)


class RLVEMaximumWeightMatchingController(RLVEGraphBaseController):
    """Controller for MaximumWeightMatching."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEMinimumChromaticNumberController(RLVEGraphBaseController):
    """Controller for MinimumChromaticNumber."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 10)


class RLVETreeBaseController(ParameterController):
    """Base controller logic for tree environments."""

    @staticmethod
    def _get_tree_params(difficulty: int, min_n: int, max_n: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, min_n, max_n, 1))}

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVEBinaryTreeLeafNumExpectationController(RLVETreeBaseController):
    """Controller for BinaryTreeLeafNumExpectation."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVEFbiBinaryTreeController(RLVETreeBaseController):
    """Controller for FbiBinaryTree."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 2, 6)


class RLVETreeCenterController(RLVETreeBaseController):
    """Controller for TreeCenter."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVETreeColoringController(RLVETreeBaseController):
    """Controller for TreeColoring."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVETreeAddOneEdgeDiameterController(RLVETreeBaseController):
    """Controller for TreeAddOneEdgeDiameter."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVETreeChangeOneEdgeDiameterController(RLVETreeBaseController):
    """Controller for TreeChangeOneEdgeDiameter."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVETreeEvenPartitioningController(RLVETreeBaseController):
    """Controller for TreeEvenPartitioning."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 4, 16)


class RLVEPatrolController(RLVETreeBaseController):
    """Controller for Patrol."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 15)


class RLVEEightDigitPuzzleController(ParameterController):
    """Controller for EightDigitPuzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"steps": int(linear_scale_tight(difficulty, 3, 25, 2))}


class RLVEAdditionTableController(ParameterController):
    """Controller for AdditionTable."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"min_n": 3, "max_n": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEFaceRightWayController(ParameterController):
    """Controller for FaceRightWay."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 15, 1))}


class RLVECoinSquareGameController(ParameterController):
    """Controller for CoinSquareGame."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEConvexHullController(ParameterController):
    """Controller for ConvexHull."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 5, 20, 1))}


class RLVECardColoringCountingController(ParameterController):
    """Controller for CardColoringCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEGraMinimaGameController(ParameterController):
    """Controller for GraMinimaGame."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEGridParityConstructionController(ParameterController):
    """Controller for GridParityConstruction."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEMatrixPoolingController(ParameterController):
    """Controller for MatrixPooling."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVEGridTriangleCountingController(ParameterController):
    """Controller for GridTriangleCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVEStoneIntervalsGameController(ParameterController):
    """Controller for StoneIntervalsGame."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 3, 15, 1))}


class RLVEStoneGameController(ParameterController):
    """Controller for StoneGame."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_sum": int(linear_scale_tight(difficulty, 10, 50, 1))}


class RLVENewNimGameController(ParameterController):
    """Controller for NewNimGame."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVELargestRectangleAmongPointsController(ParameterController):
    """Controller for LargestRectangleAmongPoints."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVESumTriangleAreaController(ParameterController):
    """Controller for SumTriangleArea."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 3, 12, 1))}


class RLVEVisibleLineController(ParameterController):
    """Controller for VisibleLine."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 3, 12, 1))}


class RLVEMonochromeBlockCountingController(ParameterController):
    """Controller for MonochromeBlockCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_a_b": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEWarehouseConstructionController(ParameterController):
    """Controller for WarehouseConstruction."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 3, 12, 1))}


class RLVELargestConvexPolygonController(ParameterController):
    """Controller for LargestConvexPolygon."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n_points": int(linear_scale_tight(difficulty, 5, 20, 1))}


class RLVESmallestCircleController(ParameterController):
    """Controller for SmallestCircle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n_points": int(linear_scale_tight(difficulty, 5, 20, 1))}


class RLVESpyNetworkController(RLVEGraphBaseController):
    """Controller for SpyNetwork."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 15, min_density=0.3, max_density=0.7
        )


class RLVEMinimumSpanningTreeCountingController(RLVEGraphBaseController):
    """Controller for MinimumSpanningTreeCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 12, min_density=0.3, max_density=0.6
        )


class RLVEMinimumWeightedSpanningTreeController(RLVEGraphBaseController):
    """Controller for MinimumWeightedSpanningTree."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 12, min_density=0.3, max_density=0.6
        )


class RLVESumManhattanCurvedSurfaceController(ParameterController):
    """Controller for SumManhattanCurvedSurface."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"min_n": 10, "max_n": int(linear_scale_tight(difficulty, 30, 100, 1))}


class RLVEHamiltonianPathExistenceController(RLVEGraphBaseController):
    """Controller for HamiltonianPathExistence."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEMinimumDirectedSpanningTreeController(RLVEGraphBaseController):
    """Controller for MinimumDirectedSpanningTree."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 12, min_density=0.3, max_density=0.6
        )


class RLVEMixedGraphEulerianCircuitController(ParameterController):
    """Controller for MixedGraphEulerianCircuit."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEMaximumIndependentSetTreeController(RLVETreeBaseController):
    """Controller for MaximumIndependentSetTree."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 15)


class RLVETreeDistanceEqualTriadCountingController(RLVETreeBaseController):
    """Controller for TreeDistanceEqualTriadCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 15)


class RLVETreeTopologicalSequenceCountingController(RLVETreeBaseController):
    """Controller for TreeTopologicalSequenceCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 15)


class RLVEWeightedBinarytreeController(RLVETreeBaseController):
    """Controller for WeightedBinarytree."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 4, 12)


class RLVEMaximumIndependentSetGridController(ParameterController):
    """Controller for MaximumIndependentSetGrid."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEMinimumDominatingSetGridController(ParameterController):
    """Controller for MinimumDominatingSetGrid."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEWhackAMoleController(ParameterController):
    """Controller for WhackAMole."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVETwiddlePuzzleController(ParameterController):
    """Controller for TwiddlePuzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"steps": int(linear_scale_tight(difficulty, 2, 15, 1))}


class RLVELandformGenerationCountingController(ParameterController):
    """Controller for LandformGenerationCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVETetrisAttackController(ParameterController):
    """Controller for TetrisAttack."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVESkaRockGardenController(ParameterController):
    """Controller for SkaRockGarden."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEPipelineArrangementController(ParameterController):
    """Controller for PipelineArrangement."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEMoneyChargingGameController(ParameterController):
    """Controller for MoneyChargingGame."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVEJugPuzzleController(ParameterController):
    """Controller for JugPuzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_capacity_multiple": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEMatrixPermutationMainDiagonalOneController(ParameterController):
    """Controller for MatrixPermutationMainDiagonalOne."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEMatrixPermutationBothDiagonalOneController(ParameterController):
    """Controller for MatrixPermutationBothDiagonalOne."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEMatrixRmqCountingController(ParameterController):
    """Controller for MatrixRmqCounting."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"H_W_range": int(linear_scale_tight(difficulty, 2, 5, 1))}


class RLVEMaxGridPathIntersectionController(ParameterController):
    """Controller for MaxGridPathIntersection."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVESkyscraperSumPuzzleController(ParameterController):
    """Controller for SkyscraperSumPuzzle."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 3, 7, 1))}


# =============================================================================
# ReasoningGym Controllers
# =============================================================================


class ReasoningGymSudokuController(ParameterController):
    """Controller for Sudoku environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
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


# =============================================================================
# TextArena Controllers
# =============================================================================


class TextArenaSudokuController(ParameterController):
    """Controller for TextArena Sudoku environment."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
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
        return {"dim_room": (room_size, room_size), "num_boxes": num_boxes}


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


# =============================================================================
# Sphinx Controllers
# =============================================================================


class SphinxGridController(ParameterController):
    """Controller for grid-based Sphinx tasks."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 3, 7, 1))
        colors_diff = max(0, difficulty - 2)
        num_colors = int(linear_scale_tight(colors_diff, 2, 5, 1))
        return {"grid_size": grid_size, "num_colors": num_colors}


class SphinxSymmetryFillGridController(ParameterController):
    """Controller for SymmetryFill grid cell size."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        cell_grid_size = int(linear_scale_tight(difficulty, 3, 7, 1))
        colors_diff = max(0, difficulty - 2)
        num_colors = int(linear_scale_tight(colors_diff, 2, 5, 1))
        return {"cell_grid_size": cell_grid_size, "num_colors": num_colors}


class SphinxSequenceController(ParameterController):
    """Controller for sequence length on Sphinx tasks."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"sequence_length": int(linear_scale_tight(difficulty, 3, 6, 1))}


class SphinxSequenceGridController(ParameterController):
    """Controller for sequence completion with grids."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 3, 7, 1))
        colors_diff = max(0, difficulty - 2)
        num_colors = int(linear_scale_tight(colors_diff, 2, 5, 1))
        sequence_length = int(linear_scale_tight(difficulty, 3, 6, 1))
        return {
            "grid_size": grid_size,
            "num_colors": num_colors,
            "sequence_length": sequence_length,
        }


class SphinxSequencePolyController(ParameterController):
    """Controller for sequence completion with polygons."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "num_points": int(linear_scale_tight(difficulty, 5, 10, 1)),
            "grid_divisions": int(linear_scale_tight(difficulty, 6, 12, 1)),
            "sequence_length": int(linear_scale_tight(difficulty, 3, 6, 1)),
        }


class SphinxPolyController(ParameterController):
    """Controller for polygon-based Sphinx tasks."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "num_points": int(linear_scale_tight(difficulty, 5, 10, 1)),
            "grid_divisions": int(linear_scale_tight(difficulty, 6, 12, 1)),
        }


class SphinxStyleController(ParameterController):
    """Controller for style-based Sphinx tasks."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        styles = ["simple", "colored", "nested", "complex"]
        return {"style": tight_index(difficulty, styles)}


# =============================================================================
# Perception Controllers
# =============================================================================


class PerceptionChartToTableController(ParameterController):
    """Controller for ChartToTable (category count)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_categories": int(linear_scale_tight(difficulty, 5, 12, 1))}


class PerceptionGraphBaseController(ParameterController):
    """Base logic for graph-based perception tasks."""

    @staticmethod
    def _get_graph_params(
        difficulty: int,
        min_nodes: int,
        max_nodes: int,
        edge_probability: float | None = None,
        edge_step: float = 0.05,
    ) -> dict[str, Any]:
        options = []
        node_steps = (max_nodes - 1) - min_nodes
        for i in range(node_steps + 1):
            current_min = min_nodes + i
            current_max = min_nodes + 1 + i
            params: dict[str, Any] = {
                "min_nodes": current_min,
                "max_nodes": current_max,
            }
            if edge_probability is not None:
                params["edge_probability"] = min(0.9, edge_probability + i * edge_step)
            options.append(params)
        if edge_probability is not None:
            last_prob = min(0.9, edge_probability + node_steps * edge_step)
            while last_prob < 0.9:
                last_prob = min(0.9, last_prob + edge_step)
                params = {
                    "min_nodes": max_nodes - 1,
                    "max_nodes": max_nodes,
                    "edge_probability": last_prob,
                }
                options.append(params)
                if last_prob >= 0.9:
                    break
        return tight_index(difficulty, options)

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return PerceptionGraphBaseController._get_graph_params(
            difficulty, min_nodes=5, max_nodes=12, edge_probability=0.35
        )


class PerceptionDAGToTopoOrderController(PerceptionGraphBaseController):
    """Controller for DAGToTopoOrder."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return PerceptionGraphBaseController._get_graph_params(
            difficulty, min_nodes=5, max_nodes=12, edge_probability=0.35
        )


class PerceptionGraphToAdjacencyController(PerceptionGraphBaseController):
    """Controller for GraphToAdjacency."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return PerceptionGraphBaseController._get_graph_params(
            difficulty, min_nodes=4, max_nodes=10, edge_probability=0.4
        )


class PerceptionFlowNetworkController(ParameterController):
    """Controller for flow network capacity + nodes."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "min_nodes": int(linear_scale_tight(difficulty, 5, 9, 1)),
            "max_nodes": int(linear_scale_tight(difficulty, 6, 10, 1)),
            "max_capacity": int(linear_scale_tight(difficulty, 10, 25, 2)),
        }


class PerceptionMSTController(ParameterController):
    """Controller for MST (nodes + weights)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "min_nodes": int(linear_scale_tight(difficulty, 5, 9, 1)),
            "max_nodes": int(linear_scale_tight(difficulty, 6, 10, 1)),
            "max_weight": int(linear_scale_tight(difficulty, 12, 30, 2)),
        }


class PerceptionTreeToTraversalController(ParameterController):
    """Controller for tree traversal (node counts)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "min_nodes": int(linear_scale_tight(difficulty, 5, 14, 1)),
            "max_nodes": int(linear_scale_tight(difficulty, 6, 15, 1)),
        }


# =============================================================================
# VGRP Controllers
# =============================================================================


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
