"""Parameter controllers for RLVE environments.

Each controller maps difficulty levels to environment-specific parameters.
Difficulty 0 is the easiest setting, with parameters increasing progressively.
"""

from __future__ import annotations

from typing import Any

from gym_v.utils.parameter_controller import (
    ParameterController,
    linear_scale_tight,
    tight_index,
)


class RLVEDefaultController(ParameterController):
    """Default controller for environments without specific mappings."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {}


class RLVENumbrixController(ParameterController):
    """Controller for Numbrix puzzle difficulty.

    Difficulty progression:
    - 0-3: Increase grid size from 2x2 to 5x5
    - 4-8: Increase sparsity from 0.3 to 0.5 at grid size 6
    - 9+: Continue increasing grid size and sparsity
    """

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
        # For difficulty > 11, continue pattern manually or cap?
        # Let's cap at last option for simplicity and strict "tight" mapping
        return tight_index(difficulty, options)


class RLVEBinarioNoAdjacencyRequirementController(ParameterController):
    """Controller for BinarioNoAdjacencyRequirement."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        # Tightly mapped progression: size 2->6, then sparsity 0.3->0.7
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
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_m_n": int(linear_scale_tight(difficulty, 2, 6, 1))}


class RLVECirculatingGridController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_r_c": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEGridBFSController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEGridComponentController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEGridLocalMinimumCountingController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVEHitoriPuzzleController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 4, 8, 1))}


class RLVEKloBlocksController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 6, 1))}


class RLVENinePuzzleController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 2, 4, 1))}


class RLVESkyscraperPuzzleController(ParameterController):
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
        # Phase 1: Increase N
        for n in range(min_n, max_n + 1):
            options.append({"max_n": n, "edge_density": min_density})

        # Phase 2: Increase density at max N
        # 10 steps to max density
        density_step = (max_density - min_density) / 10
        current_density = min_density + density_step
        while current_density <= max_density:
            options.append({"max_n": max_n, "edge_density": current_density})
            current_density += density_step

        return tight_index(difficulty, options)


class RLVEColoringCountingController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEGraphContainTreeCountingController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEGraphIsomorphismController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 12, min_density=0.2, max_density=0.5
        )


class RLVEHamiltonianPathController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVELongestPathController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEMaximumCliqueController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEMaximumAchromaticNumberController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 10)


class RLVEMaximumWeightMatchingController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEMinimumChromaticNumberController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 10)


class RLVETreeBaseController(ParameterController):
    """Base controller logic for tree environments."""

    @staticmethod
    def _get_tree_params(difficulty: int, min_n: int, max_n: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, min_n, max_n, 1))}


class RLVEBinaryTreeLeafNumExpectationController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVEFbiBinaryTreeController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 2, 6)


class RLVETreeCenterController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVETreeColoringController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVETreeAddOneEdgeDiameterController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVETreeChangeOneEdgeDiameterController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 20)


class RLVETreeEvenPartitioningController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 4, 16)


class RLVEPatrolController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 15)


class RLVEEightDigitPuzzleController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"steps": int(linear_scale_tight(difficulty, 3, 25, 2))}


class RLVEAdditionTableController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"min_n": 3, "max_n": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEFaceRightWayController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 15, 1))}


class RLVECoinSquareGameController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEConvexHullController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 5, 20, 1))}


class RLVECardColoringCountingController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEGraMinimaGameController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEGridParityConstructionController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEMatrixPoolingController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVEGridTriangleCountingController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVEStoneIntervalsGameController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 3, 15, 1))}


class RLVEStoneGameController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_sum": int(linear_scale_tight(difficulty, 10, 50, 1))}


class RLVENewNimGameController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVELargestRectangleAmongPointsController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVESumTriangleAreaController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 3, 12, 1))}


class RLVEVisibleLineController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 3, 12, 1))}


class RLVEMonochromeBlockCountingController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_a_b": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEWarehouseConstructionController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 3, 12, 1))}


class RLVELargestConvexPolygonController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n_points": int(linear_scale_tight(difficulty, 5, 20, 1))}


class RLVESmallestCircleController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n_points": int(linear_scale_tight(difficulty, 5, 20, 1))}


class RLVESpyNetworkController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 15, min_density=0.3, max_density=0.7
        )


class RLVEMinimumSpanningTreeCountingController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 12, min_density=0.3, max_density=0.6
        )


class RLVEMinimumWeightedSpanningTreeController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 12, min_density=0.3, max_density=0.6
        )


class RLVESumManhattanCurvedSurfaceController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"min_n": 10, "max_n": int(linear_scale_tight(difficulty, 30, 100, 1))}


class RLVEHamiltonianPathExistenceController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(difficulty, 4, 12)


class RLVEMinimumDirectedSpanningTreeController(RLVEGraphBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVEGraphBaseController._get_graph_params(
            difficulty, 4, 12, min_density=0.3, max_density=0.6
        )


class RLVEMixedGraphEulerianCircuitController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEMaximumIndependentSetTreeController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 15)


class RLVETreeDistanceEqualTriadCountingController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 15)


class RLVETreeTopologicalSequenceCountingController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 5, 15)


class RLVEWeightedBinarytreeController(RLVETreeBaseController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return RLVETreeBaseController._get_tree_params(difficulty, 4, 12)


class RLVEMaximumIndependentSetGridController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEMinimumDominatingSetGridController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEWhackAMoleController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n_m": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVETwiddlePuzzleController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"steps": int(linear_scale_tight(difficulty, 2, 15, 1))}


class RLVELandformGenerationCountingController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVETetrisAttackController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVESkaRockGardenController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEPipelineArrangementController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_n": int(linear_scale_tight(difficulty, 4, 12, 1))}


class RLVEMoneyChargingGameController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVEJugPuzzleController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_capacity_multiple": int(linear_scale_tight(difficulty, 5, 15, 1))}


class RLVEMatrixPermutationMainDiagonalOneController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEMatrixPermutationBothDiagonalOneController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"N": int(linear_scale_tight(difficulty, 3, 8, 1))}


class RLVEMatrixRmqCountingController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"H_W_range": int(linear_scale_tight(difficulty, 2, 5, 1))}


class RLVEMaxGridPathIntersectionController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 3, 10, 1))}


class RLVESkyscraperSumPuzzleController(ParameterController):
    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"n": int(linear_scale_tight(difficulty, 3, 7, 1))}


def get_controller_for_env(
    env_class_name: str,
) -> type[ParameterController]:
    """Get the appropriate controller class for an RLVE environment.

    Args:
        env_class_name: Name of the environment class.

    Returns:
        ParameterController class. Returns RLVEDefaultController if
        no specific controller is configured.
    """
    controllers = {
        "RLVENumbrixEnv": RLVENumbrixController,
        "RLVEBinarioNoAdjacencyRequirementEnv": RLVEBinarioNoAdjacencyRequirementController,
        "RLVECampsitePuzzleEnv": RLVECampsitePuzzleController,
        "RLVEMagicSquarePuzzleEnv": RLVEMagicSquarePuzzleController,
        "RLVEBlockImageEnv": RLVEBlockImageController,
        "RLVECirculatingGridEnv": RLVECirculatingGridController,
        "RLVEGridBFSEnv": RLVEGridBFSController,
        "RLVEGridComponentEnv": RLVEGridComponentController,
        "RLVEGridLocalMinimumCountingEnv": RLVEGridLocalMinimumCountingController,
        "RLVEHitoriPuzzleEnv": RLVEHitoriPuzzleController,
        "RLVEKloBlocksEnv": RLVEKloBlocksController,
        "RLVENinePuzzleEnv": RLVENinePuzzleController,
        "RLVESkyscraperPuzzleEnv": RLVESkyscraperPuzzleController,
        "RLVEColoringCountingEnv": RLVEColoringCountingController,
        "RLVEGraphContainTreeCountingEnv": RLVEGraphContainTreeCountingController,
        "RLVEGraphIsomorphismEnv": RLVEGraphIsomorphismController,
        "RLVEHamiltonianPathEnv": RLVEHamiltonianPathController,
        "RLVELongestPathEnv": RLVELongestPathController,
        "RLVEMaximumCliqueEnv": RLVEMaximumCliqueController,
        "RLVEMaximumAchromaticNumberEnv": RLVEMaximumAchromaticNumberController,
        "RLVEMaximumWeightMatchingEnv": RLVEMaximumWeightMatchingController,
        "RLVEMinimumChromaticNumberEnv": RLVEMinimumChromaticNumberController,
        "RLVEBinaryTreeLeafNumExpectationEnv": RLVEBinaryTreeLeafNumExpectationController,
        "RLVEFbiBinaryTreeEnv": RLVEFbiBinaryTreeController,
        "RLVETreeCenterEnv": RLVETreeCenterController,
        "RLVETreeColoringEnv": RLVETreeColoringController,
        "RLVETreeAddOneEdgeDiameterEnv": RLVETreeAddOneEdgeDiameterController,
        "RLVETreeChangeOneEdgeDiameterEnv": RLVETreeChangeOneEdgeDiameterController,
        "RLVETreeEvenPartitioningEnv": RLVETreeEvenPartitioningController,
        "RLVEPatrolEnv": RLVEPatrolController,
        "RLVEEightDigitPuzzleEnv": RLVEEightDigitPuzzleController,
        "RLVEAdditionTableEnv": RLVEAdditionTableController,
        "RLVEFaceRightWayEnv": RLVEFaceRightWayController,
        "RLVECoinSquareGameEnv": RLVECoinSquareGameController,
        "RLVEConvexHullEnv": RLVEConvexHullController,
        "RLVECardColoringCountingEnv": RLVECardColoringCountingController,
        "RLVEGraMinimaGameEnv": RLVEGraMinimaGameController,
        "RLVEGridParityConstructionEnv": RLVEGridParityConstructionController,
        "RLVEMatrixPoolingEnv": RLVEMatrixPoolingController,
        "RLVEGridTriangleCountingEnv": RLVEGridTriangleCountingController,
        "RLVEStoneIntervalsGameEnv": RLVEStoneIntervalsGameController,
        "RLVEStoneGameEnv": RLVEStoneGameController,
        "RLVENewNimGameEnv": RLVENewNimGameController,
        "RLVELargestRectangleAmongPointsEnv": RLVELargestRectangleAmongPointsController,
        "RLVESumTriangleAreaEnv": RLVESumTriangleAreaController,
        "RLVEVisibleLineEnv": RLVEVisibleLineController,
        "RLVEMonochromeBlockCountingEnv": RLVEMonochromeBlockCountingController,
        "RLVEWarehouseConstructionEnv": RLVEWarehouseConstructionController,
        "RLVELargestConvexPolygonEnv": RLVELargestConvexPolygonController,
        "RLVESmallestCircleEnv": RLVESmallestCircleController,
        "RLVESpyNetworkEnv": RLVESpyNetworkController,
        "RLVEMinimumSpanningTreeCountingEnv": RLVEMinimumSpanningTreeCountingController,
        "RLVEMinimumWeightedSpanningTreeEnv": RLVEMinimumWeightedSpanningTreeController,
        "RLVESumManhattanCurvedSurfaceEnv": RLVESumManhattanCurvedSurfaceController,
        "RLVEHamiltonianPathExistenceEnv": RLVEHamiltonianPathExistenceController,
        "RLVEMinimumDirectedSpanningTreeEnv": RLVEMinimumDirectedSpanningTreeController,
        "RLVEMixedGraphEulerianCircuitEnv": RLVEMixedGraphEulerianCircuitController,
        "RLVEMaximumIndependentSetTreeEnv": RLVEMaximumIndependentSetTreeController,
        "RLVETreeDistanceEqualTriadCountingEnv": RLVETreeDistanceEqualTriadCountingController,
        "RLVETreeTopologicalSequenceCountingEnv": RLVETreeTopologicalSequenceCountingController,
        "RLVEWeightedBinarytreeEnv": RLVEWeightedBinarytreeController,
        "RLVEMaximumIndependentSetGridEnv": RLVEMaximumIndependentSetGridController,
        "RLVEMinimumDominatingSetGridEnv": RLVEMinimumDominatingSetGridController,
        "RLVEWhackAMoleEnv": RLVEWhackAMoleController,
        "RLVETwiddlePuzzleEnv": RLVETwiddlePuzzleController,
        "RLVELandformGenerationCountingEnv": RLVELandformGenerationCountingController,
        "RLVETetrisAttackEnv": RLVETetrisAttackController,
        "RLVESkaRockGardenEnv": RLVESkaRockGardenController,
        "RLVEPipelineArrangementEnv": RLVEPipelineArrangementController,
        "RLVEMoneyChargingGameEnv": RLVEMoneyChargingGameController,
        "RLVEJugPuzzleEnv": RLVEJugPuzzleController,
        "RLVEMatrixPermutationMainDiagonalOneEnv": RLVEMatrixPermutationMainDiagonalOneController,
        "RLVEMatrixPermutationBothDiagonalOneEnv": RLVEMatrixPermutationBothDiagonalOneController,
        "RLVEMatrixRmqCountingEnv": RLVEMatrixRmqCountingController,
        "RLVEMaxGridPathIntersectionEnv": RLVEMaxGridPathIntersectionController,
        "RLVESkyscraperSumPuzzleEnv": RLVESkyscraperSumPuzzleController,
    }

    return controllers.get(env_class_name, RLVEDefaultController)
