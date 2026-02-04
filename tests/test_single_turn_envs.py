"""Unified tests for all single-turn gym-v environments.

This module consolidates tests for single-turn Q&A and puzzle environments across
multiple categories: Algorithmic, Puzzles, Perception, Games, Spatial, and Temporal.

All environments follow the multi-agent dictionary interface with max_episode_steps=1.
Tests verify image generation, oracle answer validity, and reward grading for both
correct and incorrect answers.
"""

from __future__ import annotations

from pathlib import Path
import random
import string
from typing import Any
import unittest

import gym_v
from gym_v.core import Observation

# Environment registries organized by benchmark suite

# Environment IDs that were originally from RLVE (use negative rewards for wrong answers)
RLVE_SOURCE_ENVS = {
    "Algorithmic/AdditionTable-v0",
    "Algorithmic/BinaryTreeLeafNumExpectation-v0",
    "Algorithmic/CardColoringCounting-v0",
    "Algorithmic/CirculatingGrid-v0",
    "Algorithmic/CoinSquareGame-v0",
    "Algorithmic/ColoringCounting-v0",
    "Algorithmic/ConvexHull-v0",
    "Algorithmic/FaceRightWay-v0",
    "Algorithmic/FbiBinaryTree-v0",
    "Algorithmic/GraMinimaGame-v0",
    "Algorithmic/GraphContainTreeCounting-v0",
    "Algorithmic/GridBFS-v0",
    "Algorithmic/GridComponent-v0",
    "Algorithmic/GridLocalMinimumCounting-v0",
    "Algorithmic/GridTriangleCounting-v0",
    "Algorithmic/HamiltonianPath-v0",
    "Algorithmic/HamiltonianPathExistence-v0",
    "Algorithmic/LandformGenerationCounting-v0",
    "Algorithmic/LargestConvexPolygon-v0",
    "Algorithmic/LargestRectangleAmongPoints-v0",
    "Algorithmic/LongestPath-v0",
    "Algorithmic/MatrixPermutationBothDiagonalOne-v0",
    "Algorithmic/MatrixPermutationMainDiagonalOne-v0",
    "Algorithmic/MatrixPooling-v0",
    "Algorithmic/MaxGridPathIntersection-v0",
    "Algorithmic/MaximumAchromaticNumber-v0",
    "Algorithmic/MaximumIndependentSetGrid-v0",
    "Algorithmic/MaximumIndependentSetTree-v0",
    "Algorithmic/MaximumWeightMatching-v0",
    "Algorithmic/MinimumChromaticNumber-v0",
    "Algorithmic/MinimumDirectedSpanningTree-v0",
    "Algorithmic/MinimumDominatingSetGrid-v0",
    "Algorithmic/MinimumSpanningTreeCounting-v0",
    "Algorithmic/MinimumWeightedSpanningTree-v0",
    "Algorithmic/MixedGraphEulerianCircuit-v0",
    "Algorithmic/MoneyChargingGame-v0",
    "Algorithmic/MonochromeBlockCounting-v0",
    "Algorithmic/NewNimGame-v0",
    "Algorithmic/Patrol-v0",
    "Algorithmic/PipelineArrangement-v0",
    "Algorithmic/SkaRockGarden-v0",
    "Algorithmic/SmallestCircle-v0",
    "Algorithmic/SpyNetwork-v0",
    "Algorithmic/StoneGame-v0",
    "Algorithmic/StoneIntervalsGame-v0",
    "Algorithmic/SumTriangleArea-v0",
    "Algorithmic/TreeAddOneEdgeDiameter-v0",
    "Algorithmic/TreeCenter-v0",
    "Algorithmic/TreeChangeOneEdgeDiameter-v0",
    "Algorithmic/TreeColoring-v0",
    "Algorithmic/TreeDistanceEqualTriadCounting-v0",
    "Algorithmic/TreeEvenPartitioning-v0",
    "Algorithmic/TreeTopologicalSequenceCounting-v0",
    "Algorithmic/VisibleLine-v0",
    "Algorithmic/WarehouseConstruction-v0",
    "Algorithmic/WeightedBinarytree-v0",
    "Algorithmic/WhackAMole-v0",
    "Puzzles/BinarioNoAdjacencyRequirement-v0",
    "Puzzles/CampsitePuzzle-v0",
    "Puzzles/EightDigitPuzzle-v0",
    "Puzzles/GridParityConstruction-v0",
    "Puzzles/HitoriPuzzle-v0",
    "Puzzles/JugPuzzle-v0",
    "Puzzles/KloBlocks-v0",
    "Puzzles/MagicSquarePuzzle-v0",
    "Puzzles/NinePuzzle-v0",
    "Puzzles/Numbrix-v0",
    "Puzzles/SkyscraperPuzzle-v0",
    "Puzzles/SkyscraperSumPuzzle-v0",
    "Puzzles/TetrisAttack-v0",
    "Puzzles/TwiddlePuzzle-v0",
}

ALGORITHMIC_AND_PUZZLE_ENVS_FROM_RG = {
    "Algorithmic/Arc1D-v0": "arc1_d",
    "Algorithmic/BinaryMatrix-v0": "binary_matrix",
    "Algorithmic/CircuitLogic-v0": "circuit_logic",
    "Algorithmic/GameOfLife-v0": "game_of_life",
    "Puzzles/Kakurasu-v0": "kakurasu",
    "Puzzles/KnightSwap-v0": "knight_swap",
    "Algorithmic/LargestIsland-v0": "largest_island",
    "Puzzles/Maze-v0": "maze",
    "Puzzles/MiniSudoku-v0": "mini_sudoku",
    "Puzzles/NQueens-v0": "n_queens",
    "Algorithmic/RectangleCount-v0": "rectangle_count",
    "Puzzles/RotateMatrix-v0": "rotate_matrix",
    "Algorithmic/RottenOranges-v0": "rotten_oranges",
    "Algorithmic/ShortestPath-v0": "shortest_path",
    "Algorithmic/SpiralMatrix-v0": "spiral_matrix",
    "Puzzles/Survo-v0": "survo",
    "Puzzles/TowerOfHanoi-v0": "tower_of_hanoi",
    "Puzzles/Tsumego-v0": "tsumego",
}

PUZZLE_AND_PERCEPTION_ENVS_FROM_GRL = {
    "Perception/3DReconstruction-QA-v0": "3_d_reconstruction_qa",
    "Puzzles/ChessRanger-QA-v0": "chess_ranger_qa",
    "Puzzles/Freecell-QA-v0": "freecell_qa",
    "Puzzles/Hue-QA-v0": "hue_qa",
    "Puzzles/Jewel2-QA-v0": "jewel2_qa",
    "Puzzles/Klondike-QA-v0": "klondike_qa",
    "Puzzles/LangtonAnt-QA-v0": "langton_ant_qa",
    "Puzzles/Lifegame-QA-v0": "lifegame_qa",
    "Puzzles/MazeGameRL-QA-v0": "maze_qa",
    "Perception/Maze3D-QA-v0": "maze3_d_qa",
    "Puzzles/Minesweeper-QA-v0": "minesweeper_qa",
    "Puzzles/Pacman-QA-v0": "pacman_qa",
    "Puzzles/PyramidChess-QA-v0": "pyramid_chess_qa",
    "Puzzles/RhythmGame-QA-v0": "rhythm_game_qa",
    "Perception/RubiksCube-QA-v0": "rubiks_cube_qa",
    "Puzzles/Snake-QA-v0": "snake_qa",
    "Puzzles/Sokoban-QA-v0": "sokoban_qa",
    "Puzzles/SpaceInvaders-QA-v0": "space_invaders_qa",
    "Puzzles/SpiderSolitaire-QA-v0": "spider_solitaire_qa",
    "Puzzles/StarBattle-QA-v0": "star_battle_qa",
    "Puzzles/Sudoku-QA-v0": "sudoku_qa",
    "Puzzles/Tangram-QA-v0": "tangram_qa",
    "Puzzles/Tents-QA-v0": "tents_qa",
    "Puzzles/Tetris-QA-v0": "tetris_qa",
    "Puzzles/TicTacToe-QA-v0": "tic_tac_toe_qa",
    "Puzzles/TuringMachine2d-QA-v0": "turing_machine2d_qa",
    "Puzzles/UltraTicTacToe-QA-v0": "ultra_tic_tac_toe_qa",
    "Puzzles/WordSearch-QA-v0": "word_search_qa",
    "Puzzles/Zuma-QA-v0": "zuma_qa",
}

PERCEPTION_ENVS = {
    "Perception/ChartToTable-v0": "chart_to_table",
    "Perception/ContourPlot-v0": "contour_plot",
    "Perception/DAGToTopoOrder-v0": "dag_to_topo_order",
    "Perception/FlowNetwork-v0": "flow_network",
    "Perception/FunctionGraph-v0": "function_graph",
    "Perception/GraphToAdjacency-v0": "graph_to_adjacency",
    "Perception/GraphToMST-v0": "graph_to_mst",
    "Perception/ParametricCurve-v0": "parametric_curve",
    "Perception/PolarPlot-v0": "polar_plot",
    "Perception/TreeToTraversal-v0": "tree_to_traversal",
    "Perception/VectorField-v0": "vector_field",
}

PUZZLE_ENVS_FROM_VGRP = {
    "Puzzles/Battleships-v0": "battleships",
    "Puzzles/Binairo-v0": "binairo",
    "Puzzles/Futoshiki-v0": "futoshiki",
    "Puzzles/Hitori-v0": "hitori",
    "Puzzles/Renzoku-v0": "renzoku",
    "Puzzles/StarBattle-v0": "star_battle",
    "Puzzles/Thermometers-v0": "thermometers",
}

PERCEPTION_ENVS_FROM_SPHINX = {
    "Perception/OddOneOut-v0": "odd_one_out",
    "Perception/OddOneOutPoly-v0": "odd_one_out_poly",
    "Perception/SequenceCompletion-v0": "sequence_completion",
    "Perception/SequenceCompletionPoly-v0": "sequence_completion_poly",
    "Perception/SymmetryFill-v0": "symmetry_fill",
    "Perception/SymmetryFillPoly-v0": "symmetry_fill_poly",
    "Perception/TransformResult-v0": "transform_result",
    "Perception/TransformResultPoly-v0": "transform_result_poly",
}

ALGORITHMIC_AND_PUZZLE_ENVS_FROM_RLVE = {
    "Algorithmic/AdditionTable-v0": "addition_table",
    "Algorithmic/BinaryTreeLeafNumExpectation-v0": "binary_tree_leaf_num_expectation",
    "Puzzles/BinarioNoAdjacencyRequirement-v0": "binario_no_adjacency_requirement",
    "Algorithmic/FbiBinaryTree-v0": "fbi_binary_tree",
    "Puzzles/CampsitePuzzle-v0": "campsite_puzzle",
    "Algorithmic/CardColoringCounting-v0": "card_coloring_counting",
    "Algorithmic/CirculatingGrid-v0": "circulating_grid",
    "Algorithmic/CoinSquareGame-v0": "coin_square_game",
    "Algorithmic/ColoringCounting-v0": "coloring_counting",
    "Algorithmic/ConvexHull-v0": "convex_hull",
    "Puzzles/EightDigitPuzzle-v0": "eight_digit_puzzle",
    "Algorithmic/FaceRightWay-v0": "face_right_way",
    "Algorithmic/GraMinimaGame-v0": "gra_minima_game",
    "Algorithmic/GraphContainTreeCounting-v0": "graph_contain_tree_counting",
    "Algorithmic/GridBFS-v0": "grid_bfs",
    "Algorithmic/GridComponent-v0": "grid_component",
    "Algorithmic/GridLocalMinimumCounting-v0": "grid_local_minimum_counting",
    "Puzzles/GridParityConstruction-v0": "grid_parity_construction",
    "Algorithmic/GridTriangleCounting-v0": "grid_triangle_counting",
    "Algorithmic/HamiltonianPath-v0": "hamiltonian_path",
    "Algorithmic/HamiltonianPathExistence-v0": "hamiltonian_path_existence",
    "Puzzles/HitoriPuzzle-v0": "hitori_puzzle",
    "Puzzles/JugPuzzle-v0": "jug_puzzle",
    "Puzzles/KloBlocks-v0": "klo_blocks",
    "Algorithmic/LandformGenerationCounting-v0": "landform_generation_counting",
    "Algorithmic/LargestConvexPolygon-v0": "largest_convex_polygon",
    "Algorithmic/LargestRectangleAmongPoints-v0": "largest_rectangle_among_points",
    "Puzzles/SkyscraperPuzzle-v0": "skyscraper_puzzle",
    "Puzzles/SkyscraperSumPuzzle-v0": "skyscraper_sum_puzzle",
    "Algorithmic/SumTriangleArea-v0": "sum_triangle_area",
    "Algorithmic/LongestPath-v0": "longest_path",
    "Algorithmic/MaximumAchromaticNumber-v0": "maximum_achromatic_number",
    "Algorithmic/MaximumIndependentSetGrid-v0": "maximum_independent_set_grid",
    "Algorithmic/MaximumIndependentSetTree-v0": "maximum_independent_set_tree",
    "Algorithmic/MaximumWeightMatching-v0": "maximum_weight_matching",
    "Algorithmic/MinimumChromaticNumber-v0": "minimum_chromatic_number",
    "Algorithmic/MinimumDirectedSpanningTree-v0": "minimum_directed_spanning_tree",
    "Algorithmic/MinimumDominatingSetGrid-v0": "minimum_dominating_set_grid",
    "Algorithmic/MinimumSpanningTreeCounting-v0": "minimum_spanning_tree_counting",
    "Algorithmic/MinimumWeightedSpanningTree-v0": "minimum_weighted_spanning_tree",
    "Algorithmic/MixedGraphEulerianCircuit-v0": "mixed_graph_eulerian_circuit",
    "Algorithmic/MonochromeBlockCounting-v0": "monochrome_block_counting",
    "Puzzles/NinePuzzle-v0": "nine_puzzle",
    "Puzzles/Numbrix-v0": "numbrix",
    "Algorithmic/PipelineArrangement-v0": "pipeline_arrangement",
    "Puzzles/MagicSquarePuzzle-v0": "magic_square_puzzle",
    "Algorithmic/MatrixPermutationBothDiagonalOne-v0": "matrix_permutation_both_diagonal_one",
    "Algorithmic/MatrixPermutationMainDiagonalOne-v0": "matrix_permutation_main_diagonal_one",
    "Algorithmic/MatrixPooling-v0": "matrix_pooling",
    "Algorithmic/MaxGridPathIntersection-v0": "max_grid_path_intersection",
    "Algorithmic/MoneyChargingGame-v0": "money_charging_game",
    "Algorithmic/SmallestCircle-v0": "smallest_circle",
    "Algorithmic/TreeCenter-v0": "tree_center",
    "Algorithmic/TreeAddOneEdgeDiameter-v0": "tree_add_one_edge_diameter",
    "Algorithmic/TreeChangeOneEdgeDiameter-v0": "tree_change_one_edge_diameter",
    "Algorithmic/TreeColoring-v0": "tree_coloring",
    "Algorithmic/TreeDistanceEqualTriadCounting-v0": "tree_distance_equal_triad_counting",
    "Algorithmic/TreeEvenPartitioning-v0": "tree_even_partitioning",
    "Algorithmic/TreeTopologicalSequenceCounting-v0": "tree_topological_sequence_counting",
    "Puzzles/TetrisAttack-v0": "tetris_attack",
    "Puzzles/TwiddlePuzzle-v0": "twiddle_puzzle",
    "Algorithmic/WarehouseConstruction-v0": "warehouse_construction",
    "Algorithmic/WeightedBinarytree-v0": "weighted_binarytree",
    "Algorithmic/WhackAMole-v0": "whack_a_mole",
    "Algorithmic/NewNimGame-v0": "new_nim_game",
    "Algorithmic/Patrol-v0": "patrol",
    "Algorithmic/StoneGame-v0": "stone_game",
    "Algorithmic/StoneIntervalsGame-v0": "stone_intervals_game",
    "Algorithmic/VisibleLine-v0": "visible_line",
    "Algorithmic/SkaRockGarden-v0": "ska_rock_garden",
    "Algorithmic/SpyNetwork-v0": "spy_network",
}

# Environments that use partial credit scoring (from reasoning-gym library)
# These environments give partial scores based on correctness ratio, not strict 0/1
PARTIAL_CREDIT_ENVS = {
    # Grid-based environments with cell-by-cell scoring
    "Puzzles/MiniSudoku-v0": {
        "reason": "4x4 grid, scores by correct cells / 16",
        "max_wrong_reward": 0.99,  # Allow up to 99% partial credit
    },
    # Substring matching environments
    "Puzzles/RotateMatrix-v0": {
        "reason": "Substring matching: len(correct) / len(answer)",
        "max_wrong_reward": 0.99,
    },
    # Format-based partial credit
    "Puzzles/Tsumego-v0": {
        "reason": "Go coordinates: 0.05 for valid format, 0.01 otherwise",
        "max_wrong_reward": 0.1,  # Only allow small partial credit for format
    },
    # Environments that accept multiple valid solutions
    "Puzzles/StarBattle-v0": {
        "reason": "Accepts any solution satisfying constraints; invalid chars normalize to 'e'",
        "max_wrong_reward": 1.0,  # Allow full credit for alternative valid solutions
        "allow_alternative_solutions": True,
    },
    "Puzzles/Thermometers-v0": {
        "reason": "Accepts any solution satisfying constraints; invalid chars normalize to 'e'",
        "max_wrong_reward": 1.0,  # Allow full credit for alternative valid solutions
        "allow_alternative_solutions": True,
    },
    # RLVE puzzle with power-based scoring
    "Puzzles/TwiddlePuzzle-v0": {
        "reason": "Grid transformation puzzle: scores by (matching_cells / total_cells)^5",
        "max_wrong_reward": 0.99,  # Allow up to 99% partial credit
    },
    # RLVE optimization problems with multiple valid solutions
    "Algorithmic/CirculatingGrid-v0": {
        "reason": "Optimization puzzle: minimizes cell changes to create circulation, scores by (gold/answer)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/MinimumDominatingSetGrid-v0": {
        "reason": "Optimization puzzle: minimizes total cost of dominating set, scores by (gold/answer)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/LargestConvexPolygon-v0": {
        "reason": "Optimization puzzle: maximizes convex polygon size, scores by (answer/gold)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/LargestRectangleAmongPoints-v0": {
        "reason": "Optimization puzzle: maximizes rectangle area, scores by (answer/gold)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/MaximumIndependentSetTree-v0": {
        "reason": "Optimization puzzle: maximizes total weight of independent set in tree, scores by (answer/gold)^3",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/MaximumWeightMatching-v0": {
        "reason": "Optimization puzzle: maximizes total weight of matching, scores by (answer/gold)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/MinimumWeightedSpanningTree-v0": {
        "reason": "Optimization puzzle: minimizes weighted depth of spanning tree, scores by (gold/answer)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/TreeAddOneEdgeDiameter-v0": {
        "reason": "Optimization puzzle: minimizes tree diameter by adding edge, scores by (gold/answer)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/WarehouseConstruction-v0": {
        "reason": "Optimization puzzle: minimizes warehouse + transport costs, scores by (gold/answer)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/WeightedBinarytree-v0": {
        "reason": "Optimization puzzle: maximizes binary tree score, scores by (answer/gold)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Puzzles/TetrisAttack-v0": {
        "reason": "Optimization puzzle: minimizes swaps to clear array, scores by (gold/answer)^5",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
    "Algorithmic/SpyNetwork-v0": {
        "reason": "Optimization puzzle: minimizes vertex cover cost in directed graph, scores by (gold/answer)^3",
        "max_wrong_reward": 1.0,  # Allow full credit for any valid optimal solution
        "allow_alternative_solutions": True,
    },
}


class TestSingleTurnEnvironments(unittest.TestCase):
    """Unified test suite for all single-turn gym-v environments.

    Tests verify:
    1. Environment creation and reset
    2. Image generation and saving
    3. Oracle answer retrieval
    4. Reward grading for correct answers (expect 1.0)
    5. Reward grading for wrong answers:
       - Empty string ""
       - Perturbed correct answer
    6. Multi-seed stability
    """

    def _get_output_dir(self, env_id: str) -> Path:
        """Get output directory for environment test artifacts.

        Args:
            env_id: Environment ID (e.g., "ReasoningGym/MMLU-v0")

        Returns:
            Path to output directory
        """
        suite, name = env_id.split("/")
        name_clean = name.replace("-v0", "")
        snake_name = "".join(
            f"_{c.lower()}" if c.isupper() else c for c in name_clean
        ).lstrip("_")
        return (
            Path(__file__).resolve().parent
            / f"test_output_{suite.lower()}_{snake_name}"
        )

    def _setup_output_dir(self, output_dir: Path) -> None:
        """Create or clean output directory.

        Args:
            output_dir: Directory to setup
        """
        if output_dir.exists():
            for p in output_dir.glob("*"):
                if p.is_file():
                    p.unlink()
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

    def _get_oracle_answer(self, env: Any, info: dict[str, Any]) -> str:
        """Retrieve oracle answer from environment or info dict.

        Different benchmark suites store oracle answers in different locations:
        - ReasoningGym: env.get_wrapper_attr("_oracle_answer")
        - RLVE: info["reference_answer"]
        - Others: info["oracle_answer"]

        Args:
            env: The gym environment
            info: Info dictionary from reset/step

        Returns:
            Oracle answer string
        """

        def _normalize_oracle(value: Any) -> str | None:
            if value is None:
                return None
            if isinstance(value, str):
                return value
            try:
                import numpy as np

                if isinstance(value, np.generic):
                    return str(value.item())
            except Exception:
                pass
            if isinstance(value, list | tuple):
                if all(isinstance(row, list | tuple) for row in value):
                    return "\n".join(" ".join(map(str, row)) for row in value)
                return " ".join(map(str, value))
            return str(value)

        # Try wrapper attribute first (ReasoningGym)
        try:
            oracle = env.get_wrapper_attr("_oracle_answer")
            oracle = _normalize_oracle(oracle)
            if oracle:
                return oracle
        except (AttributeError, KeyError):
            pass

        # Try info dict (most common)
        oracle = _normalize_oracle(info.get("oracle_answer"))
        if oracle:
            return oracle

        # Try reference_answer (RLVE)
        oracle = _normalize_oracle(info.get("reference_answer"))
        if oracle:
            return oracle

        raise ValueError(f"Could not find oracle answer in env or info: {info.keys()}")

    def _perturb_answer(self, answer: str) -> str:
        """Create a perturbed version of the correct answer.

        Applies random perturbation to create an incorrect but non-empty answer:
        - If multi-choice format like "(a)", change to different option
        - Otherwise, randomly modify 1-3 characters

        Args:
            answer: Correct answer string

        Returns:
            Perturbed answer string
        """
        if not answer:
            return "WRONG"

        # Handle multi-choice format: (a), (b), etc.
        if len(answer) == 3 and answer[0] == "(" and answer[2] == ")":
            choices = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]
            other_choices = [c for c in choices if c != answer]
            return random.choice(other_choices)

        # For other formats, randomly perturb the string
        answer_list = list(answer)
        num_changes = min(random.randint(1, 3), len(answer_list))

        for _ in range(num_changes):
            idx = random.randint(0, len(answer_list) - 1)
            # Replace with random alphanumeric character
            answer_list[idx] = random.choice(string.ascii_letters + string.digits)

        perturbed = "".join(answer_list)

        # Ensure it's actually different
        if perturbed == answer:
            return answer + "_WRONG"

        return perturbed

    def _test_env(self, env_id: str, env_name: str) -> None:
        """Test a single environment comprehensively.

        Args:
            env_id: Environment ID for gym_v.make()
            env_name: Human-readable environment name
        """
        output_dir = self._get_output_dir(env_id)
        self._setup_output_dir(output_dir)

        test_seed = random.randint(0, 9999)
        print(f"\n[{env_id}] Using random seed: {test_seed}")

        env = gym_v.make(env_id)

        # Reset environment
        obs_dict, info_dict = env.reset(seed=test_seed)

        # Extract agent_0 data (all single-turn envs use agent_0)
        agent_id = "agent_0"
        self.assertIn(agent_id, obs_dict, f"{env_id}: agent_0 not in obs_dict")
        self.assertIn(agent_id, info_dict, f"{env_id}: agent_0 not in info_dict")

        obs: Observation = obs_dict[agent_id]
        info = info_dict[agent_id]

        # Test 1: Save image
        self.assertIsNotNone(obs.image, f"{env_id}: obs.image is None")
        obs.image.save(output_dir / "0_reset.png")

        # Test 2: Get oracle answer
        oracle = self._get_oracle_answer(env, info)
        self.assertIsInstance(oracle, str, f"{env_id}: oracle is not string")
        self.assertGreater(len(oracle), 0, f"{env_id}: oracle is empty")

        # Print diagnostic info
        print("\n" + "=" * 80)
        print(f"[{env_id}] SEED: {test_seed}")
        print(f"[{env_id}] DESCRIPTION:")
        desc = env.description[:500] if len(env.description) > 500 else env.description
        print(desc)
        print(f"\n[{env_id}] OBS.TEXT:")
        text = obs.text or "No text"
        print(text[:500] if len(text) > 500 else text)
        print(f"\n[{env_id}] ORACLE ANSWER:")
        print(oracle[:300] + "..." if len(oracle) > 300 else oracle)
        print("=" * 80 + "\n")

        # Test 3: Verify correct answer reward
        action_dict = {agent_id: oracle}
        _, reward_dict, terminated_dict, _, _ = env.step(action_dict)

        self.assertIn(agent_id, reward_dict)
        self.assertIn(agent_id, terminated_dict)
        self.assertTrue(
            terminated_dict[agent_id], f"{env_id}: not terminated after step"
        )
        self.assertIsInstance(reward_dict[agent_id], float)

        # For optimization environments with alternative solutions, skip exact reward check
        if env_id in PARTIAL_CREDIT_ENVS and PARTIAL_CREDIT_ENVS[env_id].get(
            "allow_alternative_solutions", False
        ):
            # Just verify reward is positive for valid solutions
            self.assertGreater(
                reward_dict[agent_id],
                0.0,
                f"{env_id}: Expected positive reward for valid solution, got {reward_dict[agent_id]}",
            )
        else:
            self.assertAlmostEqual(
                reward_dict[agent_id],
                1.0,
                places=6,
                msg=f"{env_id}: Expected reward 1.0 for correct answer, got {reward_dict[agent_id]}",
            )

        # Test 4: Verify empty string reward (should be 0.0 or negative)
        obs_dict, info_dict = env.reset(seed=test_seed)
        action_empty = {agent_id: ""}
        _, reward_empty, terminated_empty, _, _ = env.step(action_empty)

        self.assertTrue(terminated_empty[agent_id])
        self.assertIsInstance(reward_empty[agent_id], float)

        # RLVE environments return negative rewards for wrong answers
        if env_id in RLVE_SOURCE_ENVS:
            self.assertLess(
                reward_empty[agent_id],
                0.0,
                f"{env_id}: Expected negative reward for empty answer",
            )
        else:
            self.assertEqual(
                reward_empty[agent_id],
                0.0,
                f"{env_id}: Expected reward 0.0 for empty answer, got {reward_empty[agent_id]}",
            )

        # Test 5: Verify perturbed answer reward
        obs_dict, info_dict = env.reset(seed=test_seed)
        info_reset = info_dict[agent_id]
        oracle_reset = self._get_oracle_answer(env, info_reset)

        perturbed = self._perturb_answer(oracle_reset)
        action_perturbed = {agent_id: perturbed}
        _, reward_perturbed, terminated_perturbed, _, _ = env.step(action_perturbed)

        self.assertTrue(terminated_perturbed[agent_id])
        self.assertIsInstance(reward_perturbed[agent_id], float)

        # Check reward based on environment type
        if env_id in RLVE_SOURCE_ENVS:
            # RLVE environments return negative rewards for wrong answers
            self.assertLess(
                reward_perturbed[agent_id],
                0.0,
                f"{env_id}: Expected negative reward for perturbed answer '{perturbed}'",
            )
        elif env_id in PARTIAL_CREDIT_ENVS:
            # Partial credit environments from reasoning-gym
            # These give scores based on correctness ratio, not strict 0/1
            config = PARTIAL_CREDIT_ENVS[env_id]
            max_allowed = config["max_wrong_reward"]
            allow_alternative_solutions = config.get(
                "allow_alternative_solutions", False
            )

            # For environments that don't accept alternative solutions,
            # perturbed answer should not get full credit
            if not allow_alternative_solutions:
                self.assertLess(
                    reward_perturbed[agent_id],
                    1.0,
                    f"{env_id}: Perturbed answer should not get full credit (got {reward_perturbed[agent_id]})",
                )

            # Should not exceed the maximum allowed partial credit
            self.assertLessEqual(
                reward_perturbed[agent_id],
                max_allowed,
                f"{env_id}: Perturbed answer reward {reward_perturbed[agent_id]} exceeds max {max_allowed}. "
                f"Reason: {config['reason']}. Perturbed: '{perturbed}'",
            )
        else:
            # Standard environments expect 0.0 for wrong answers
            self.assertEqual(
                reward_perturbed[agent_id],
                0.0,
                f"{env_id}: Expected reward 0.0 for perturbed answer '{perturbed}', got {reward_perturbed[agent_id]}",
            )

        # Test 6: Multi-seed stability
        print(f"[{env_id}] Testing with 3 additional seeds...")
        for i in range(3):
            seed = random.randint(0, 9999)
            obs_test_dict, info_test_dict = env.reset(seed=seed)

            obs_test = obs_test_dict[agent_id]
            info_test = info_test_dict[agent_id]

            # Save image
            self.assertIsNotNone(obs_test.image, f"{env_id}: image None (seed={seed})")
            obs_test.image.save(output_dir / f"{i + 1}_seed_{seed}.png")

            # Get oracle
            oracle_test = self._get_oracle_answer(env, info_test)
            self.assertIsNotNone(oracle_test, f"{env_id}: oracle None (seed={seed})")
            self.assertIsInstance(oracle_test, str)
            self.assertGreater(len(oracle_test), 0)

            # Verify correct answer gives reward 1.0 (or positive for optimization envs)
            _, reward_test_dict, _, _, _ = env.step({agent_id: oracle_test})
            if env_id in PARTIAL_CREDIT_ENVS and PARTIAL_CREDIT_ENVS[env_id].get(
                "allow_alternative_solutions", False
            ):
                self.assertGreater(
                    reward_test_dict[agent_id],
                    0.0,
                    msg=f"{env_id}: Expected positive reward (seed={seed})",
                )
            else:
                self.assertAlmostEqual(
                    reward_test_dict[agent_id],
                    1.0,
                    places=6,
                    msg=f"{env_id}: Expected reward 1.0 (seed={seed})",
                )

            print(f"  ✓ Seed {seed}: Generated valid puzzle with oracle answer")

        env.close()
        print(f"✅ {env_id}: All tests passed (primary_seed={test_seed})")


def _make_test_method(env_id: str, env_name: str):
    """Factory function to dynamically create test methods.

    Args:
        env_id: Environment ID
        env_name: Environment name for test method naming

    Returns:
        Test method function
    """

    def test_method(self):
        self._test_env(env_id, env_name)

    test_method.__name__ = f"test_{env_name}"
    test_method.__doc__ = f"Test {env_id} environment."
    return test_method


# Dynamically generate test methods for all environments
ALL_ENVS = {
    **ALGORITHMIC_AND_PUZZLE_ENVS_FROM_RG,
    **PUZZLE_AND_PERCEPTION_ENVS_FROM_GRL,
    **PERCEPTION_ENVS,
    **PUZZLE_ENVS_FROM_VGRP,
    **PERCEPTION_ENVS_FROM_SPHINX,
    **ALGORITHMIC_AND_PUZZLE_ENVS_FROM_RLVE,
}

for _env_id, _env_name in ALL_ENVS.items():
    _test_method = _make_test_method(_env_id, _env_name)
    setattr(TestSingleTurnEnvironments, _test_method.__name__, _test_method)


if __name__ == "__main__":
    unittest.main()
