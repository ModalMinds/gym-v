"""Registers the internal gym-v envs then loads the env plugins for module using the entry point."""

from gym_v.envs.registration import register

# ============================================================
# Single Turn
# ============================================================

# --- Algorithmic (68 environments) ---

register(
    id="Algorithmic/AdditionTable-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.matrix.addition_table:AdditionTableEnv",
    max_episode_steps=1,
    kwargs=dict(
        min_n=3,
        max_n=10,
        num_players=1,
    ),
)

register(
    id="Algorithmic/Arc1D-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.arc_1d:Arc1DEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=28,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/BinaryMatrix-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.matrix.binary_matrix:BinaryMatrixEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=40,
        padding=20,
        num_players=1,
    ),
)

register(
    id="Algorithmic/BinaryTreeLeafNumExpectation-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.binary_tree_leaf_num_expectation:BinaryTreeLeafNumExpectationEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=15,
        image_width=800,
        image_height=600,
        node_radius=20,
        num_players=1,
    ),
)

register(
    id="Algorithmic/CardColoringCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.card_coloring_counting:CardColoringCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        N=8,
        K=2,
        num_players=1,
    ),
)

register(
    id="Algorithmic/CircuitLogic-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.circuit_logic:CircuitLogicEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/CirculatingGrid-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.grid.circulating_grid:CirculatingGridEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_r_c=5,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/CoinSquareGame-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.coin_square_game:CoinSquareGameEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        weight_multiple=2,
        cell_px=70,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/ColoringCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.coloring_counting:ColoringCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=8,
        edge_density=0.5,
        node_radius=20,
        image_size=800,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/ConvexHull-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.geometry.convex_hull:ConvexHullEnv",
    max_episode_steps=1,
    kwargs=dict(
        N=10,
        num_players=1,
    ),
)

register(
    id="Algorithmic/FaceRightWay-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.face_right_way:FaceRightWayEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        cell_px=60,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/FbiBinaryTree-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.fbi_binary_tree:FbiBinaryTreeEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=4,
        probability_same_as_before=0.7,
        base_image_width=1000,
        base_image_height=800,
        num_players=1,
    ),
)

register(
    id="Algorithmic/GameOfLife-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.grid.game_of_life:GameOfLifeEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=32,
        padding=16,
        num_players=1,
    ),
)

register(
    id="Algorithmic/GraMinimaGame-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.gra_minima_game:GraMinimaGameEnv",
    max_episode_steps=1,
    kwargs=dict(
        n=8,
        cell_px=70,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/GraphContainTreeCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.graph_contain_tree_counting:GraphContainTreeCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=8,
        edge_density=0.5,
        node_radius=20,
        image_size=800,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/GraphIsomorphism-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.graph_isomorphism:GraphIsomorphismEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=8,
        edge_density=0.3,
        node_radius=20,
        image_size=800,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/GridBFS-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.grid.grid_bfs:GridBFSEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=8,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/GridComponent-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.grid_component:GridComponentEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=8,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/GridLocalMinimumCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.grid.grid_local_minimum_counting:GridLocalMinimumCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=4,
        cell_px=64,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/GridTriangleCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.grid.grid_triangle_counting:GridTriangleCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=12,
        cell_px=48,
        padding=32,
        num_players=1,
    ),
)

register(
    id="Algorithmic/HamiltonianPath-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.hamiltonian_path:HamiltonianPathEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        edge_density=0.5,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/HamiltonianPathExistence-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.hamiltonian_path_existence:HamiltonianPathExistenceEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        edge_density=0.3,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/LandformGenerationCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.landform_generation_counting:LandformGenerationCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        max_mod=1000000000,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/LargestConvexPolygon-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.geometry.largest_convex_polygon:LargestConvexPolygonEnv",
    max_episode_steps=1,
    kwargs=dict(
        n_points=10,
        num_players=1,
    ),
)

register(
    id="Algorithmic/LargestIsland-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.grid.largest_island:LargestIslandEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=40,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/LargestRectangleAmongPoints-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.geometry.largest_rectangle_among_points:LargestRectangleAmongPointsEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=15,
        rewarding_strategy="(answer/gold)^beta",
        rewarding_weight=1.0,
        rewarding_beta=5.0,
        fig_size=(8, 8),
        num_players=1,
    ),
)

register(
    id="Algorithmic/LongestPath-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.longest_path:LongestPathEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        edge_density=0.5,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MatrixPermutationBothDiagonalOne-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.matrix.matrix_permutation_both_diagonal_one:MatrixPermutationBothDiagonalOneEnv",
    max_episode_steps=1,
    kwargs=dict(
        N=4,
        cell_px=64,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MatrixPermutationMainDiagonalOne-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.matrix.matrix_permutation_main_diagonal_one:MatrixPermutationMainDiagonalOneEnv",
    max_episode_steps=1,
    kwargs=dict(
        N=4,
        cell_px=64,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MatrixPooling-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.matrix.matrix_pooling:MatrixPoolingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=7,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MaxGridPathIntersection-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.grid.max_grid_path_intersection:MaxGridPathIntersectionEnv",
    max_episode_steps=1,
    kwargs=dict(
        n=5,
        cell_px=70,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MaximumAchromaticNumber-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.maximum_achromatic_number:MaximumAchromaticNumberEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=8,
        edge_density=0.5,
        node_radius=20,
        image_size=700,
        padding=60,
        num_players=1,
        rewarding_strategy="(answer/gold)^beta",
        rewarding_weight=1.0,
        rewarding_beta=5.0,
    ),
)

register(
    id="Algorithmic/MaximumClique-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.maximum_clique:MaximumCliqueEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=12,
        edge_density=0.5,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MaximumIndependentSetGrid-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.maximum_independent_set_grid:MaximumIndependentSetGridEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=4,
        cell_px=64,
        padding=24,
        num_players=1,
        rewarding_strategy="(answer/gold)^beta",
        rewarding_weight=1.0,
        rewarding_beta=3.0,
    ),
)

register(
    id="Algorithmic/MaximumIndependentSetTree-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.maximum_independent_set_tree:MaximumIndependentSetTreeEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        node_radius=22,
        image_size=700,
        padding=60,
        num_players=1,
        rewarding_strategy="(answer/gold)^beta",
        rewarding_weight=1.0,
        rewarding_beta=3.0,
    ),
)

register(
    id="Algorithmic/MaximumWeightMatching-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.maximum_weight_matching:MaximumWeightMatchingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        edge_density=0.5,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MinimumChromaticNumber-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.minimum_chromatic_number:MinimumChromaticNumberEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        edge_density=0.5,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MinimumDirectedSpanningTree-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.minimum_directed_spanning_tree:MinimumDirectedSpanningTreeEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        edge_density=0.5,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MinimumDominatingSetGrid-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.minimum_dominating_set_grid:MinimumDominatingSetGridEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=4,
        cell_px=60,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MinimumSpanningTreeCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.minimum_spanning_tree_counting:MinimumSpanningTreeCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        edge_ratio=2.0,
        max_mod=10000,
        weight_range_divisor=10,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MinimumWeightedSpanningTree-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.minimum_weighted_spanning_tree:MinimumWeightedSpanningTreeEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        edge_density=0.5,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MixedGraphEulerianCircuit-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.mixed_graph_eulerian_circuit:MixedGraphEulerianCircuitEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        image_size=800,
        padding=80,
        node_radius=20,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MoneyChargingGame-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.money_charging_game:MoneyChargingGameEnv",
    max_episode_steps=1,
    kwargs=dict(
        n=5,
        cell_px=60,
        padding=32,
        num_players=1,
    ),
)

register(
    id="Algorithmic/MonochromeBlockCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.grid.monochrome_block_counting:MonochromeBlockCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_a_b=10,
        num_players=1,
    ),
)

register(
    id="Algorithmic/NewNimGame-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.new_nim_game:NewNimGameEnv",
    max_episode_steps=1,
    kwargs=dict(
        match_number_range_coefficient=2,
        wrong_format=-1.0,
        invalid_solution=-0.5,
        unsuccessful_solution=-0.2,
        rewarding_strategy="(gold/answer)^beta",
        rewarding_weight=1.0,
        rewarding_beta=3.0,
        pile_width=100,
        pile_height=300,
        padding=40,
        num_players=1,
    ),
)

register(
    id="Algorithmic/Patrol-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.patrol:PatrolEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        node_radius=22,
        image_size=800,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/PipelineArrangement-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.geometry.pipeline_arrangement:PipelineArrangementEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=8,
        cell_height=60,
        cell_width=100,
        padding=40,
        num_players=1,
    ),
)

register(
    id="Algorithmic/RectangleCount-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.matrix.rectangle_count:RectangleCountEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=8,
        padding=16,
        num_players=1,
    ),
)

register(
    id="Algorithmic/RottenOranges-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.grid.rotten_oranges:RottenOrangesEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=36,
        padding=20,
        num_players=1,
    ),
)

register(
    id="Algorithmic/ShortestPath-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.shortest_path:ShortestPathEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=48,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/SkaRockGarden-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.geometry.ska_rock_garden:SkaRockGardenEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        cell_px=60,
        padding=40,
        num_players=1,
    ),
)

register(
    id="Algorithmic/SmallestCircle-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.geometry.smallest_circle:SmallestCircleEnv",
    max_episode_steps=1,
    kwargs=dict(
        n_points=10,
        rewarding_strategy="(gold/answer)^beta",
        rewarding_weight=1.0,
        rewarding_beta=10.0,
        num_players=1,
    ),
)

register(
    id="Algorithmic/SpiralMatrix-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.matrix.spiral_matrix:SpiralMatrixEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=48,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/SpyNetwork-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.graph.spy_network:SpyNetworkEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        edge_density=0.3,
        dominated_probability=0.5,
        wrong_format=-1.0,
        invalid_solution=-0.5,
        unsuccessful_solution=-0.3,
        rewarding_strategy="(gold/answer)^beta",
        rewarding_weight=1.0,
        rewarding_beta=3.0,
        padding=40,
        num_players=1,
    ),
)

register(
    id="Algorithmic/StoneGame-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.stone_game:StoneGameEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_sum=30,
        pile_width=60,
        pile_max_height=200,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Algorithmic/StoneIntervalsGame-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.stone_intervals_game:StoneIntervalsGameEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        num_players=1,
    ),
)

register(
    id="Algorithmic/SumTriangleArea-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.geometry.sum_triangle_area:SumTriangleAreaEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        num_players=1,
    ),
)

register(
    id="Algorithmic/TreeAddOneEdgeDiameter-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.tree_add_one_edge_diameter:TreeAddOneEdgeDiameterEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        node_radius=20,
        image_width=800,
        image_height=700,
        num_players=1,
    ),
)

register(
    id="Algorithmic/TreeCenter-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.tree_center:TreeCenterEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        node_radius=22,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/TreeChangeOneEdgeDiameter-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.tree_change_one_edge_diameter:TreeChangeOneEdgeDiameterEnv",
    max_episode_steps=1,
    kwargs=dict(
        N=8,
        node_radius=22,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/TreeColoring-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.tree_coloring:TreeColoringEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        node_radius=18,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/TreeDistanceEqualTriadCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.tree_distance_equal_triad_counting:TreeDistanceEqualTriadCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        node_radius=22,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/TreeEvenPartitioning-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.tree_even_partitioning:TreeEvenPartitioningEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=4,
        max_k=3,
        node_radius=20,
        image_size=800,
        padding=80,
        num_players=1,
    ),
)

register(
    id="Algorithmic/TreeTopologicalSequenceCounting-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.tree_topological_sequence_counting:TreeTopologicalSequenceCountingEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        max_mod=1000000,
        node_radius=22,
        image_size=700,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/VisibleLine-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.geometry.visible_line:VisibleLineEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=10,
        canvas_width=800,
        canvas_height=600,
        padding=60,
        num_players=1,
    ),
)

register(
    id="Algorithmic/WarehouseConstruction-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.warehouse_construction:WarehouseConstructionEnv",
    max_episode_steps=1,
    kwargs=dict(
        n=6,
        cell_height=80,
        cell_width=120,
        padding=40,
        num_players=1,
    ),
)

register(
    id="Algorithmic/WeightedBinarytree-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.tree.weighted_binarytree:WeightedBinarytreeEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=8,
        max_score=10,
        image_width=800,
        image_height=600,
        node_radius=25,
        num_players=1,
    ),
)

register(
    id="Algorithmic/WhackAMole-v0",
    entry_point="gym_v.envs.single_turn.algorithmic.counting.whack_a_mole:WhackAMoleEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=4,
        max_beat=3,
        cell_px=80,
        padding=24,
        num_players=1,
    ),
)

# --- Puzzles (56 environments) ---

register(
    id="Puzzles/Battleships-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.battleships:BattleshipsEnv",
    max_episode_steps=1,
    kwargs=dict(
        size=6,
        num_hints=0,
        cell_px=55,
        padding=50,
        num_players=1,
    ),
)

register(
    id="Puzzles/Binairo-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.binairo:BinairoEnv",
    max_episode_steps=1,
    kwargs=dict(
        size=6,
        num_hints=12,
        cell_px=60,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/BinarioNoAdjacencyRequirement-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.binario_no_adjacency_requirement:BinarioNoAdjacencyRequirementEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=4,
        sparsity=0.5,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/CampsitePuzzle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.search.campsite_puzzle:CampsitePuzzleEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=4,
        sparsity=0.5,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/ChessRanger-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.chess_ranger:ChessRangerQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        num_pieces=6,
        question_type=None,
        num_players=1,
    ),
)

register(
    id="Puzzles/EightDigitPuzzle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.sliding.eight_digit_puzzle:EightDigitPuzzleEnv",
    max_episode_steps=1,
    kwargs=dict(
        n=3,
        m=3,
        steps=10,
        cell_px=72,
        padding=32,
        num_players=1,
    ),
)

register(
    id="Puzzles/Freecell-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.freecell:FreecellQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        cascade_number=None,
        num_players=1,
    ),
)

register(
    id="Puzzles/Futoshiki-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.futoshiki:FutoshikiEnv",
    max_episode_steps=1,
    kwargs=dict(
        size=5,
        cell_px=60,
        padding=30,
        num_players=1,
    ),
)

register(
    id="Puzzles/GridParityConstruction-v0",
    entry_point="gym_v.envs.single_turn.puzzles.search.grid_parity_construction:GridParityConstructionEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=8,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/Hitori-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.hitori:HitoriEnv",
    max_episode_steps=1,
    kwargs=dict(
        size=6,
        cell_px=50,
        padding=20,
        num_players=1,
    ),
)

register(
    id="Puzzles/HitoriPuzzle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.hitori_puzzle:HitoriPuzzleEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=4,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/Hue-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.pattern.hue:HueQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        board_size=None,
        num_lines=None,
        cell_size=60,
        num_players=1,
    ),
)

register(
    id="Puzzles/Jewel2-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.pattern.jewel2:Jewel2QAEnv",
    max_episode_steps=1,
    kwargs=dict(
        size=5,
        question_type=None,
        num_players=1,
    ),
)

register(
    id="Puzzles/JugPuzzle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.search.jug_puzzle:JugPuzzleEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_capacity_multiple=10,
        operation_probabilities=None,
        jug_width=80,
        jug_height=200,
        padding=40,
        num_players=1,
    ),
)

register(
    id="Puzzles/Kakurasu-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.kakurasu:KakurasuEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=56,
        padding=40,
        num_players=1,
    ),
)

register(
    id="Puzzles/KloBlocks-v0",
    entry_point="gym_v.envs.single_turn.puzzles.pattern.klo_blocks:KloBlocksEnv",
    max_episode_steps=1,
    kwargs=dict(
        N=10,
        cell_px=60,
        padding=30,
        num_players=1,
    ),
)

register(
    id="Puzzles/Klondike-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.klondike:KlondikeQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        num_players=1,
    ),
)

register(
    id="Puzzles/KnightSwap-v0",
    entry_point="gym_v.envs.single_turn.puzzles.sliding.knight_swap:KnightSwapEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=64,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/LangtonAnt-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.langton_ant:LangtonAntQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=None,
        cell_size=30,
        num_players=1,
    ),
)

register(
    id="Puzzles/Lifegame-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.lifegame:LifegameQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=None,
        cell_size=30,
        num_players=1,
    ),
)

register(
    id="Puzzles/MagicSquarePuzzle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.magic_square_puzzle:MagicSquarePuzzleEnv",
    max_episode_steps=1,
    kwargs=dict(
        min_n=3,
        max_n=5,
        sparsity=0.5,
        cell_px=64,
        padding=32,
        num_players=1,
    ),
)

register(
    id="Puzzles/Maze-v0",
    entry_point="gym_v.envs.single_turn.puzzles.search.maze:MazeEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=48,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/MazeGameRL-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.maze:MazeQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        size="small",
        cell_size=40,
        num_players=1,
    ),
)

register(
    id="Puzzles/Minesweeper-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.search.minesweeper_qa:MinesweeperQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        difficulty=None,
        cell_size=60,
        num_players=1,
    ),
)

register(
    id="Puzzles/MiniSudoku-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.mini_sudoku:MiniSudokuEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=80,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/NQueens-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.n_queens:NQueensEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=64,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/NinePuzzle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.sliding.nine_puzzle:NinePuzzleEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=3,
        steps=5,
        cell_px=64,
        padding=32,
        num_players=1,
    ),
)

register(
    id="Puzzles/Numbrix-v0",
    entry_point="gym_v.envs.single_turn.puzzles.search.numbrix:NumbrixEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=4,
        sparsity=0.5,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/Pacman-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.pacman:PacmanQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=16,
        wall_ratio=0.1,
        cell_size=25,
        num_players=1,
    ),
)

register(
    id="Puzzles/PyramidChess-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.pyramidchess:PyramidChessQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        plot_level="Easy",
        question_type=None,
        num_players=1,
    ),
)

register(
    id="Puzzles/Renzoku-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.renzoku:RenzokuEnv",
    max_episode_steps=1,
    kwargs=dict(
        size=9,
        cell_px=50,
        padding=30,
        num_players=1,
    ),
)

register(
    id="Puzzles/RhythmGame-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.rhythm_game:RhythmGameQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=None,
        difficulty=None,
        cell_size=40,
        num_players=1,
    ),
)

register(
    id="Puzzles/RotateMatrix-v0",
    entry_point="gym_v.envs.single_turn.puzzles.sliding.rotate_matrix:RotateMatrixEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=48,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/SkyscraperPuzzle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.skyscraper_puzzle:SkyscraperPuzzleEnv",
    max_episode_steps=1,
    kwargs=dict(
        n=3,
        cell_px=52,
        padding=28,
        num_players=1,
    ),
)

register(
    id="Puzzles/SkyscraperSumPuzzle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.skyscraper_sum_puzzle:SkyscraperSumPuzzleEnv",
    max_episode_steps=1,
    kwargs=dict(
        n=3,
        cell_px=52,
        padding=28,
        num_players=1,
    ),
)

register(
    id="Puzzles/Snake-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.snake:SnakeQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        width=10,
        height=10,
        initial_snake_length=(10, 20),
        cell_size=40,
        num_players=1,
    ),
)

register(
    id="Puzzles/Sokoban-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.sokoban:SokobanQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        size=5,
        num_boxes=1,
        num_players=1,
    ),
)

register(
    id="Puzzles/SpaceInvaders-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.space_invaders:SpaceInvadersQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        enemy_rows=4,
        enemy_cols=6,
        enemy_area_rows=8,
        cell_width=50,
        cell_height=40,
        num_players=1,
    ),
)

register(
    id="Puzzles/SpiderSolitaire-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.pattern.spider_solitaire:SpiderSolitaireQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        num_waste=10,
        circular=False,
        open=False,
        question_type=None,
        num_players=1,
    ),
)

register(
    id="Puzzles/StarBattle-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.star_battle:StarBattleQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=6,
        stars_per_region=1,
        cell_size=50,
        num_players=1,
    ),
)

register(
    id="Puzzles/StarBattle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.starbattle:StarBattleEnv",
    max_episode_steps=1,
    kwargs=dict(
        size=8,
        stars_per_group=1,
        cell_px=50,
        padding=20,
        num_players=1,
    ),
)

register(
    id="Puzzles/Sudoku-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.sudoku_qa:SudokuQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        size=None,
        cell_size=50,
        num_players=1,
    ),
)

register(
    id="Puzzles/Survo-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.survo:SurvoEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=64,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/Tangram-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.pattern.tangram:TangramQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=None,
        num_seeds=None,
        num_pieces_to_remove=None,
        num_players=1,
    ),
)

register(
    id="Puzzles/Tents-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.search.tents:TentsQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=None,
        num_trees=None,
        cell_size=50,
        num_players=1,
    ),
)

register(
    id="Puzzles/Tetris-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.tetris:TetrisQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        rows=12,
        cols=8,
        cell_size=30,
        num_players=1,
    ),
)

register(
    id="Puzzles/TetrisAttack-v0",
    entry_point="gym_v.envs.single_turn.puzzles.sliding.tetris_attack:TetrisAttackEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n=8,
        cell_px=60,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/Thermometers-v0",
    entry_point="gym_v.envs.single_turn.puzzles.constraint.thermometers:ThermometersEnv",
    max_episode_steps=1,
    kwargs=dict(
        size=5,
        num_hints=0,
        cell_px=60,
        padding=50,
        num_players=1,
    ),
)

register(
    id="Puzzles/TicTacToe-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.tictactoe:TicTacToeQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        num_players=1,
    ),
)

register(
    id="Puzzles/TowerOfHanoi-v0",
    entry_point="gym_v.envs.single_turn.puzzles.sliding.tower_of_hanoi:TowerOfHanoiEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        peg_width=150,
        peg_height=250,
        padding=40,
        num_players=1,
    ),
)

register(
    id="Puzzles/Tsumego-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.tsumego:TsumegoEnv",
    max_episode_steps=1,
    kwargs=dict(
        dataset_kwargs=dict(size=500),
        cell_px=36,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/TuringMachine2d-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.turing_machine_2d:TuringMachineQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=None,
        num_states=2,
        num_symbols=2,
        max_steps=8,
        cell_size=50,
        num_players=1,
    ),
)

register(
    id="Puzzles/TwiddlePuzzle-v0",
    entry_point="gym_v.envs.single_turn.puzzles.sliding.twiddle_puzzle:TwiddlePuzzleEnv",
    max_episode_steps=1,
    kwargs=dict(
        max_n_m=4,
        steps=3,
        cell_px=56,
        padding=24,
        num_players=1,
    ),
)

register(
    id="Puzzles/UltraTicTacToe-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.ultra_tictactoe:UltraTicTacToeQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        plot_level="Easy",
        question_type=None,
        num_players=1,
    ),
)

register(
    id="Puzzles/WordSearch-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.word.word_search:WordSearchQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=None,
        cell_size=50,
        num_players=1,
    ),
)

register(
    id="Puzzles/Zuma-QA-v0",
    entry_point="gym_v.envs.single_turn.puzzles.interactive.zuma:ZumaQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        curve_type=None,
        num_balls=None,
        ball_radius=0.3,
        num_players=1,
    ),
)

# --- Perception (22 environments) ---

register(
    id="Perception/3DReconstruction-QA-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.threed_reconstruction:ReconstructionQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        plot_level="Easy",
        question_type=None,
        num_players=1,
    ),
)

register(
    id="Perception/ChartToTable-v0",
    entry_point="gym_v.envs.single_turn.perception.chart.chart_to_table:ChartToTableEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        max_categories=8,
        num_players=1,
    ),
)

register(
    id="Perception/ContourPlot-v0",
    entry_point="gym_v.envs.single_turn.perception.chart.contour_plot:ContourPlotEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        xy_range=(-3, 3),
        num_players=1,
    ),
)

register(
    id="Perception/DAGToTopoOrder-v0",
    entry_point="gym_v.envs.single_turn.perception.graph.dag_to_topo_order:DAGToTopoOrderEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        min_nodes=5,
        max_nodes=9,
        num_players=1,
    ),
)

register(
    id="Perception/FlowNetwork-v0",
    entry_point="gym_v.envs.single_turn.perception.chart.flow_network:FlowNetworkEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        min_nodes=5,
        max_nodes=8,
        num_players=1,
    ),
)

register(
    id="Perception/FunctionGraph-v0",
    entry_point="gym_v.envs.single_turn.perception.chart.function_graph:FunctionGraphEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        x_range=(-5, 5),
        num_players=1,
    ),
)

register(
    id="Perception/GraphToAdjacency-v0",
    entry_point="gym_v.envs.single_turn.perception.graph.graph_to_adjacency:GraphToAdjacencyEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        min_nodes=4,
        max_nodes=8,
        num_players=1,
    ),
)

register(
    id="Perception/GraphToMST-v0",
    entry_point="gym_v.envs.single_turn.perception.graph.graph_to_mst:GraphToMSTEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        min_nodes=5,
        max_nodes=8,
        num_players=1,
    ),
)

register(
    id="Perception/Maze3D-QA-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.maze_3d:MazeQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        grid_size=(8, 8, 7),
        num_players=1,
    ),
)

register(
    id="Perception/OddOneOut-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.odd_one_out:OddOneOutEnv",
    max_episode_steps=1,
    kwargs=dict(
        grid_size=5,
        num_colors=4,
        cell_size=40,
        option_size=200,
        padding=15,
    ),
)

register(
    id="Perception/OddOneOutPoly-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.odd_one_out:OddOneOutPolyEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=200,
        num_points=8,
        line_width=3,
        grid_divisions=8,
        option_size=200,
        padding=15,
    ),
)

register(
    id="Perception/ParametricCurve-v0",
    entry_point="gym_v.envs.single_turn.perception.chart.parametric_curve:ParametricCurveEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        num_players=1,
    ),
)

register(
    id="Perception/PolarPlot-v0",
    entry_point="gym_v.envs.single_turn.perception.chart.polar_plot:PolarPlotEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        num_players=1,
    ),
)

register(
    id="Perception/RubiksCube-QA-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.rubiks_cube:RubiksCubeQAEnv",
    max_episode_steps=1,
    kwargs=dict(
        question_type=None,
        num_moves=None,
        num_players=1,
    ),
)

register(
    id="Perception/SequenceCompletion-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.sequence_completion:SequenceCompletionEnv",
    max_episode_steps=1,
    kwargs=dict(
        grid_size=4,
        num_colors=3,
        cell_size=35,
        sequence_length=4,
        option_size=150,
        padding=10,
    ),
)

register(
    id="Perception/SequenceCompletionPoly-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.sequence_completion:SequenceCompletionPolyEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=200,
        num_points=6,
        line_width=3,
        grid_divisions=8,
        sequence_length=4,
        option_size=150,
        padding=10,
    ),
)

register(
    id="Perception/SymmetryFill-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.symmetry_fill:SymmetryFillEnv",
    max_episode_steps=1,
    kwargs=dict(
        cell_grid_size=4,
        num_colors=3,
        cell_size=100,
        option_size=200,
        padding=15,
    ),
)

register(
    id="Perception/SymmetryFillPoly-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.symmetry_fill:SymmetryFillPolyEnv",
    max_episode_steps=1,
    kwargs=dict(
        cell_size=200,
        line_width=4,
        option_size=200,
        padding=15,
    ),
)

register(
    id="Perception/TransformResult-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.transform_result:TransformResultEnv",
    max_episode_steps=1,
    kwargs=dict(
        grid_size=5,
        num_colors=4,
        cell_size=40,
        option_size=280,
        padding=20,
    ),
)

register(
    id="Perception/TransformResultPoly-v0",
    entry_point="gym_v.envs.single_turn.perception.pattern.transform_result:TransformResultPolyEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=300,
        num_points=8,
        line_width=3,
        grid_divisions=8,
        option_size=280,
        padding=20,
    ),
)

register(
    id="Perception/TreeToTraversal-v0",
    entry_point="gym_v.envs.single_turn.perception.graph.tree_to_traversal:TreeToTraversalEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        min_nodes=5,
        max_nodes=12,
        num_players=1,
    ),
)

register(
    id="Perception/VectorField-v0",
    entry_point="gym_v.envs.single_turn.perception.chart.vector_field:VectorFieldEnv",
    max_episode_steps=1,
    kwargs=dict(
        img_size=(640, 480),
        xy_range=(-3, 3),
        grid_density=15,
        num_players=1,
    ),
)

# ============================================================
# Multi Turn
# ============================================================

# --- Games (31 environments) ---

register(
    id="Games/Alquerque-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.alquerque:AlquerqueEnv",
    max_episode_steps=200,
    kwargs=dict(
        tile_size=80,
        num_players=2,
    ),
)

register(
    id="Games/Breakthrough-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.breakthrough:BreakthroughEnv",
    max_episode_steps=200,
    kwargs=dict(
        board_size=8,
        tile_size=60,
        num_players=2,
    ),
)

register(
    id="Games/Chess-v0",
    entry_point="gym_v.envs.multi_turn.games.pettingzoo.chess:ChessEnv",
    max_episode_steps=500,
    kwargs=dict(
        num_players=2,
    ),
)

register(
    id="Games/ConnectFour-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.connectfour:ConnectFourEnv",
    max_episode_steps=100,
    kwargs=dict(
        num_rows=6,
        num_cols=7,
        tile_size=80,
        num_players=2,
    ),
)

register(
    id="Games/ConnectFourMultiAgent-v0",
    entry_point="gym_v.envs.multi_turn.games.pettingzoo.connectfour:ConnectFourMultiAgentEnv",
    max_episode_steps=100,
    kwargs=dict(
        num_players=2,
    ),
)

register(
    id="Games/Crosswords-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.crosswords:CrosswordsEnv",
    max_episode_steps=100,
    kwargs=dict(
        hardcore=False,
        num_words=5,
        cell_size=48,
        num_players=1,
    ),
)

register(
    id="Games/Crusade-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.crusade:CrusadeEnv",
    max_episode_steps=100,
    kwargs=dict(
        tile_size=60,
        num_players=2,
    ),
)

register(
    id="Games/FifteenPuzzle-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.fifteenpuzzle:FifteenPuzzleEnv",
    max_episode_steps=100,
    kwargs=dict(
        tile_size=80,
        num_players=1,
    ),
)

register(
    id="Games/FrozenLake-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.frozenlake:FrozenLakeEnv",
    max_episode_steps=100,
    kwargs=dict(
        size=4,
        num_holes=3,
        randomize_start_goal=False,
        tile_size=64,
        num_players=1,
    ),
)

register(
    id="Games/Game2048-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.game2048:Game2048Env",
    max_episode_steps=100,
    kwargs=dict(
        target_tile=2048,
        tile_size=100,
        num_players=1,
    ),
)

register(
    id="Games/GinRummy-v0",
    entry_point="gym_v.envs.multi_turn.games.pettingzoo.gin_rummy:GinRummyEnv",
    max_episode_steps=200,
    kwargs=dict(
        num_players=2,
        knock_reward=0.5,
        gin_reward=1.0,
        opponents_hand_visible=False,
    ),
)

register(
    id="Games/Go-v0",
    entry_point="gym_v.envs.multi_turn.games.pettingzoo.go:GoEnv",
    max_episode_steps=1000,
    kwargs=dict(
        num_players=2,
        board_size=19,
        komi=7.5,
    ),
)

register(
    id="Games/LeducHoldem-v0",
    entry_point="gym_v.envs.multi_turn.games.pettingzoo.leduc_holdem:LeducHoldemEnv",
    max_episode_steps=100,
    kwargs=dict(
        num_players=2,
    ),
)

register(
    id="Games/LightsOut-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.lightsout:LightsOutEnv",
    max_episode_steps=100,
    kwargs=dict(
        size=5,
        cell_size=80,
        num_players=1,
    ),
)

register(
    id="Games/LinesOfAction-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.linesofaction:LinesOfActionEnv",
    max_episode_steps=200,
    kwargs=dict(
        tile_size=60,
        num_players=2,
    ),
)

register(
    id="Games/Minesweeper-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.minesweeper:MinesweeperEnv",
    max_episode_steps=100,
    kwargs=dict(
        rows=8,
        cols=8,
        num_mines=10,
        cell_size=64,
        num_players=1,
    ),
)

register(
    id="Games/Nim-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.nim:NimEnv",
    max_episode_steps=50,
    kwargs=dict(
        piles=[3, 4, 5],
        pile_width=100,
        num_players=2,
    ),
)

register(
    id="Games/Othello-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.othello:OthelloEnv",
    max_episode_steps=100,
    kwargs=dict(
        board_size=8,
        show_valid=True,
        tile_size=80,
        num_players=2,
    ),
)

register(
    id="Games/PegJump-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.pegjump:PegJumpEnv",
    max_episode_steps=100,
    kwargs=dict(
        initial_empty=1,
        peg_size=80,
        num_players=1,
    ),
)

register(
    id="Games/RushHour-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.rushhour:RushHourEnv",
    max_episode_steps=100,
    kwargs=dict(
        difficulty="easy",
        cell_size=80,
        num_players=1,
    ),
)

register(
    id="Games/SimpleTak-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.simpletak:SimpleTakEnv",
    max_episode_steps=50,
    kwargs=dict(
        board_size=5,
        cell_size=80,
        num_players=2,
    ),
)

register(
    id="Games/Sokoban-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.sokoban:SokobanEnv",
    max_episode_steps=100,
    kwargs=dict(
        dim_room=(6, 6),
        num_boxes=3,
        tile_size=48,
        num_players=1,
    ),
)

register(
    id="Games/Sudoku-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.sudoku:SudokuEnv",
    max_episode_steps=100,
    kwargs=dict(
        clues=30,
        cell_size=50,
        num_players=1,
    ),
)

register(
    id="Games/TexasHoldem-v0",
    entry_point="gym_v.envs.multi_turn.games.pettingzoo.texas_holdem:TexasHoldemEnv",
    max_episode_steps=200,
    kwargs=dict(
        num_players=2,
    ),
)

register(
    id="Games/TexasHoldemNoLimit-v0",
    entry_point="gym_v.envs.multi_turn.games.pettingzoo.texas_holdem_no_limit:TexasHoldemNoLimitEnv",
    max_episode_steps=200,
    kwargs=dict(
        num_players=2,
    ),
)

register(
    id="Games/TicTacToe-v0",
    entry_point="gym_v.envs.multi_turn.games.pettingzoo.tictactoe:TicTacToeEnv",
    max_episode_steps=20,
    kwargs=dict(
        num_players=2,
    ),
)

register(
    id="Games/TowerOfHanoiMultiTurn-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.towerofhanoi:TowerOfHanoiEnv",
    max_episode_steps=100,
    kwargs=dict(
        num_disks=3,
    ),
)

register(
    id="Games/UltimateTicTacToe-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.ultimatetictactoe:UltimateTicTacToeEnv",
    max_episode_steps=100,
    kwargs=dict(
        mini_board_size=200,
        num_players=2,
    ),
)

register(
    id="Games/WildTicTacToe-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.wildtictactoe:WildTicTacToeEnv",
    max_episode_steps=20,
    kwargs=dict(
        tile_size=120,
        num_players=2,
    ),
)

register(
    id="Games/WordSearch-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.wordsearch:WordSearchEnv",
    max_episode_steps=100,
    kwargs=dict(
        hardcore=False,
        cell_size=60,
        num_players=1,
    ),
)

register(
    id="Games/Wordle-v0",
    entry_point="gym_v.envs.multi_turn.games.textarena.wordle:WordleEnv",
    max_episode_steps=100,
    kwargs=dict(
        word_length=5,
        num_guesses=6,
        hardcore=False,
        cell_size=60,
        num_players=1,
    ),
)

# --- Spatial (30 environments) ---

register(
    id="Spatial/CollectHealth-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.collecthealth:CollectHealthEnv",
    max_episode_steps=1000,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/DoorKey-v0",
    entry_point="gym_v.envs.multi_turn.spatial.2d.doorkey:DoorKeyEnv",
    max_episode_steps=640,
    kwargs=dict(
        size=8,
        tile_size=32,
        num_players=1,
    ),
)

register(
    id="Spatial/DynamicObstacles-v0",
    entry_point="gym_v.envs.multi_turn.spatial.2d.dynamicobstacles:DynamicObstaclesEnv",
    max_episode_steps=256,
    kwargs=dict(
        size=8,
        n_obstacles=4,
        tile_size=32,
        num_players=1,
    ),
)

register(
    id="Spatial/Empty-v0",
    entry_point="gym_v.envs.multi_turn.spatial.2d.empty:EmptyEnv",
    max_episode_steps=256,
    kwargs=dict(
        size=8,
        agent_start_pos=(1, 1),
        tile_size=32,
        num_players=1,
    ),
)

register(
    id="Spatial/FourRooms2D-v0",
    entry_point="gym_v.envs.multi_turn.spatial.2d.fourrooms:FourRoomsEnv",
    max_episode_steps=100,
    kwargs=dict(
        tile_size=32,
        num_players=1,
    ),
)

register(
    id="Spatial/FourRooms3D-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.rooms:FourRoomsEnv",
    max_episode_steps=1000,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/Hallway-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.hallway:HallwayEnv",
    max_episode_steps=400,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/LavaGap-v0",
    entry_point="gym_v.envs.multi_turn.spatial.2d.lavagap:LavaGapEnv",
    max_episode_steps=100,
    kwargs=dict(
        size=7,
        tile_size=32,
        num_players=1,
    ),
)

register(
    id="Spatial/Maze-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.maze:MazeEnv",
    max_episode_steps=1000,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/MazeS2-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.maze:MazeS2Env",
    max_episode_steps=500,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/MazeS3-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.maze:MazeS3Env",
    max_episode_steps=800,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/MazeS3Fast-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.maze:MazeS3FastEnv",
    max_episode_steps=600,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/MultiRoom-v0",
    entry_point="gym_v.envs.multi_turn.spatial.2d.multiroom:MultiRoomEnv",
    max_episode_steps=100,
    kwargs=dict(
        min_num_rooms=6,
        max_num_rooms=6,
        max_room_size=10,
        tile_size=32,
        num_players=1,
    ),
)

register(
    id="Spatial/OneRoom-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.oneroom:OneRoomEnv",
    max_episode_steps=400,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/OneRoomS6-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.oneroom:OneRoomS6Env",
    max_episode_steps=600,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/OneRoomS6Fast-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.oneroom:OneRoomS6FastEnv",
    max_episode_steps=400,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/PickupObjects-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.pickup:PickupObjectsEnv",
    max_episode_steps=1000,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/PutNext-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.putnext:PutNextEnv",
    max_episode_steps=1000,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/RoomObjects-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.rooms:RoomObjectsEnv",
    max_episode_steps=800,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/Sidewalk-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.sidewalk:SidewalkEnv",
    max_episode_steps=800,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/Sign-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.sign:SignEnv",
    max_episode_steps=600,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/TMaze-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.tmaze:TMazeEnv",
    max_episode_steps=500,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/TMazeLeft-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.tmaze:TMazeLeftEnv",
    max_episode_steps=500,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/TMazeRight-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.tmaze:TMazeRightEnv",
    max_episode_steps=500,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/ThreeRooms-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.rooms:ThreeRoomsEnv",
    max_episode_steps=800,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/Unlock-v0",
    entry_point="gym_v.envs.multi_turn.spatial.2d.unlock:UnlockEnv",
    max_episode_steps=100,
    kwargs=dict(
        tile_size=32,
        num_players=1,
    ),
)

register(
    id="Spatial/WallGap-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.wallgap:WallGapEnv",
    max_episode_steps=400,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/YMaze-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.ymaze:YMazeEnv",
    max_episode_steps=500,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/YMazeLeft-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.ymaze:YMazeLeftEnv",
    max_episode_steps=500,
    kwargs=dict(num_players=1),
)

register(
    id="Spatial/YMazeRight-v0",
    entry_point="gym_v.envs.multi_turn.spatial.3d.ymaze:YMazeRightEnv",
    max_episode_steps=500,
    kwargs=dict(num_players=1),
)

# --- Temporal (13 environments) ---

register(
    id="Temporal/Airstriker-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="Airstriker-Genesis",
        num_players=1,
    ),
)

register(
    id="Temporal/AlteredBeast-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="AlteredBeast-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/CastleOfIllusion-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="CastleOfIllusion-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/CastlevaniaBloodlines-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="CastlevaniaBloodlines-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/Columns-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="Columns-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/DynamiteHeaddy-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="DynamiteHeaddy-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/GoldenAxe-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="GoldenAxe-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/KidChameleon-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="KidChameleon-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/MortalKombatII-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="MortalKombatII-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/SpaceHarrierII-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="SpaceHarrierII-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/StreetsOfRage2-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="StreetsOfRage2-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/Strider-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="Strider-Genesis-v0",
        num_players=1,
    ),
)

register(
    id="Temporal/ThunderForceIII-v0",
    entry_point="gym_v.envs.multi_turn.temporal.retro_env:RetroGymVEnv",
    max_episode_steps=10000,
    kwargs=dict(
        game="ThunderForceIII-Genesis-v0",
        num_players=1,
    ),
)

# ============================================================
# Uncategorized
# ============================================================

register(
    id="Offline/SingleTurn-v0",
    entry_point="gym_v.envs.offline.single_turn:OfflineSingleTurnEnv",
    max_episode_steps=1,
    kwargs=dict(
        grader="exact_match",
        description=None,
        shuffle=True,
    ),
)

register(
    id="VLMEval-Base-v0",
    entry_point="gym_v.envs.eval.vlmeval:VLMEvalEnv",
    max_episode_steps=1,
    kwargs={},
)

register(
    id="GenEval-v0",
    entry_point="gym_v.envs.eval.t2ieval:GenevalEnv",
    max_episode_steps=1,
    kwargs=dict(),
)
