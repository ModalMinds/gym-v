# gym-v-pr64 难度映射清单

基于 gym_v/envs/__init__.py 注册信息与各 namespace 的 parameter_controllers 生成。
控制器示例参数展示 d=0..3。

说明：
- 原生：环境自身处理 difficulty（在 _NATIVE_DIFFICULTY_ENVS 中）
- 控制器：difficulty 映射到具体参数由 controller 负责
- 无控制器：未发现 controller（difficulty 可能被忽略或在 env 内处理）
- 控制器导入失败：controller 模块加载失败
- 控制器错误：controller 已找到，但 get_parameters 调用失败

## 无命名空间

- GenEval-v0
  - 类: GenevalEnv
  - 入口: gym_v.envs.eval.t2ieval:GenevalEnv
  - difficulty: 无命名空间控制器

- VLMEval-Base-v0
  - 类: VLMEvalEnv
  - 入口: gym_v.envs.eval.vlmeval:VLMEvalEnv
  - difficulty: 无命名空间控制器

## GameRL

- GameRL/3DReconstruction-QA-v0
  - 类: GameRL3DReconstructionQAEnv
  - 入口: gym_v.envs.gamerl.threed_reconstruction:GameRL3DReconstructionQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLPlotLevelController
  - 示例:
    - d=0: {'plot_level': 'Easy'}
    - d=1: {'plot_level': 'Medium'}
    - d=2: {'plot_level': 'Hard'}
    - d=3: {'plot_level': 'Hard'}

- GameRL/ChessRanger-QA-v0
  - 类: GameRLChessRangerQAEnv
  - 入口: gym_v.envs.gamerl.chess_ranger:GameRLChessRangerQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLChessRangerController
  - 示例:
    - d=0: {'num_pieces': 4}
    - d=1: {'num_pieces': 5}
    - d=2: {'num_pieces': 6}
    - d=3: {'num_pieces': 7}

- GameRL/Freecell-QA-v0
  - 类: GameRLFreecellQAEnv
  - 入口: gym_v.envs.gamerl.freecell:GameRLFreecellQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLFreecellController
  - 示例:
    - d=0: {'cascade_number': 4}
    - d=1: {'cascade_number': 5}
    - d=2: {'cascade_number': 6}
    - d=3: {'cascade_number': 7}

- GameRL/Hue-QA-v0
  - 类: GameRLHueQAEnv
  - 入口: gym_v.envs.gamerl.hue:GameRLHueQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLHueController
  - 示例:
    - d=0: {'board_size': 4, 'num_lines': 4}
    - d=1: {'board_size': 5, 'num_lines': 5}
    - d=2: {'board_size': 6, 'num_lines': 6}
    - d=3: {'board_size': 7, 'num_lines': 7}

- GameRL/Jewel2-QA-v0
  - 类: GameRLJewel2QAEnv
  - 入口: gym_v.envs.gamerl.jewel2:GameRLJewel2QAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLJewel2Controller
  - 示例:
    - d=0: {'size': 4}
    - d=1: {'size': 5}
    - d=2: {'size': 6}
    - d=3: {'size': 7}

- GameRL/Klondike-QA-v0
  - 类: GameRLKlondikeQAEnv
  - 入口: gym_v.envs.gamerl.klondike:GameRLKlondikeQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- GameRL/LangtonAnt-QA-v0
  - 类: GameRLLangtonAntQAEnv
  - 入口: gym_v.envs.gamerl.langton_ant:GameRLLangtonAntQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLLangtonAntController
  - 示例:
    - d=0: {'grid_size': 5}
    - d=1: {'grid_size': 6}
    - d=2: {'grid_size': 7}
    - d=3: {'grid_size': 8}

- GameRL/Lifegame-QA-v0
  - 类: GameRLLifegameQAEnv
  - 入口: gym_v.envs.gamerl.lifegame:GameRLLifegameQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLLifegameController
  - 示例:
    - d=0: {'grid_size': 5}
    - d=1: {'grid_size': 6}
    - d=2: {'grid_size': 7}
    - d=3: {'grid_size': 8}

- GameRL/Maze-QA-v0
  - 类: GameRLMazeQAEnv
  - 入口: gym_v.envs.gamerl.maze:GameRLMazeQAEnv
  - difficulty: 原生

- GameRL/Maze3D-QA-v0
  - 类: GameRL3dMazeQAEnv
  - 入口: gym_v.envs.gamerl.maze_3d:GameRL3dMazeQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRL3dMazeController
  - 示例:
    - d=0: {'grid_size': (5, 5, 5)}
    - d=1: {'grid_size': (6, 6, 6)}
    - d=2: {'grid_size': (7, 7, 7)}
    - d=3: {'grid_size': (8, 8, 8)}

- GameRL/Minesweeper-QA-v0
  - 类: GameRLMinesweeperQAEnv
  - 入口: gym_v.envs.gamerl.minesweeper:GameRLMinesweeperQAEnv
  - difficulty: 原生

- GameRL/Pacman-QA-v0
  - 类: GameRLPacmanQAEnv
  - 入口: gym_v.envs.gamerl.pacman:GameRLPacmanQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLPacmanController
  - 示例:
    - d=0: {'grid_size': 12, 'wall_ratio': 0.08}
    - d=1: {'grid_size': 13, 'wall_ratio': 0.09}
    - d=2: {'grid_size': 14, 'wall_ratio': 0.1}
    - d=3: {'grid_size': 15, 'wall_ratio': 0.11}

- GameRL/PyramidChess-QA-v0
  - 类: GameRLPyramidChessQAEnv
  - 入口: gym_v.envs.gamerl.pyramidchess:GameRLPyramidChessQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLPlotLevelController
  - 示例:
    - d=0: {'plot_level': 'Easy'}
    - d=1: {'plot_level': 'Medium'}
    - d=2: {'plot_level': 'Hard'}
    - d=3: {'plot_level': 'Hard'}

- GameRL/RhythmGame-QA-v0
  - 类: GameRLRhythmGameQAEnv
  - 入口: gym_v.envs.gamerl.rhythm_game:GameRLRhythmGameQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLRhythmGameController
  - 示例:
    - d=0: {'difficulty': 'Easy'}
    - d=1: {'difficulty': 'Medium'}
    - d=2: {'difficulty': 'Hard'}
    - d=3: {'difficulty': 'Hard'}

- GameRL/RubiksCube-QA-v0
  - 类: GameRLRubiksCubeQAEnv
  - 入口: gym_v.envs.gamerl.rubiks_cube:GameRLRubiksCubeQAEnv
  - difficulty: 原生

- GameRL/Snake-QA-v0
  - 类: GameRLSnakeQAEnv
  - 入口: gym_v.envs.gamerl.snake:GameRLSnakeQAEnv
  - difficulty: 原生

- GameRL/Sokoban-QA-v0
  - 类: GameRLSokobanQAEnv
  - 入口: gym_v.envs.gamerl.sokoban:GameRLSokobanQAEnv
  - difficulty: 原生

- GameRL/SpaceInvaders-QA-v0
  - 类: GameRLSpaceInvadersQAEnv
  - 入口: gym_v.envs.gamerl.space_invaders:GameRLSpaceInvadersQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLSpaceInvadersController
  - 示例:
    - d=0: {'enemy_rows': 3, 'enemy_cols': 4, 'enemy_area_rows': 6}
    - d=1: {'enemy_rows': 4, 'enemy_cols': 5, 'enemy_area_rows': 7}
    - d=2: {'enemy_rows': 5, 'enemy_cols': 6, 'enemy_area_rows': 8}
    - d=3: {'enemy_rows': 5, 'enemy_cols': 7, 'enemy_area_rows': 8}

- GameRL/SpiderSolitaire-QA-v0
  - 类: GameRLSpiderSolitaireQAEnv
  - 入口: gym_v.envs.gamerl.spider_solitaire:GameRLSpiderSolitaireQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLSpiderSolitaireController
  - 示例:
    - d=0: {'num_waste': 1}
    - d=1: {'num_waste': 2}
    - d=2: {'num_waste': 3}
    - d=3: {'num_waste': 4}

- GameRL/StarBattle-QA-v0
  - 类: GameRLStarBattleQAEnv
  - 入口: gym_v.envs.gamerl.star_battle:GameRLStarBattleQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLStarBattleController
  - 示例:
    - d=0: {'grid_size': 5, 'stars_per_region': 1}
    - d=1: {'grid_size': 6, 'stars_per_region': 1}
    - d=2: {'grid_size': 8, 'stars_per_region': 2}
    - d=3: {'grid_size': 8, 'stars_per_region': 2}

- GameRL/Sudoku-QA-v0
  - 类: GameRLSudokuQAEnv
  - 入口: gym_v.envs.gamerl.sudoku:GameRLSudokuQAEnv
  - difficulty: 原生

- GameRL/Tangram-QA-v0
  - 类: GameRLTangramQAEnv
  - 入口: gym_v.envs.gamerl.tangram:GameRLTangramQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLTangramController
  - 示例:
    - d=0: {'grid_size': 6, 'num_seeds': 2, 'num_pieces_to_remove': 1}
    - d=1: {'grid_size': 7, 'num_seeds': 3, 'num_pieces_to_remove': 2}
    - d=2: {'grid_size': 8, 'num_seeds': 4, 'num_pieces_to_remove': 3}
    - d=3: {'grid_size': 9, 'num_seeds': 5, 'num_pieces_to_remove': 4}

- GameRL/Tents-QA-v0
  - 类: GameRLTentsQAEnv
  - 入口: gym_v.envs.gamerl.tents:GameRLTentsQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLTentsController
  - 示例:
    - d=0: {'grid_size': (6, 6), 'num_trees': 5}
    - d=1: {'grid_size': (7, 7), 'num_trees': 7}
    - d=2: {'grid_size': (8, 8), 'num_trees': 9}
    - d=3: {'grid_size': (9, 9), 'num_trees': 11}

- GameRL/Tetris-QA-v0
  - 类: GameRLTetrisQAEnv
  - 入口: gym_v.envs.gamerl.tetris:GameRLTetrisQAEnv
  - difficulty: 原生

- GameRL/TicTacToe-QA-v0
  - 类: GameRLTicTacToeQAEnv
  - 入口: gym_v.envs.gamerl.tictactoe:GameRLTicTacToeQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- GameRL/TuringMachine2d-QA-v0
  - 类: GameRL2dTuringMachineQAEnv
  - 入口: gym_v.envs.gamerl.turing_machine_2d:GameRL2dTuringMachineQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLTuringMachineController
  - 示例:
    - d=0: {'grid_size': (5, 5), 'num_states': 2, 'num_symbols': 2, 'max_steps': 10}
    - d=1: {'grid_size': (6, 6), 'num_states': 3, 'num_symbols': 3, 'max_steps': 15}
    - d=2: {'grid_size': (7, 7), 'num_states': 4, 'num_symbols': 4, 'max_steps': 20}
    - d=3: {'grid_size': (8, 8), 'num_states': 5, 'num_symbols': 4, 'max_steps': 25}

- GameRL/UltraTicTacToe-QA-v0
  - 类: GameRLUltraTicTacToeQAEnv
  - 入口: gym_v.envs.gamerl.ultra_tictactoe:GameRLUltraTicTacToeQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLPlotLevelController
  - 示例:
    - d=0: {'plot_level': 'Easy'}
    - d=1: {'plot_level': 'Medium'}
    - d=2: {'plot_level': 'Hard'}
    - d=3: {'plot_level': 'Hard'}

- GameRL/WordSearch-QA-v0
  - 类: GameRLWordSearchQAEnv
  - 入口: gym_v.envs.gamerl.word_search:GameRLWordSearchQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLWordSearchController
  - 示例:
    - d=0: {'grid_size': 8}
    - d=1: {'grid_size': 9}
    - d=2: {'grid_size': 10}
    - d=3: {'grid_size': 11}

- GameRL/Zuma-QA-v0
  - 类: GameRLZumaQAEnv
  - 入口: gym_v.envs.gamerl.zuma:GameRLZumaQAEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_GameRL.GameRLZumaController
  - 示例:
    - d=0: {'num_balls': 15}
    - d=1: {'num_balls': 18}
    - d=2: {'num_balls': 21}
    - d=3: {'num_balls': 24}

## MiniWorld

- MiniWorld/CollectHealth-v0
  - 类: MiniWorldCollectHealthEnv
  - 入口: gym_v.envs.miniworld.collecthealth:MiniWorldCollectHealthEnv
  - difficulty: 无命名空间控制器

- MiniWorld/FourRooms-v0
  - 类: MiniWorldFourRoomsEnv
  - 入口: gym_v.envs.miniworld.rooms:MiniWorldFourRoomsEnv
  - difficulty: 无命名空间控制器

- MiniWorld/Hallway-v0
  - 类: MiniWorldHallwayEnv
  - 入口: gym_v.envs.miniworld.hallway:MiniWorldHallwayEnv
  - difficulty: 无命名空间控制器

- MiniWorld/Maze-v0
  - 类: MiniWorldMazeEnv
  - 入口: gym_v.envs.miniworld.maze:MiniWorldMazeEnv
  - difficulty: 无命名空间控制器

- MiniWorld/MazeS2-v0
  - 类: MiniWorldMazeS2Env
  - 入口: gym_v.envs.miniworld.maze:MiniWorldMazeS2Env
  - difficulty: 无命名空间控制器

- MiniWorld/MazeS3-v0
  - 类: MiniWorldMazeS3Env
  - 入口: gym_v.envs.miniworld.maze:MiniWorldMazeS3Env
  - difficulty: 无命名空间控制器

- MiniWorld/MazeS3Fast-v0
  - 类: MiniWorldMazeS3FastEnv
  - 入口: gym_v.envs.miniworld.maze:MiniWorldMazeS3FastEnv
  - difficulty: 无命名空间控制器

- MiniWorld/OneRoom-v0
  - 类: MiniWorldOneRoomEnv
  - 入口: gym_v.envs.miniworld.oneroom:MiniWorldOneRoomEnv
  - difficulty: 无命名空间控制器

- MiniWorld/OneRoomS6-v0
  - 类: MiniWorldOneRoomS6Env
  - 入口: gym_v.envs.miniworld.oneroom:MiniWorldOneRoomS6Env
  - difficulty: 无命名空间控制器

- MiniWorld/OneRoomS6Fast-v0
  - 类: MiniWorldOneRoomS6FastEnv
  - 入口: gym_v.envs.miniworld.oneroom:MiniWorldOneRoomS6FastEnv
  - difficulty: 无命名空间控制器

- MiniWorld/PickupObjects-v0
  - 类: MiniWorldPickupObjectsEnv
  - 入口: gym_v.envs.miniworld.pickup:MiniWorldPickupObjectsEnv
  - difficulty: 无命名空间控制器

- MiniWorld/PutNext-v0
  - 类: MiniWorldPutNextEnv
  - 入口: gym_v.envs.miniworld.putnext:MiniWorldPutNextEnv
  - difficulty: 无命名空间控制器

- MiniWorld/RoomObjects-v0
  - 类: MiniWorldRoomObjectsEnv
  - 入口: gym_v.envs.miniworld.rooms:MiniWorldRoomObjectsEnv
  - difficulty: 无命名空间控制器

- MiniWorld/Sidewalk-v0
  - 类: MiniWorldSidewalkEnv
  - 入口: gym_v.envs.miniworld.sidewalk:MiniWorldSidewalkEnv
  - difficulty: 无命名空间控制器

- MiniWorld/Sign-v0
  - 类: MiniWorldSignEnv
  - 入口: gym_v.envs.miniworld.sign:MiniWorldSignEnv
  - difficulty: 无命名空间控制器

- MiniWorld/TMaze-v0
  - 类: MiniWorldTMazeEnv
  - 入口: gym_v.envs.miniworld.tmaze:MiniWorldTMazeEnv
  - difficulty: 无命名空间控制器

- MiniWorld/TMazeLeft-v0
  - 类: MiniWorldTMazeLeftEnv
  - 入口: gym_v.envs.miniworld.tmaze:MiniWorldTMazeLeftEnv
  - difficulty: 无命名空间控制器

- MiniWorld/TMazeRight-v0
  - 类: MiniWorldTMazeRightEnv
  - 入口: gym_v.envs.miniworld.tmaze:MiniWorldTMazeRightEnv
  - difficulty: 无命名空间控制器

- MiniWorld/ThreeRooms-v0
  - 类: MiniWorldThreeRoomsEnv
  - 入口: gym_v.envs.miniworld.rooms:MiniWorldThreeRoomsEnv
  - difficulty: 无命名空间控制器

- MiniWorld/WallGap-v0
  - 类: MiniWorldWallGapEnv
  - 入口: gym_v.envs.miniworld.wallgap:MiniWorldWallGapEnv
  - difficulty: 无命名空间控制器

- MiniWorld/YMaze-v0
  - 类: MiniWorldYMazeEnv
  - 入口: gym_v.envs.miniworld.ymaze:MiniWorldYMazeEnv
  - difficulty: 无命名空间控制器

- MiniWorld/YMazeLeft-v0
  - 类: MiniWorldYMazeLeftEnv
  - 入口: gym_v.envs.miniworld.ymaze:MiniWorldYMazeLeftEnv
  - difficulty: 无命名空间控制器

- MiniWorld/YMazeRight-v0
  - 类: MiniWorldYMazeRightEnv
  - 入口: gym_v.envs.miniworld.ymaze:MiniWorldYMazeRightEnv
  - difficulty: 无命名空间控制器

## Minigrid

- Minigrid/DoorKey-v0
  - 类: MinigridDoorKeyEnv
  - 入口: gym_v.envs.minigrid.doorkey:MinigridDoorKeyEnv
  - difficulty: 无命名空间控制器

- Minigrid/DynamicObstacles-v0
  - 类: MinigridDynamicObstaclesEnv
  - 入口: gym_v.envs.minigrid.dynamicobstacles:MinigridDynamicObstaclesEnv
  - difficulty: 无命名空间控制器

- Minigrid/Empty-v0
  - 类: MinigridEmptyEnv
  - 入口: gym_v.envs.minigrid.empty:MinigridEmptyEnv
  - difficulty: 无命名空间控制器

- Minigrid/FourRooms-v0
  - 类: MinigridFourRoomsEnv
  - 入口: gym_v.envs.minigrid.fourrooms:MinigridFourRoomsEnv
  - difficulty: 无命名空间控制器

- Minigrid/LavaGap-v0
  - 类: MinigridLavaGapEnv
  - 入口: gym_v.envs.minigrid.lavagap:MinigridLavaGapEnv
  - difficulty: 无命名空间控制器

- Minigrid/MultiRoom-v0
  - 类: MinigridMultiRoomEnv
  - 入口: gym_v.envs.minigrid.multiroom:MinigridMultiRoomEnv
  - difficulty: 无命名空间控制器

- Minigrid/Unlock-v0
  - 类: MinigridUnlockEnv
  - 入口: gym_v.envs.minigrid.unlock:MinigridUnlockEnv
  - difficulty: 无命名空间控制器

## Offline

- Offline/SingleTurn-v0
  - 类: OfflineSingleTurnEnv
  - 入口: gym_v.envs.offline.single_turn:OfflineSingleTurnEnv
  - difficulty: 无命名空间控制器

## Perception

- Perception/ChartToTable-v0
  - 类: PerceptionChartToTableEnv
  - 入口: gym_v.envs.perception.chart_to_table:PerceptionChartToTableEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Perception.PerceptionChartToTableController
  - 示例:
    - d=0: {'max_categories': 5}
    - d=1: {'max_categories': 6}
    - d=2: {'max_categories': 7}
    - d=3: {'max_categories': 8}

- Perception/ContourPlot-v0
  - 类: PerceptionContourPlotEnv
  - 入口: gym_v.envs.perception.contour_plot:PerceptionContourPlotEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Perception.PerceptionDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- Perception/DAGToTopoOrder-v0
  - 类: PerceptionDAGToTopoOrderEnv
  - 入口: gym_v.envs.perception.dag_to_topo_order:PerceptionDAGToTopoOrderEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_Perception.PerceptionDAGToTopoOrderController

- Perception/FlowNetwork-v0
  - 类: PerceptionFlowNetworkEnv
  - 入口: gym_v.envs.perception.flow_network:PerceptionFlowNetworkEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Perception.PerceptionFlowNetworkController
  - 示例:
    - d=0: {'min_nodes': 5, 'max_nodes': 6, 'max_capacity': 10}
    - d=1: {'min_nodes': 6, 'max_nodes': 7, 'max_capacity': 12}
    - d=2: {'min_nodes': 7, 'max_nodes': 8, 'max_capacity': 14}
    - d=3: {'min_nodes': 8, 'max_nodes': 9, 'max_capacity': 16}

- Perception/FunctionGraph-v0
  - 类: PerceptionFunctionGraphEnv
  - 入口: gym_v.envs.perception.function_graph:PerceptionFunctionGraphEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Perception.PerceptionDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- Perception/GraphToAdjacency-v0
  - 类: PerceptionGraphToAdjacencyEnv
  - 入口: gym_v.envs.perception.graph_to_adjacency:PerceptionGraphToAdjacencyEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_Perception.PerceptionGraphToAdjacencyController

- Perception/GraphToMST-v0
  - 类: PerceptionGraphToMSTEnv
  - 入口: gym_v.envs.perception.graph_to_mst:PerceptionGraphToMSTEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Perception.PerceptionMSTController
  - 示例:
    - d=0: {'min_nodes': 5, 'max_nodes': 6, 'max_weight': 12}
    - d=1: {'min_nodes': 6, 'max_nodes': 7, 'max_weight': 14}
    - d=2: {'min_nodes': 7, 'max_nodes': 8, 'max_weight': 16}
    - d=3: {'min_nodes': 8, 'max_nodes': 9, 'max_weight': 18}

- Perception/ParametricCurve-v0
  - 类: PerceptionParametricCurveEnv
  - 入口: gym_v.envs.perception.parametric_curve:PerceptionParametricCurveEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Perception.PerceptionDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- Perception/PolarPlot-v0
  - 类: PerceptionPolarPlotEnv
  - 入口: gym_v.envs.perception.polar_plot:PerceptionPolarPlotEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Perception.PerceptionDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- Perception/TreeToTraversal-v0
  - 类: PerceptionTreeToTraversalEnv
  - 入口: gym_v.envs.perception.tree_to_traversal:PerceptionTreeToTraversalEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Perception.PerceptionTreeToTraversalController
  - 示例:
    - d=0: {'min_nodes': 5, 'max_nodes': 6}
    - d=1: {'min_nodes': 6, 'max_nodes': 7}
    - d=2: {'min_nodes': 7, 'max_nodes': 8}
    - d=3: {'min_nodes': 8, 'max_nodes': 9}

- Perception/VectorField-v0
  - 类: PerceptionVectorFieldEnv
  - 入口: gym_v.envs.perception.vector_field:PerceptionVectorFieldEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Perception.PerceptionDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

## PettingZoo

- PettingZoo/Chess-v0
  - 类: PettingZooChess
  - 入口: gym_v.envs.multi_players.pettingzoo.chess:PettingZooChess
  - difficulty: 无命名空间控制器

- PettingZoo/ConnectFour-v0
  - 类: PettingZooConnectFour
  - 入口: gym_v.envs.multi_players.pettingzoo.connectfour:PettingZooConnectFour
  - difficulty: 无命名空间控制器

- PettingZoo/GinRummy-v0
  - 类: PettingZooGinRummy
  - 入口: gym_v.envs.multi_players.pettingzoo.gin_rummy:PettingZooGinRummy
  - difficulty: 无命名空间控制器

- PettingZoo/Go-v0
  - 类: PettingZooGo
  - 入口: gym_v.envs.multi_players.pettingzoo.go:PettingZooGo
  - difficulty: 无命名空间控制器

- PettingZoo/LeducHoldem-v0
  - 类: PettingZooLeducHoldem
  - 入口: gym_v.envs.multi_players.pettingzoo.leduc_holdem:PettingZooLeducHoldem
  - difficulty: 无命名空间控制器

- PettingZoo/TexasHoldem-v0
  - 类: PettingZooTexasHoldem
  - 入口: gym_v.envs.multi_players.pettingzoo.texas_holdem:PettingZooTexasHoldem
  - difficulty: 无命名空间控制器

- PettingZoo/TexasHoldemNoLimit-v0
  - 类: PettingZooTexasHoldemNoLimit
  - 入口: gym_v.envs.multi_players.pettingzoo.texas_holdem_no_limit:PettingZooTexasHoldemNoLimit
  - difficulty: 无命名空间控制器

- PettingZoo/TicTacToe-v0
  - 类: PettingZooTicTacToe
  - 入口: gym_v.envs.multi_players.pettingzoo.tictactoe:PettingZooTicTacToe
  - difficulty: 无命名空间控制器

## RLVE

- RLVE/AdditionTable-v0
  - 类: RLVEAdditionTableEnv
  - 入口: gym_v.envs.rlve.addition_table:RLVEAdditionTableEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEAdditionTableController
  - 示例:
    - d=0: {'min_n': 3, 'max_n': 5}
    - d=1: {'min_n': 3, 'max_n': 6}
    - d=2: {'min_n': 3, 'max_n': 7}
    - d=3: {'min_n': 3, 'max_n': 8}

- RLVE/BinarioNoAdjacencyRequirement-v0
  - 类: RLVEBinarioNoAdjacencyRequirementEnv
  - 入口: gym_v.envs.rlve.binario_no_adjacency_requirement:RLVEBinarioNoAdjacencyRequirementEnv
  - difficulty: 原生

- RLVE/BinaryTreeLeafNumExpectation-v0
  - 类: RLVEBinaryTreeLeafNumExpectationEnv
  - 入口: gym_v.envs.rlve.binary_tree_leaf_num_expectation:RLVEBinaryTreeLeafNumExpectationEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEBinaryTreeLeafNumExpectationController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/BlockImage-v0
  - 类: RLVEBlockImageEnv
  - 入口: gym_v.envs.rlve.block_image:RLVEBlockImageEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEBlockImageController
  - 示例:
    - d=0: {'max_m_n': 2}
    - d=1: {'max_m_n': 3}
    - d=2: {'max_m_n': 4}
    - d=3: {'max_m_n': 5}

- RLVE/CampsitePuzzle-v0
  - 类: RLVECampsitePuzzleEnv
  - 入口: gym_v.envs.rlve.campsite_puzzle:RLVECampsitePuzzleEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVECampsitePuzzleController

- RLVE/CardColoringCounting-v0
  - 类: RLVECardColoringCountingEnv
  - 入口: gym_v.envs.rlve.card_coloring_counting:RLVECardColoringCountingEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVECardColoringCountingController
  - 示例:
    - d=0: {'N': 4}
    - d=1: {'N': 5}
    - d=2: {'N': 6}
    - d=3: {'N': 7}

- RLVE/CirculatingGrid-v0
  - 类: RLVECirculatingGridEnv
  - 入口: gym_v.envs.rlve.circulating_grid:RLVECirculatingGridEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVECirculatingGridController
  - 示例:
    - d=0: {'max_r_c': 3}
    - d=1: {'max_r_c': 4}
    - d=2: {'max_r_c': 5}
    - d=3: {'max_r_c': 6}

- RLVE/CoinSquareGame-v0
  - 类: RLVECoinSquareGameEnv
  - 入口: gym_v.envs.rlve.coin_square_game:RLVECoinSquareGameEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVECoinSquareGameController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/ColoringCounting-v0
  - 类: RLVEColoringCountingEnv
  - 入口: gym_v.envs.rlve.coloring_counting:RLVEColoringCountingEnv
  - difficulty: 原生

- RLVE/ConvexHull-v0
  - 类: RLVEConvexHullEnv
  - 入口: gym_v.envs.rlve.convex_hull:RLVEConvexHullEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEConvexHullController
  - 示例:
    - d=0: {'N': 5}
    - d=1: {'N': 6}
    - d=2: {'N': 7}
    - d=3: {'N': 8}

- RLVE/EightDigitPuzzle-v0
  - 类: RLVEEightDigitPuzzleEnv
  - 入口: gym_v.envs.rlve.eight_digit_puzzle:RLVEEightDigitPuzzleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEEightDigitPuzzleController
  - 示例:
    - d=0: {'steps': 3}
    - d=1: {'steps': 5}
    - d=2: {'steps': 7}
    - d=3: {'steps': 9}

- RLVE/FaceRightWay-v0
  - 类: RLVEFaceRightWayEnv
  - 入口: gym_v.envs.rlve.face_right_way:RLVEFaceRightWayEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEFaceRightWayController
  - 示例:
    - d=0: {'max_n': 4}
    - d=1: {'max_n': 5}
    - d=2: {'max_n': 6}
    - d=3: {'max_n': 7}

- RLVE/FbiBinaryTree-v0
  - 类: RLVEFbiBinaryTreeEnv
  - 入口: gym_v.envs.rlve.fbi_binary_tree:RLVEFbiBinaryTreeEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEFbiBinaryTreeController
  - 示例:
    - d=0: {'max_n': 2}
    - d=1: {'max_n': 3}
    - d=2: {'max_n': 4}
    - d=3: {'max_n': 5}

- RLVE/GraMinimaGame-v0
  - 类: RLVEGraMinimaGameEnv
  - 入口: gym_v.envs.rlve.gra_minima_game:RLVEGraMinimaGameEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEGraMinimaGameController
  - 示例:
    - d=0: {'n': 4}
    - d=1: {'n': 5}
    - d=2: {'n': 6}
    - d=3: {'n': 7}

- RLVE/GraphContainTreeCounting-v0
  - 类: RLVEGraphContainTreeCountingEnv
  - 入口: gym_v.envs.rlve.graph_contain_tree_counting:RLVEGraphContainTreeCountingEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEGraphContainTreeCountingController

- RLVE/GraphIsomorphism-v0
  - 类: RLVEGraphIsomorphismEnv
  - 入口: gym_v.envs.rlve.graph_isomorphism:RLVEGraphIsomorphismEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEGraphIsomorphismController

- RLVE/GridBFS-v0
  - 类: RLVEGridBFSEnv
  - 入口: gym_v.envs.rlve.grid_bfs:RLVEGridBFSEnv
  - difficulty: 原生

- RLVE/GridComponent-v0
  - 类: RLVEGridComponentEnv
  - 入口: gym_v.envs.rlve.grid_component:RLVEGridComponentEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEGridComponentController
  - 示例:
    - d=0: {'max_n_m': 4}
    - d=1: {'max_n_m': 5}
    - d=2: {'max_n_m': 6}
    - d=3: {'max_n_m': 7}

- RLVE/GridLocalMinimumCounting-v0
  - 类: RLVEGridLocalMinimumCountingEnv
  - 入口: gym_v.envs.rlve.grid_local_minimum_counting:RLVEGridLocalMinimumCountingEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEGridLocalMinimumCountingController
  - 示例:
    - d=0: {'max_n_m': 3}
    - d=1: {'max_n_m': 4}
    - d=2: {'max_n_m': 5}
    - d=3: {'max_n_m': 6}

- RLVE/GridParityConstruction-v0
  - 类: RLVEGridParityConstructionEnv
  - 入口: gym_v.envs.rlve.grid_parity_construction:RLVEGridParityConstructionEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEGridParityConstructionController
  - 示例:
    - d=0: {'max_n_m': 3}
    - d=1: {'max_n_m': 4}
    - d=2: {'max_n_m': 5}
    - d=3: {'max_n_m': 6}

- RLVE/GridTriangleCounting-v0
  - 类: RLVEGridTriangleCountingEnv
  - 入口: gym_v.envs.rlve.grid_triangle_counting:RLVEGridTriangleCountingEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEGridTriangleCountingController
  - 示例:
    - d=0: {'max_n_m': 3}
    - d=1: {'max_n_m': 4}
    - d=2: {'max_n_m': 5}
    - d=3: {'max_n_m': 6}

- RLVE/HamiltonianPath-v0
  - 类: RLVEHamiltonianPathEnv
  - 入口: gym_v.envs.rlve.hamiltonian_path:RLVEHamiltonianPathEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEHamiltonianPathController

- RLVE/HamiltonianPathExistence-v0
  - 类: RLVEHamiltonianPathExistenceEnv
  - 入口: gym_v.envs.rlve.hamiltonian_path_existence:RLVEHamiltonianPathExistenceEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEHamiltonianPathExistenceController

- RLVE/HitoriPuzzle-v0
  - 类: RLVEHitoriPuzzleEnv
  - 入口: gym_v.envs.rlve.hitori_puzzle:RLVEHitoriPuzzleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEHitoriPuzzleController
  - 示例:
    - d=0: {'max_n_m': 4}
    - d=1: {'max_n_m': 5}
    - d=2: {'max_n_m': 6}
    - d=3: {'max_n_m': 7}

- RLVE/JugPuzzle-v0
  - 类: RLVEJugPuzzleEnv
  - 入口: gym_v.envs.rlve.jug_puzzle:RLVEJugPuzzleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEJugPuzzleController
  - 示例:
    - d=0: {'max_capacity_multiple': 5}
    - d=1: {'max_capacity_multiple': 6}
    - d=2: {'max_capacity_multiple': 7}
    - d=3: {'max_capacity_multiple': 8}

- RLVE/KloBlocks-v0
  - 类: RLVEKloBlocksEnv
  - 入口: gym_v.envs.rlve.klo_blocks:RLVEKloBlocksEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEKloBlocksController
  - 示例:
    - d=0: {'max_n_m': 3}
    - d=1: {'max_n_m': 4}
    - d=2: {'max_n_m': 5}
    - d=3: {'max_n_m': 6}

- RLVE/LandformGenerationCounting-v0
  - 类: RLVELandformGenerationCountingEnv
  - 入口: gym_v.envs.rlve.landform_generation_counting:RLVELandformGenerationCountingEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVELandformGenerationCountingController
  - 示例:
    - d=0: {'max_n': 4}
    - d=1: {'max_n': 5}
    - d=2: {'max_n': 6}
    - d=3: {'max_n': 7}

- RLVE/LargestConvexPolygon-v0
  - 类: RLVELargestConvexPolygonEnv
  - 入口: gym_v.envs.rlve.largest_convex_polygon:RLVELargestConvexPolygonEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVELargestConvexPolygonController
  - 示例:
    - d=0: {'n_points': 5}
    - d=1: {'n_points': 6}
    - d=2: {'n_points': 7}
    - d=3: {'n_points': 8}

- RLVE/LargestRectangleAmongPoints-v0
  - 类: RLVELargestRectangleAmongPointsEnv
  - 入口: gym_v.envs.rlve.largest_rectangle_among_points:RLVELargestRectangleAmongPointsEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVELargestRectangleAmongPointsController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/LongestPath-v0
  - 类: RLVELongestPathEnv
  - 入口: gym_v.envs.rlve.longest_path:RLVELongestPathEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVELongestPathController

- RLVE/MagicSquarePuzzle-v0
  - 类: RLVEMagicSquarePuzzleEnv
  - 入口: gym_v.envs.rlve.magic_square_puzzle:RLVEMagicSquarePuzzleEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEMagicSquarePuzzleController

- RLVE/MatrixPermutationBothDiagonalOne-v0
  - 类: RLVEMatrixPermutationBothDiagonalOneEnv
  - 入口: gym_v.envs.rlve.matrix_permutation_both_diagonal_one:RLVEMatrixPermutationBothDiagonalOneEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMatrixPermutationBothDiagonalOneController
  - 示例:
    - d=0: {'N': 3}
    - d=1: {'N': 4}
    - d=2: {'N': 5}
    - d=3: {'N': 6}

- RLVE/MatrixPermutationMainDiagonalOne-v0
  - 类: RLVEMatrixPermutationMainDiagonalOneEnv
  - 入口: gym_v.envs.rlve.matrix_permutation_main_diagonal_one:RLVEMatrixPermutationMainDiagonalOneEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMatrixPermutationMainDiagonalOneController
  - 示例:
    - d=0: {'N': 3}
    - d=1: {'N': 4}
    - d=2: {'N': 5}
    - d=3: {'N': 6}

- RLVE/MatrixPooling-v0
  - 类: RLVEMatrixPoolingEnv
  - 入口: gym_v.envs.rlve.matrix_pooling:RLVEMatrixPoolingEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMatrixPoolingController
  - 示例:
    - d=0: {'max_n_m': 3}
    - d=1: {'max_n_m': 4}
    - d=2: {'max_n_m': 5}
    - d=3: {'max_n_m': 6}

- RLVE/MatrixRmqCounting-v0
  - 类: RLVEMatrixRmqCountingEnv
  - 入口: gym_v.envs.rlve.matrix_rmq_counting:RLVEMatrixRmqCountingEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMatrixRmqCountingController
  - 示例:
    - d=0: {'H_W_range': 2}
    - d=1: {'H_W_range': 3}
    - d=2: {'H_W_range': 4}
    - d=3: {'H_W_range': 5}

- RLVE/MaxGridPathIntersection-v0
  - 类: RLVEMaxGridPathIntersectionEnv
  - 入口: gym_v.envs.rlve.max_grid_path_intersection:RLVEMaxGridPathIntersectionEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMaxGridPathIntersectionController
  - 示例:
    - d=0: {'n': 3}
    - d=1: {'n': 4}
    - d=2: {'n': 5}
    - d=3: {'n': 6}

- RLVE/MaximumAchromaticNumber-v0
  - 类: RLVEMaximumAchromaticNumberEnv
  - 入口: gym_v.envs.rlve.maximum_achromatic_number:RLVEMaximumAchromaticNumberEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEMaximumAchromaticNumberController

- RLVE/MaximumClique-v0
  - 类: RLVEMaximumCliqueEnv
  - 入口: gym_v.envs.rlve.maximum_clique:RLVEMaximumCliqueEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEMaximumCliqueController

- RLVE/MaximumIndependentSetGrid-v0
  - 类: RLVEMaximumIndependentSetGridEnv
  - 入口: gym_v.envs.rlve.maximum_independent_set_grid:RLVEMaximumIndependentSetGridEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMaximumIndependentSetGridController
  - 示例:
    - d=0: {'max_n_m': 3}
    - d=1: {'max_n_m': 4}
    - d=2: {'max_n_m': 5}
    - d=3: {'max_n_m': 6}

- RLVE/MaximumIndependentSetTree-v0
  - 类: RLVEMaximumIndependentSetTreeEnv
  - 入口: gym_v.envs.rlve.maximum_independent_set_tree:RLVEMaximumIndependentSetTreeEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMaximumIndependentSetTreeController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/MaximumWeightMatching-v0
  - 类: RLVEMaximumWeightMatchingEnv
  - 入口: gym_v.envs.rlve.maximum_weight_matching:RLVEMaximumWeightMatchingEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEMaximumWeightMatchingController

- RLVE/MinimumChromaticNumber-v0
  - 类: RLVEMinimumChromaticNumberEnv
  - 入口: gym_v.envs.rlve.minimum_chromatic_number:RLVEMinimumChromaticNumberEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEMinimumChromaticNumberController

- RLVE/MinimumDirectedSpanningTree-v0
  - 类: RLVEMinimumDirectedSpanningTreeEnv
  - 入口: gym_v.envs.rlve.minimum_directed_spanning_tree:RLVEMinimumDirectedSpanningTreeEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEMinimumDirectedSpanningTreeController

- RLVE/MinimumDominatingSetGrid-v0
  - 类: RLVEMinimumDominatingSetGridEnv
  - 入口: gym_v.envs.rlve.minimum_dominating_set_grid:RLVEMinimumDominatingSetGridEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMinimumDominatingSetGridController
  - 示例:
    - d=0: {'max_n_m': 3}
    - d=1: {'max_n_m': 4}
    - d=2: {'max_n_m': 5}
    - d=3: {'max_n_m': 6}

- RLVE/MinimumSpanningTreeCounting-v0
  - 类: RLVEMinimumSpanningTreeCountingEnv
  - 入口: gym_v.envs.rlve.minimum_spanning_tree_counting:RLVEMinimumSpanningTreeCountingEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEMinimumSpanningTreeCountingController

- RLVE/MinimumWeightedSpanningTree-v0
  - 类: RLVEMinimumWeightedSpanningTreeEnv
  - 入口: gym_v.envs.rlve.minimum_weighted_spanning_tree:RLVEMinimumWeightedSpanningTreeEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVEMinimumWeightedSpanningTreeController

- RLVE/MixedGraphEulerianCircuit-v0
  - 类: RLVEMixedGraphEulerianCircuitEnv
  - 入口: gym_v.envs.rlve.mixed_graph_eulerian_circuit:RLVEMixedGraphEulerianCircuitEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMixedGraphEulerianCircuitController
  - 示例:
    - d=0: {'max_n': 4}
    - d=1: {'max_n': 5}
    - d=2: {'max_n': 6}
    - d=3: {'max_n': 7}

- RLVE/MoneyChargingGame-v0
  - 类: RLVEMoneyChargingGameEnv
  - 入口: gym_v.envs.rlve.money_charging_game:RLVEMoneyChargingGameEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMoneyChargingGameController
  - 示例:
    - d=0: {'n': 3}
    - d=1: {'n': 4}
    - d=2: {'n': 5}
    - d=3: {'n': 6}

- RLVE/MonochromeBlockCounting-v0
  - 类: RLVEMonochromeBlockCountingEnv
  - 入口: gym_v.envs.rlve.monochrome_block_counting:RLVEMonochromeBlockCountingEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEMonochromeBlockCountingController
  - 示例:
    - d=0: {'max_a_b': 5}
    - d=1: {'max_a_b': 6}
    - d=2: {'max_a_b': 7}
    - d=3: {'max_a_b': 8}

- RLVE/NewNimGame-v0
  - 类: RLVENewNimGameEnv
  - 入口: gym_v.envs.rlve.new_nim_game:RLVENewNimGameEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVENewNimGameController
  - 示例:
    - d=0: {'N': 3}
    - d=1: {'N': 4}
    - d=2: {'N': 5}
    - d=3: {'N': 6}

- RLVE/NinePuzzle-v0
  - 类: RLVENinePuzzleEnv
  - 入口: gym_v.envs.rlve.nine_puzzle:RLVENinePuzzleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVENinePuzzleController
  - 示例:
    - d=0: {'max_n_m': 2}
    - d=1: {'max_n_m': 3}
    - d=2: {'max_n_m': 4}
    - d=3: {'max_n_m': 4}

- RLVE/Numbrix-v0
  - 类: RLVENumbrixEnv
  - 入口: gym_v.envs.rlve.numbrix:RLVENumbrixEnv
  - difficulty: 原生

- RLVE/Patrol-v0
  - 类: RLVEPatrolEnv
  - 入口: gym_v.envs.rlve.patrol:RLVEPatrolEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEPatrolController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/PipelineArrangement-v0
  - 类: RLVEPipelineArrangementEnv
  - 入口: gym_v.envs.rlve.pipeline_arrangement:RLVEPipelineArrangementEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEPipelineArrangementController
  - 示例:
    - d=0: {'max_n': 4}
    - d=1: {'max_n': 5}
    - d=2: {'max_n': 6}
    - d=3: {'max_n': 7}

- RLVE/SkaRockGarden-v0
  - 类: RLVESkaRockGardenEnv
  - 入口: gym_v.envs.rlve.ska_rock_garden:RLVESkaRockGardenEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVESkaRockGardenController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/SkyscraperPuzzle-v0
  - 类: RLVESkyscraperPuzzleEnv
  - 入口: gym_v.envs.rlve.skyscraper_puzzle:RLVESkyscraperPuzzleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVESkyscraperPuzzleController
  - 示例:
    - d=0: {'max_n': 3}
    - d=1: {'max_n': 4}
    - d=2: {'max_n': 5}
    - d=3: {'max_n': 6}

- RLVE/SkyscraperSumPuzzle-v0
  - 类: RLVESkyscraperSumPuzzleEnv
  - 入口: gym_v.envs.rlve.skyscraper_sum_puzzle:RLVESkyscraperSumPuzzleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVESkyscraperSumPuzzleController
  - 示例:
    - d=0: {'n': 3}
    - d=1: {'n': 4}
    - d=2: {'n': 5}
    - d=3: {'n': 6}

- RLVE/SmallestCircle-v0
  - 类: RLVESmallestCircleEnv
  - 入口: gym_v.envs.rlve.smallest_circle:RLVESmallestCircleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVESmallestCircleController
  - 示例:
    - d=0: {'n_points': 5}
    - d=1: {'n_points': 6}
    - d=2: {'n_points': 7}
    - d=3: {'n_points': 8}

- RLVE/SpyNetwork-v0
  - 类: RLVESpyNetworkEnv
  - 入口: gym_v.envs.rlve.spy_network:RLVESpyNetworkEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_RLVE.RLVESpyNetworkController

- RLVE/StoneGame-v0
  - 类: RLVEStoneGameEnv
  - 入口: gym_v.envs.rlve.stone_game:RLVEStoneGameEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEStoneGameController
  - 示例:
    - d=0: {'max_sum': 10}
    - d=1: {'max_sum': 11}
    - d=2: {'max_sum': 12}
    - d=3: {'max_sum': 13}

- RLVE/StoneIntervalsGame-v0
  - 类: RLVEStoneIntervalsGameEnv
  - 入口: gym_v.envs.rlve.stone_intervals_game:RLVEStoneIntervalsGameEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEStoneIntervalsGameController
  - 示例:
    - d=0: {'max_n': 3}
    - d=1: {'max_n': 4}
    - d=2: {'max_n': 5}
    - d=3: {'max_n': 6}

- RLVE/SumManhattanCurvedSurface-v0
  - 类: RLVESumManhattanCurvedSurfaceEnv
  - 入口: gym_v.envs.rlve.sum_manhattan_curved_surface:RLVESumManhattanCurvedSurfaceEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVESumManhattanCurvedSurfaceController
  - 示例:
    - d=0: {'min_n': 10, 'max_n': 30}
    - d=1: {'min_n': 10, 'max_n': 31}
    - d=2: {'min_n': 10, 'max_n': 32}
    - d=3: {'min_n': 10, 'max_n': 33}

- RLVE/SumTriangleArea-v0
  - 类: RLVESumTriangleAreaEnv
  - 入口: gym_v.envs.rlve.sum_triangle_area:RLVESumTriangleAreaEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVESumTriangleAreaController
  - 示例:
    - d=0: {'max_n': 3}
    - d=1: {'max_n': 4}
    - d=2: {'max_n': 5}
    - d=3: {'max_n': 6}

- RLVE/TetrisAttack-v0
  - 类: RLVETetrisAttackEnv
  - 入口: gym_v.envs.rlve.tetris_attack:RLVETetrisAttackEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVETetrisAttackController
  - 示例:
    - d=0: {'max_n': 4}
    - d=1: {'max_n': 5}
    - d=2: {'max_n': 6}
    - d=3: {'max_n': 7}

- RLVE/TreeAddOneEdgeDiameter-v0
  - 类: RLVETreeAddOneEdgeDiameterEnv
  - 入口: gym_v.envs.rlve.tree_add_one_edge_diameter:RLVETreeAddOneEdgeDiameterEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVETreeAddOneEdgeDiameterController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/TreeCenter-v0
  - 类: RLVETreeCenterEnv
  - 入口: gym_v.envs.rlve.tree_center:RLVETreeCenterEnv
  - difficulty: 原生

- RLVE/TreeChangeOneEdgeDiameter-v0
  - 类: RLVETreeChangeOneEdgeDiameterEnv
  - 入口: gym_v.envs.rlve.tree_change_one_edge_diameter:RLVETreeChangeOneEdgeDiameterEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVETreeChangeOneEdgeDiameterController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/TreeColoring-v0
  - 类: RLVETreeColoringEnv
  - 入口: gym_v.envs.rlve.tree_coloring:RLVETreeColoringEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVETreeColoringController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/TreeDistanceEqualTriadCounting-v0
  - 类: RLVETreeDistanceEqualTriadCountingEnv
  - 入口: gym_v.envs.rlve.tree_distance_equal_triad_counting:RLVETreeDistanceEqualTriadCountingEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVETreeDistanceEqualTriadCountingController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/TreeEvenPartitioning-v0
  - 类: RLVETreeEvenPartitioningEnv
  - 入口: gym_v.envs.rlve.tree_even_partitioning:RLVETreeEvenPartitioningEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVETreeEvenPartitioningController
  - 示例:
    - d=0: {'max_n': 4}
    - d=1: {'max_n': 5}
    - d=2: {'max_n': 6}
    - d=3: {'max_n': 7}

- RLVE/TreeTopologicalSequenceCounting-v0
  - 类: RLVETreeTopologicalSequenceCountingEnv
  - 入口: gym_v.envs.rlve.tree_topological_sequence_counting:RLVETreeTopologicalSequenceCountingEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVETreeTopologicalSequenceCountingController
  - 示例:
    - d=0: {'max_n': 5}
    - d=1: {'max_n': 6}
    - d=2: {'max_n': 7}
    - d=3: {'max_n': 8}

- RLVE/TwiddlePuzzle-v0
  - 类: RLVETwiddlePuzzleEnv
  - 入口: gym_v.envs.rlve.twiddle_puzzle:RLVETwiddlePuzzleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVETwiddlePuzzleController
  - 示例:
    - d=0: {'steps': 2}
    - d=1: {'steps': 3}
    - d=2: {'steps': 4}
    - d=3: {'steps': 5}

- RLVE/VisibleLine-v0
  - 类: RLVEVisibleLineEnv
  - 入口: gym_v.envs.rlve.visible_line:RLVEVisibleLineEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEVisibleLineController
  - 示例:
    - d=0: {'max_n': 3}
    - d=1: {'max_n': 4}
    - d=2: {'max_n': 5}
    - d=3: {'max_n': 6}

- RLVE/WarehouseConstruction-v0
  - 类: RLVEWarehouseConstructionEnv
  - 入口: gym_v.envs.rlve.warehouse_construction:RLVEWarehouseConstructionEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEWarehouseConstructionController
  - 示例:
    - d=0: {'n': 3}
    - d=1: {'n': 4}
    - d=2: {'n': 5}
    - d=3: {'n': 6}

- RLVE/WeightedBinarytree-v0
  - 类: RLVEWeightedBinarytreeEnv
  - 入口: gym_v.envs.rlve.weighted_binarytree:RLVEWeightedBinarytreeEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEWeightedBinarytreeController
  - 示例:
    - d=0: {'max_n': 4}
    - d=1: {'max_n': 5}
    - d=2: {'max_n': 6}
    - d=3: {'max_n': 7}

- RLVE/WhackAMole-v0
  - 类: RLVEWhackAMoleEnv
  - 入口: gym_v.envs.rlve.whack_a_mole:RLVEWhackAMoleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_RLVE.RLVEWhackAMoleController
  - 示例:
    - d=0: {'max_n_m': 3}
    - d=1: {'max_n_m': 4}
    - d=2: {'max_n_m': 5}
    - d=3: {'max_n_m': 6}

## ReasoningGym

- ReasoningGym/Arc1D-v0
  - 类: ReasoningGymArc1DEnv
  - 入口: gym_v.envs.reasongym.arc_1d:ReasoningGymArc1DEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/BinaryMatrix-v0
  - 类: ReasoningGymBinaryMatrixEnv
  - 入口: gym_v.envs.reasongym.binary_matrix:ReasoningGymBinaryMatrixEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/CircuitLogic-v0
  - 类: ReasoningGymCircuitLogicEnv
  - 入口: gym_v.envs.reasongym.circuit_logic:ReasoningGymCircuitLogicEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/GameOfLife-v0
  - 类: ReasoningGymGameOfLifeEnv
  - 入口: gym_v.envs.reasongym.game_of_life:ReasoningGymGameOfLifeEnv
  - difficulty: 原生

- ReasoningGym/Kakurasu-v0
  - 类: ReasoningGymKakurasuEnv
  - 入口: gym_v.envs.reasongym.kakurasu:ReasoningGymKakurasuEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/KnightSwap-v0
  - 类: ReasoningGymKnightSwapEnv
  - 入口: gym_v.envs.reasongym.knight_swap:ReasoningGymKnightSwapEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/LargestIsland-v0
  - 类: ReasoningGymLargestIslandEnv
  - 入口: gym_v.envs.reasongym.largest_island:ReasoningGymLargestIslandEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/Maze-v0
  - 类: ReasoningGymMazeEnv
  - 入口: gym_v.envs.reasongym.maze:ReasoningGymMazeEnv
  - difficulty: 原生

- ReasoningGym/MiniSudoku-v0
  - 类: ReasoningGymMiniSudokuEnv
  - 入口: gym_v.envs.reasongym.mini_sudoku:ReasoningGymMiniSudokuEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/NQueens-v0
  - 类: ReasoningGymNQueensEnv
  - 入口: gym_v.envs.reasongym.n_queens:ReasoningGymNQueensEnv
  - difficulty: 原生

- ReasoningGym/RectangleCount-v0
  - 类: ReasoningGymRectangleCountEnv
  - 入口: gym_v.envs.reasongym.rectangle_count:ReasoningGymRectangleCountEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/RotateMatrix-v0
  - 类: ReasoningGymRotateMatrixEnv
  - 入口: gym_v.envs.reasongym.rotate_matrix:ReasoningGymRotateMatrixEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/RottenOranges-v0
  - 类: ReasoningGymRottenOrangesEnv
  - 入口: gym_v.envs.reasongym.rotten_oranges:ReasoningGymRottenOrangesEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/ShortestPath-v0
  - 类: ReasoningGymShortestPathEnv
  - 入口: gym_v.envs.reasongym.shortest_path:ReasoningGymShortestPathEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/SpiralMatrix-v0
  - 类: ReasoningGymSpiralMatrixEnv
  - 入口: gym_v.envs.reasongym.spiral_matrix:ReasoningGymSpiralMatrixEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/Sudoku-v0
  - 类: ReasoningGymSudokuEnv
  - 入口: gym_v.envs.reasongym.sudoku:ReasoningGymSudokuEnv
  - difficulty: 原生

- ReasoningGym/Survo-v0
  - 类: ReasoningGymSurvoEnv
  - 入口: gym_v.envs.reasongym.survo:ReasoningGymSurvoEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

- ReasoningGym/TowerOfHanoi-v0
  - 类: ReasoningGymTowerOfHanoiEnv
  - 入口: gym_v.envs.reasongym.tower_of_hanoi:ReasoningGymTowerOfHanoiEnv
  - difficulty: 原生

- ReasoningGym/Tsumego-v0
  - 类: ReasoningGymTsumegoEnv
  - 入口: gym_v.envs.reasongym.tsumego:ReasoningGymTsumegoEnv
  - difficulty: 控制器导入失败: cannot import name 'CompositeController' from 'gym_v.utils.parameter_controller' (/Users/geniusgu/Code/gym-unified/gym-v-pr64/gym_v/utils/parameter_controller.py)

## Retro

- Retro/Airstriker-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/AlteredBeast-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/CastleOfIllusion-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/CastlevaniaBloodlines-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/Columns-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/DynamiteHeaddy-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/GoldenAxe-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/KidChameleon-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/MortalKombatII-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/SpaceHarrierII-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/StreetsOfRage2-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/Strider-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

- Retro/ThunderForceIII-v0
  - 类: RetroGymVEnv
  - 入口: gym_v.envs.stable_retro:RetroGymVEnv
  - difficulty: 无命名空间控制器

## Sphinx

- Sphinx/OddOneOut-v0
  - 类: SphinxOddOneOutEnv
  - 入口: gym_v.envs.sphinx.odd_one_out:SphinxOddOneOutEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Sphinx.SphinxGridController
  - 示例:
    - d=0: {'grid_size': 3, 'num_colors': 2}
    - d=1: {'grid_size': 4, 'num_colors': 2}
    - d=2: {'grid_size': 5, 'num_colors': 2}
    - d=3: {'grid_size': 6, 'num_colors': 3}

- Sphinx/OddOneOutPoly-v0
  - 类: SphinxOddOneOutPolyEnv
  - 入口: gym_v.envs.sphinx.odd_one_out:SphinxOddOneOutPolyEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Sphinx.SphinxPolyController
  - 示例:
    - d=0: {'num_points': 5, 'grid_divisions': 6}
    - d=1: {'num_points': 6, 'grid_divisions': 7}
    - d=2: {'num_points': 7, 'grid_divisions': 8}
    - d=3: {'num_points': 8, 'grid_divisions': 9}

- Sphinx/SequenceCompletion-v0
  - 类: SphinxSequenceCompletionEnv
  - 入口: gym_v.envs.sphinx.sequence_completion:SphinxSequenceCompletionEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Sphinx.SphinxSequenceGridController
  - 示例:
    - d=0: {'grid_size': 3, 'num_colors': 2, 'sequence_length': 3}
    - d=1: {'grid_size': 4, 'num_colors': 2, 'sequence_length': 4}
    - d=2: {'grid_size': 5, 'num_colors': 2, 'sequence_length': 5}
    - d=3: {'grid_size': 6, 'num_colors': 3, 'sequence_length': 6}

- Sphinx/SequenceCompletionPoly-v0
  - 类: SphinxSequenceCompletionPolyEnv
  - 入口: gym_v.envs.sphinx.sequence_completion:SphinxSequenceCompletionPolyEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Sphinx.SphinxSequencePolyController
  - 示例:
    - d=0: {'num_points': 5, 'grid_divisions': 6, 'sequence_length': 3}
    - d=1: {'num_points': 6, 'grid_divisions': 7, 'sequence_length': 4}
    - d=2: {'num_points': 7, 'grid_divisions': 8, 'sequence_length': 5}
    - d=3: {'num_points': 8, 'grid_divisions': 9, 'sequence_length': 6}

- Sphinx/SymmetryFill-v0
  - 类: SphinxSymmetryFillEnv
  - 入口: gym_v.envs.sphinx.symmetry_fill:SphinxSymmetryFillEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Sphinx.SphinxSymmetryFillGridController
  - 示例:
    - d=0: {'cell_grid_size': 3, 'num_colors': 2}
    - d=1: {'cell_grid_size': 4, 'num_colors': 2}
    - d=2: {'cell_grid_size': 5, 'num_colors': 2}
    - d=3: {'cell_grid_size': 6, 'num_colors': 3}

- Sphinx/SymmetryFillPoly-v0
  - 类: SphinxSymmetryFillPolyEnv
  - 入口: gym_v.envs.sphinx.symmetry_fill:SphinxSymmetryFillPolyEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_Sphinx.SphinxStyleController

- Sphinx/TransformResult-v0
  - 类: SphinxTransformResultEnv
  - 入口: gym_v.envs.sphinx.transform_result:SphinxTransformResultEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Sphinx.SphinxGridController
  - 示例:
    - d=0: {'grid_size': 3, 'num_colors': 2}
    - d=1: {'grid_size': 4, 'num_colors': 2}
    - d=2: {'grid_size': 5, 'num_colors': 2}
    - d=3: {'grid_size': 6, 'num_colors': 3}

- Sphinx/TransformResultPoly-v0
  - 类: SphinxTransformResultPolyEnv
  - 入口: gym_v.envs.sphinx.transform_result:SphinxTransformResultPolyEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_Sphinx.SphinxPolyController
  - 示例:
    - d=0: {'num_points': 5, 'grid_divisions': 6}
    - d=1: {'num_points': 6, 'grid_divisions': 7}
    - d=2: {'num_points': 7, 'grid_divisions': 8}
    - d=3: {'num_points': 8, 'grid_divisions': 9}

## TextArena

- TextArena/Alquerque-v0
  - 类: TextArenaAlquerque
  - 入口: gym_v.envs.multi_players.textarena.alquerque:TextArenaAlquerque
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/Breakthrough-v0
  - 类: TextArenaBreakthrough
  - 入口: gym_v.envs.multi_players.textarena.breakthrough:TextArenaBreakthrough
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/ConnectFour-v0
  - 类: TextArenaConnectFour
  - 入口: gym_v.envs.multi_players.textarena.connectfour:TextArenaConnectFour
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/Crosswords-v0
  - 类: TextArenaCrosswordsEnv
  - 入口: gym_v.envs.textarena.crosswords:TextArenaCrosswordsEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaCrosswordsController
  - 示例:
    - d=0: {'hardcore': False, 'num_words': 3}
    - d=1: {'hardcore': False, 'num_words': 5}
    - d=2: {'hardcore': True, 'num_words': 7}
    - d=3: {'hardcore': True, 'num_words': 7}

- TextArena/Crusade-v0
  - 类: TextArenaCrusade
  - 入口: gym_v.envs.multi_players.textarena.crusade:TextArenaCrusade
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/FifteenPuzzle-v0
  - 类: TextArenaFifteenPuzzleEnv
  - 入口: gym_v.envs.textarena.fifteenpuzzle:TextArenaFifteenPuzzleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaFifteenPuzzleController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/FrozenLake-v0
  - 类: TextArenaFrozenLakeEnv
  - 入口: gym_v.envs.textarena.frozenlake:TextArenaFrozenLakeEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaFrozenLakeController
  - 示例:
    - d=0: {'size': 4, 'num_holes': 2}
    - d=1: {'size': 4, 'num_holes': 3}
    - d=2: {'size': 5, 'num_holes': 4}
    - d=3: {'size': 5, 'num_holes': 5}

- TextArena/Game2048-v0
  - 类: TextArenaGame2048Env
  - 入口: gym_v.envs.textarena.game2048:TextArenaGame2048Env
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaGame2048Controller
  - 示例:
    - d=0: {'target_tile': 128}
    - d=1: {'target_tile': 256}
    - d=2: {'target_tile': 512}
    - d=3: {'target_tile': 1024}

- TextArena/LightsOut-v0
  - 类: TextArenaLightsOutEnv
  - 入口: gym_v.envs.textarena.lightsout:TextArenaLightsOutEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaLightsOutController
  - 示例:
    - d=0: {'size': 3}
    - d=1: {'size': 4}
    - d=2: {'size': 5}
    - d=3: {'size': 6}

- TextArena/LinesOfAction-v0
  - 类: TextArenaLinesOfAction
  - 入口: gym_v.envs.multi_players.textarena.linesofaction:TextArenaLinesOfAction
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/Minesweeper-v0
  - 类: TextArenaMinesweeperEnv
  - 入口: gym_v.envs.textarena.minesweeper:TextArenaMinesweeperEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaMinesweeperController
  - 示例:
    - d=0: {'rows': 5, 'cols': 5, 'num_mines': 5}
    - d=1: {'rows': 5, 'cols': 5, 'num_mines': 7}
    - d=2: {'rows': 6, 'cols': 6, 'num_mines': 9}
    - d=3: {'rows': 6, 'cols': 6, 'num_mines': 11}

- TextArena/Nim-v0
  - 类: TextArenaNim
  - 入口: gym_v.envs.multi_players.textarena.nim:TextArenaNim
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/Othello-v0
  - 类: TextArenaOthello
  - 入口: gym_v.envs.multi_players.textarena.othello:TextArenaOthello
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/PegJump-v0
  - 类: TextArenaPegJumpEnv
  - 入口: gym_v.envs.textarena.pegjump:TextArenaPegJumpEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaPegJumpController
  - 示例:
    - d=0: {'initial_empty': 1}
    - d=1: {'initial_empty': 4}
    - d=2: {'initial_empty': 5}
    - d=3: {'initial_empty': 13}

- TextArena/RushHour-v0
  - 类: TextArenaRushHourEnv
  - 入口: gym_v.envs.textarena.rushhour:TextArenaRushHourEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaRushHourController
  - 示例:
    - d=0: {'difficulty': 'easy'}
    - d=1: {'difficulty': 'medium'}
    - d=2: {'difficulty': 'hard'}
    - d=3: {'difficulty': 'hard'}

- TextArena/SimpleTak-v0
  - 类: TextArenaSimpleTak
  - 入口: gym_v.envs.multi_players.textarena.simpletak:TextArenaSimpleTak
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/Sokoban-v0
  - 类: TextArenaSokobanEnv
  - 入口: gym_v.envs.textarena.sokoban:TextArenaSokobanEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaSokobanController
  - 示例:
    - d=0: {'dim_room': (6, 6), 'num_boxes': 2}
    - d=1: {'dim_room': (6, 6), 'num_boxes': 2}
    - d=2: {'dim_room': (7, 7), 'num_boxes': 2}
    - d=3: {'dim_room': (7, 7), 'num_boxes': 3}

- TextArena/Sudoku-v0
  - 类: TextArenaSudokuEnv
  - 入口: gym_v.envs.textarena.sudoku:TextArenaSudokuEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaSudokuController
  - 示例:
    - d=0: {'clues': 17}
    - d=1: {'clues': 17}
    - d=2: {'clues': 17}
    - d=3: {'clues': 17}

- TextArena/TowerOfHanoi-v0
  - 类: TextArenaTowerOfHanoiEnv
  - 入口: gym_v.envs.textarena.towerofhanoi:TextArenaTowerOfHanoiEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaTowerOfHanoiController
  - 示例:
    - d=0: {'num_disks': 3}
    - d=1: {'num_disks': 4}
    - d=2: {'num_disks': 5}
    - d=3: {'num_disks': 6}

- TextArena/UltimateTicTacToe-v0
  - 类: TextArenaUltimateTicTacToe
  - 入口: gym_v.envs.multi_players.textarena.ultimatetictactoe:TextArenaUltimateTicTacToe
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/WildTicTacToe-v0
  - 类: TextArenaWildTicTacToe
  - 入口: gym_v.envs.multi_players.textarena.wildtictactoe:TextArenaWildTicTacToe
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaDefaultController
  - 示例:
    - d=0: {}
    - d=1: {}
    - d=2: {}
    - d=3: {}

- TextArena/WordSearch-v0
  - 类: TextArenaWordSearchEnv
  - 入口: gym_v.envs.textarena.wordsearch:TextArenaWordSearchEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaWordSearchController
  - 示例:
    - d=0: {'hardcore': False}
    - d=1: {'hardcore': False}
    - d=2: {'hardcore': False}
    - d=3: {'hardcore': True}

- TextArena/Wordle-v0
  - 类: TextArenaWordleEnv
  - 入口: gym_v.envs.textarena.wordle:TextArenaWordleEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_TextArena.TextArenaWordleController
  - 示例:
    - d=0: {'word_length': 4}
    - d=1: {'word_length': 5}
    - d=2: {'word_length': 6}
    - d=3: {'word_length': 7}

## VGRP

- VGRP/Battleships-v0
  - 类: VGRPBattleshipsEnv
  - 入口: gym_v.envs.vgrp.battleships:VGRPBattleshipsEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_VGRP.VGRPBattleshipsController

- VGRP/Binairo-v0
  - 类: VGRPBinairoEnv
  - 入口: gym_v.envs.vgrp.binairo:VGRPBinairoEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_VGRP.VGRPBinairoController
  - 示例:
    - d=0: {'size': 4}
    - d=1: {'size': 6}
    - d=2: {'size': 8}
    - d=3: {'size': 10}

- VGRP/Futoshiki-v0
  - 类: VGRPFutoshikiEnv
  - 入口: gym_v.envs.vgrp.futoshiki:VGRPFutoshikiEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_VGRP.VGRPSudokuController
  - 示例:
    - d=0: {'size': 4}
    - d=1: {'size': 5}
    - d=2: {'size': 6}
    - d=3: {'size': 7}

- VGRP/Hitori-v0
  - 类: VGRPHitoriEnv
  - 入口: gym_v.envs.vgrp.hitori:VGRPHitoriEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_VGRP.VGRPDefaultController
  - 示例:
    - d=0: {'size': 6}
    - d=1: {'size': 7}
    - d=2: {'size': 8}
    - d=3: {'size': 9}

- VGRP/Renzoku-v0
  - 类: VGRPRenzokuEnv
  - 入口: gym_v.envs.vgrp.renzoku:VGRPRenzokuEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_VGRP.VGRPSudokuController
  - 示例:
    - d=0: {'size': 4}
    - d=1: {'size': 5}
    - d=2: {'size': 6}
    - d=3: {'size': 7}

- VGRP/StarBattle-v0
  - 类: VGRPStarBattleEnv
  - 入口: gym_v.envs.vgrp.starbattle:VGRPStarBattleEnv
  - difficulty: 控制器错误: name 'clamp_index' is not defined
  - 控制器: _difficulty_controller_VGRP.VGRPStarBattleController

- VGRP/Thermometers-v0
  - 类: VGRPThermometersEnv
  - 入口: gym_v.envs.vgrp.thermometers:VGRPThermometersEnv
  - difficulty: 控制器
  - 控制器: _difficulty_controller_VGRP.VGRPDefaultController
  - 示例:
    - d=0: {'size': 6}
    - d=1: {'size': 7}
    - d=2: {'size': 8}
    - d=3: {'size': 9}
