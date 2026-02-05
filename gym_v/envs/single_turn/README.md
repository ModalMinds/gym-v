# Single Turn RG 环境分类

共 140 个环境，分为 8 个类别。

**数据来源说明**：
- **ReasoningGym**: reasoning-gym 项目的环境
- **RLVE**: RLVE 数据集的环境
- **GameRL**: GameRL 项目的游戏问答环境
- **VGRP**: Visual Grid Reasoning Puzzles 数据集
- **Perception**: 感知类数据集
- **Sphinx**: Sphinx 视觉推理数据集

---

## Arc (1)

**类别定义**：抽象推理任务，需要从少量输入输出示例中归纳出变换规则并应用到新输入。

**特征**：
- 基于 ARC (Abstraction and Reasoning Corpus) 数据集
- 强调模式识别和规则归纳能力
- 没有明确的算法，需要"理解"变换逻辑

| 环境 | Source | 描述 | 分类理由 |
|-----|--------|------|---------|
| arc_1d | ReasoningGym | 一维 ARC 抽象推理任务，根据输入输出示例推断变换规则 | 来自 RG arc/ 目录，属于抽象推理任务 |

---

## Algorithmic (33)

**类别定义**：需要执行特定算法或模拟过程的任务，包括矩阵运算、动态规划、博弈论、细胞自动机模拟等。

**特征**：
- 有明确的计算规则或算法步骤
- 包括模拟类任务（生命游戏、图灵机）
- 包括博弈论问题（判断先手必胜）
- 包括计数和组合问题

| 环境 | Source | 描述 | 分类理由 |
|-----|--------|------|---------|
| addition_table | RLVE | 填写加法表中缺失的数字 | 数学运算表格填充 |
| binary_matrix | ReasoningGym | 计算二值矩阵中每个格子到最近 0 的曼哈顿距离 | 来自 RG algorithmic/，矩阵 BFS 算法 |
| binary_tree_leaf_num_expectation | RLVE | 计算随机二叉树的叶子节点数期望 | 概率计算，需要递归/动态规划 |
| card_coloring_counting | RLVE | 计算卡片涂色方案数 | 组合计数问题 |
| circulating_grid | RLVE | 循环网格中的路径计数 | 网格上的动态规划 |
| coin_square_game | RLVE | 硬币方格博弈，判断先手是否必胜 | 博弈论，需要分析必胜策略 |
| coloring_counting | RLVE | 图着色方案计数 | 组合计数问题 |
| face_right_way | RLVE | 翻转奶牛使其全部朝向正确方向的最少操作数 | 贪心/区间翻转算法 |
| fbi_binary_tree | RLVE | FBI 二叉树结构判断 | 树结构递归判断 |
| game_of_life | ReasoningGym | 康威生命游戏，预测若干步后的网格状态 | 来自 RG algorithmic/，细胞自动机模拟 |
| gra_minima_game | RLVE | 博弈论问题，找最优策略 | 博弈论分析 |
| grid_bfs | RLVE | 网格 BFS 最短路径 | BFS 算法应用 |
| grid_local_minimum_counting | RLVE | 统计网格中的局部最小值个数 | 网格遍历统计 |
| grid_triangle_counting | RLVE | 统计网格中的三角形个数 | 几何计数，需要枚举算法 |
| landform_generation_counting | RLVE | 地形生成方案计数 | 动态规划计数 |
| langton_ant | GameRL | 兰顿蚂蚁模拟，预测若干步后的状态 | 细胞自动机模拟，类似 game_of_life |
| lifegame | GameRL | 生命游戏状态预测 | 细胞自动机模拟，类似 game_of_life |
| matrix_permutation_both_diagonal_one | RLVE | 矩阵行列置换使两条对角线全为 1 | 矩阵置换算法 |
| matrix_permutation_main_diagonal_one | RLVE | 矩阵行列置换使主对角线全为 1 | 矩阵置换算法 |
| matrix_pooling | RLVE | 矩阵池化操作结果计算 | 矩阵运算 |
| max_grid_path_intersection | RLVE | 网格路径最大交点数 | 路径规划优化 |
| money_charging_game | RLVE | 充值博弈问题 | 博弈论分析 |
| monochrome_block_counting | RLVE | 单色块计数 | 组合计数 |
| new_nim_game | RLVE | Nim 博弈变种 | 博弈论，Nim 游戏分析 |
| rotate_matrix | ReasoningGym | 矩阵旋转后的结果 | 来自 RG algorithmic/，矩阵变换 |
| rotten_oranges | ReasoningGym | 腐烂橘子传播，计算全部腐烂所需时间 | 来自 RG algorithmic/，多源 BFS |
| spiral_matrix | ReasoningGym | 螺旋矩阵遍历 | 来自 RG algorithmic/，矩阵遍历算法 |
| stone_game | RLVE | 石子博弈，判断先手是否必胜 | 博弈论分析 |
| stone_intervals_game | RLVE | 石子区间博弈 | 博弈论，区间 DP |
| turing_machine_2d | GameRL | 二维图灵机模拟 | 计算模型模拟，类似细胞自动机 |
| warehouse_construction | RLVE | 仓库建设优化问题 | 优化算法 |
| weighted_binarytree | RLVE | 带权二叉树路径计算 | 树上动态规划 |
| whack_a_mole | RLVE | 打地鼠最优策略 | 贪心/优化算法 |

---

## Cognition (8)

**类别定义**：侧重于视觉认知和模式识别的任务，测试对颜色、形状、数量、图形变换、3D空间结构等视觉特征的感知和推理能力。

**特征**：
- 强调视觉感知和模式识别
- 涉及颜色、形状、数量的识别
- 包括图形序列、对称性、变换等视觉推理
- 包括 3D 空间结构理解
- 来自 RG cognition/ 和 Sphinx 的分类标准

| 环境 | Source | 描述 | 分类理由 |
|-----|--------|------|---------|
| hue | GameRL | 颜色图案识别与匹配 | 颜色感知任务，需要识别和匹配色彩模式 |
| maze_3d | GameRL | 三维迷宫导航 | 3D 空间理解，认知推理 |
| odd_one_out | Sphinx | 找出不同的图形 | 视觉差异识别，认知推理 |
| rectangle_count | ReasoningGym | 统计图像中的矩形个数 | 来自 RG cognition/，视觉计数任务 |
| rubiks_cube | GameRL | 魔方状态问答 | 3D 结构理解，认知推理 |
| sequence_completion | Sphinx | 图形序列补全 | 视觉模式识别，认知推理 |
| symmetry_fill | Sphinx | 对称图形填充 | 视觉对称性理解，认知推理 |
| transform_result | Sphinx | 图形变换结果预测 | 视觉变换理解，认知推理 |

---

## Geometry (9)

**类别定义**：涉及几何计算的任务，包括计算坐标、面积、凸包、最小覆盖圆等几何问题。

**特征**：
- 需要几何知识（坐标计算、面积公式）
- 涉及计算几何算法（凸包、最小圆覆盖）
- 处理点、线、多边形等几何对象

| 环境 | Source | 描述 | 分类理由 |
|-----|--------|------|---------|
| convex_hull | RLVE | 计算点集的凸包 | 经典计算几何问题 |
| largest_convex_polygon | RLVE | 找出点集中面积最大的凸多边形 | 计算几何优化问题 |
| largest_rectangle_among_points | RLVE | 找出点集中面积最大的矩形 | 几何搜索问题 |
| pipeline_arrangement | RLVE | 管道排列优化问题 | 空间几何排列 |
| ska_rock_garden | RLVE | 日式石庭设计问题 | 空间布局几何问题 |
| smallest_circle | RLVE | 找出覆盖所有点的最小圆 | 最小覆盖圆算法 |
| sum_triangle_area | RLVE | 计算三角形面积和 | 几何面积计算 |
| tangram | GameRL | 七巧板拼图问题 | 几何形状拼接与变换 |
| visible_line | RLVE | 可见线段计算 | 计算几何可见性问题 |

---

## Graphs (28)

**类别定义**：图论相关任务，包括图的遍历、最短路径、生成树、匹配、着色等经典图论问题。

**特征**：
- 处理图或树数据结构
- 涉及图论算法（BFS/DFS、最短路、MST）
- 包括 NP 难问题（最大团、哈密顿路径）

| 环境 | Source | 描述 | 分类理由 |
|-----|--------|------|---------|
| graph_contain_tree_counting | RLVE | 图中包含特定树的方案数 | 图中子结构计数 |
| graph_isomorphism | RLVE | 判断两个图是否同构 | 图同构判定问题 |
| grid_component | RLVE | 网格连通分量计数 | 连通分量算法 |
| hamiltonian_path | RLVE | 找出哈密顿路径 | 经典图论 NP 问题 |
| hamiltonian_path_existence | RLVE | 判断哈密顿路径是否存在 | 哈密顿路径存在性判定 |
| largest_island | ReasoningGym | 找出最大岛屿面积 | 来自 RG graphs/，连通分量问题 |
| longest_path | RLVE | 找出图中最长路径 | 图上路径问题 |
| maximum_achromatic_number | RLVE | 计算图的最大无色数 | 图着色理论 |
| maximum_clique | RLVE | 找出图的最大团 | 经典图论 NP 问题 |
| maximum_independent_set_grid | RLVE | 网格最大独立集 | 独立集问题 |
| maximum_independent_set_tree | RLVE | 树的最大独立集 | 树上 DP 求独立集 |
| maximum_weight_matching | RLVE | 最大权匹配 | 图匹配算法 |
| minimum_chromatic_number | RLVE | 计算图的色数 | 图着色问题 |
| minimum_directed_spanning_tree | RLVE | 最小有向生成树 | 有向图生成树 |
| minimum_dominating_set_grid | RLVE | 网格最小支配集 | 支配集问题 |
| minimum_spanning_tree_counting | RLVE | 最小生成树计数 | MST 计数问题 |
| minimum_weighted_spanning_tree | RLVE | 最小权生成树 | 经典 MST 问题 |
| mixed_graph_eulerian_circuit | RLVE | 混合图欧拉回路 | 欧拉回路问题 |
| patrol | RLVE | 巡逻路径规划 | 图上路径规划 |
| shortest_path | ReasoningGym | 最短路径计算 | 来自 RG graphs/，经典最短路问题 |
| spy_network | RLVE | 间谍网络问题 | 图上覆盖/传播问题 |
| tree_add_one_edge_diameter | RLVE | 树加一条边后的直径 | 树的直径问题 |
| tree_center | RLVE | 找出树的中心 | 树的中心算法 |
| tree_change_one_edge_diameter | RLVE | 树改一条边后的直径 | 树结构修改问题 |
| tree_coloring | RLVE | 树着色问题 | 树上着色 |
| tree_distance_equal_triad_counting | RLVE | 树中等距三元组计数 | 树上距离计数 |
| tree_even_partitioning | RLVE | 树的均匀划分 | 树分割问题 |
| tree_topological_sequence_counting | RLVE | 树的拓扑序列计数 | 树上拓扑排序计数 |

---

## Logic (10)

**类别定义**：需要逻辑推理和约束满足的谜题，通过已知条件推断未知信息。

**特征**：
- 基于约束条件进行推理
- 需要排除法、假设验证等逻辑技巧
- 类似数独的网格约束满足问题
- 包括电路逻辑等形式化推理

| 环境 | Source | 描述 | 分类理由 |
|-----|--------|------|---------|
| battleships | VGRP | 战舰谜题，根据提示推断舰船位置 | 约束满足，需要根据行列提示推理 |
| binairo | VGRP | 二进制数独，填充 0/1 满足约束 | 约束满足，类数独规则 |
| circuit_logic | ReasoningGym | 逻辑电路输出计算 | 来自 RG logic/，布尔逻辑推理 |
| futoshiki | VGRP | 不等式数独 | 约束满足，数独 + 不等式约束 |
| hitori | VGRP | 黑白格谜题 | 约束满足，需要逻辑排除 |
| renzoku | VGRP | 连续数独 | 约束满足，数独 + 连续性约束 |
| star_battle | GameRL | 星星战役谜题问答 | 约束满足，行列区域约束 |
| starbattle | VGRP | 星星战役谜题求解 | 约束满足，行列区域约束 |
| tents | GameRL | 帐篷谜题，在树旁放置帐篷 | 约束满足，位置约束推理 |
| thermometers | VGRP | 温度计谜题 | 约束满足，连续填充约束 |

---

## Puzzles (39)

**类别定义**：经典谜题和游戏问答，侧重于状态操作、路径规划或游戏状态理解。

**特征**：
- 经典益智游戏（推盘、纸牌、迷宫）
- 游戏状态问答（问当前局面的某个属性）
- 操作序列规划（如何从 A 状态到 B 状态）
- 来自 RG games/ 的分类标准

| 环境 | Source | 描述 | 分类理由 |
|-----|--------|------|---------|
| binario_no_adjacency_requirement | RLVE | 简化版二进制填充 | 网格填充谜题 |
| campsite_puzzle | RLVE | 露营地谜题 | 网格放置谜题 |
| chess_ranger | GameRL | 棋子移动范围问答 | 棋类游戏状态问答 |
| eight_digit_puzzle | RLVE | 八数码推盘 | 经典推盘谜题 |
| freecell | GameRL | 空当接龙问答 | 纸牌游戏状态问答 |
| grid_parity_construction | RLVE | 网格奇偶性构造 | 网格构造谜题 |
| hitori_puzzle | RLVE | Hitori 谜题变种 | 网格谜题 |
| jewel2 | GameRL | 宝石消除游戏问答 | 消除游戏状态问答 |
| jug_puzzle | RLVE | 倒水问题 | 经典量杯问题 |
| kakurasu | ReasoningGym | Kakurasu 谜题 | 来自 RG games/，网格谜题 |
| klo_blocks | RLVE | 方块消除问题 | 消除类谜题 |
| klondike | GameRL | 纸牌接龙问答 | 纸牌游戏状态问答 |
| knight_swap | ReasoningGym | 骑士交换位置 | 来自 RG games/，棋子移动谜题 |
| magic_square_puzzle | RLVE | 幻方填充 | 经典数字谜题 |
| maze | ReasoningGym | 迷宫寻路 | 来自 RG games/，路径规划 |
| maze_qa | GameRL | 迷宫问答 | 迷宫状态问答 |
| mini_sudoku | ReasoningGym | 小型数独 | 来自 RG games/，经典数独 |
| n_queens | ReasoningGym | N 皇后问题 | 来自 RG games/，经典放置问题 |
| nine_puzzle | RLVE | 九宫格推盘 | 推盘谜题 |
| numbrix | RLVE | 数字连线谜题 | 路径连线谜题 |
| pacman | GameRL | 吃豆人问答 | 游戏状态问答 |
| pyramidchess | GameRL | 金字塔棋问答 | 棋类游戏问答 |
| rhythm_game | GameRL | 节奏游戏问答 | 游戏状态问答 |
| skyscraper_puzzle | RLVE | 摩天楼谜题 | 视角推理谜题 |
| skyscraper_sum_puzzle | RLVE | 摩天楼求和谜题 | 摩天楼谜题变种 |
| snake | GameRL | 贪吃蛇问答 | 游戏状态问答 |
| sokoban | GameRL | 推箱子问答 | 经典推箱子游戏问答 |
| space_invaders | GameRL | 太空侵略者问答 | 游戏状态问答 |
| spider_solitaire | GameRL | 蜘蛛纸牌问答 | 纸牌游戏问答 |
| survo | ReasoningGym | Survo 谜题 | 来自 RG games/，网格谜题 |
| tetris | GameRL | 俄罗斯方块问答 | 游戏状态问答 |
| tetris_attack | RLVE | 方块攻击 | 消除类谜题 |
| tictactoe | GameRL | 井字棋问答 | 棋类游戏问答 |
| tower_of_hanoi | ReasoningGym | 汉诺塔 | 来自 RG games/，经典递归谜题 |
| tsumego | ReasoningGym | 围棋死活题 | 来自 RG games/，围棋局部问题 |
| twiddle_puzzle | RLVE | 旋转拼图 | 旋转类谜题 |
| ultra_tictactoe | GameRL | 超级井字棋问答 | 棋类游戏问答 |
| word_search | GameRL | 单词搜索 | 文字搜索谜题 |
| zuma | GameRL | 祖玛问答 | 消除游戏问答 |

---

## Perception (12)

**类别定义**：从图像中提取结构化信息的任务，需要理解图表、图形、3D 结构等视觉内容。

**特征**：
- 输入包含需要"看懂"的图像
- 任务是从图像提取数据或结构
- 涉及图表读取、图结构识别、3D 理解

| 环境 | Source | 描述 | 分类理由 |
|-----|--------|------|---------|
| chart_to_table | Perception | 从图表提取数据表格 | 图表视觉理解 |
| contour_plot | Perception | 等高线图数值读取 | 科学图表理解 |
| dag_to_topo_order | Perception | 从 DAG 图像提取拓扑排序 | 图结构视觉识别 |
| flow_network | Perception | 流网络最大流计算 | 从图像理解网络结构 |
| function_graph | Perception | 从函数图像识别函数表达式 | 函数图像理解 |
| graph_to_adjacency | Perception | 从图像提取邻接矩阵 | 图结构视觉识别 |
| graph_to_mst | Perception | 从图像计算最小生成树 | 图结构视觉理解 + 算法 |
| parametric_curve | Perception | 参数曲线识别 | 曲线图像理解 |
| polar_plot | Perception | 极坐标图读取 | 科学图表理解 |
| threed_reconstruction | GameRL | 三维重建问答 | 3D 视觉理解 |
| tree_to_traversal | Perception | 从树图像提取遍历序列 | 树结构视觉识别 |
| vector_field | Perception | 向量场分析 | 科学图表理解 |
