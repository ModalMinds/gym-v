# Reward Validation Report

**Generated:** 2026-02-07 21:22:20
**Seeds per env:** 5
**Total environments:** 116
**Total time:** 157.2s

## Summary

| Check | Pass | Fail | Rate |
|-------|------|------|------|
| Oracle answer = 1.0 | 115 | 1 | 99.1% |
| Empty answer = 0.0 | 113 | 3 | 97.4% |
| Perturbed answer < 1.0 | 111 | 5 | 95.7% |
| **All checks** | **109** | **7** | **94.0%** |

## By Category

| Category | Total | All Pass | Oracle | Empty | Perturbed |
|----------|-------|----------|--------|-------|-----------|
| Algorithmic | 21 | 21/21 | 21/21 | 21/21 | 21/21 |
| Arc | 3 | 1/3 | 3/3 | 1/3 | 3/3 |
| Cognition | 8 | 7/8 | 8/8 | 8/8 | 7/8 |
| Geometry | 7 | 6/7 | 6/7 | 6/7 | 6/7 |
| Graphs | 25 | 25/25 | 25/25 | 25/25 | 25/25 |
| Logic | 17 | 16/17 | 17/17 | 17/17 | 16/17 |
| Perception | 12 | 11/12 | 12/12 | 12/12 | 11/12 |
| Puzzles | 23 | 22/23 | 23/23 | 23/23 | 22/23 |

## Detailed Results

| # | Environment | Oracle (=1.0) | Empty (=0.0) | Perturbed (<1.0) | Time |
|---|-------------|---------------|--------------|------------------|------|
| 1 | Algorithmic/AdditionTable-v0 | PASS | PASS | PASS | 4.3s |
| 2 | Algorithmic/BinaryMatrix-v0 | PASS | PASS | PASS | 4.5s |
| 3 | Algorithmic/CirculatingGrid-v0 | PASS | PASS | PASS | 0.0s |
| 4 | Algorithmic/CoinSquareGame-v0 | PASS | PASS | PASS | 0.0s |
| 5 | Algorithmic/FaceRightWay-v0 | PASS | PASS | PASS | 0.2s |
| 6 | Algorithmic/GameOfLife-v0 | PASS | PASS | PASS | 0.1s |
| 7 | Algorithmic/GraMinimaGame-v0 | PASS | PASS | PASS | 0.1s |
| 8 | Algorithmic/GridBFS-v0 | PASS | PASS | PASS | 0.1s |
| 9 | Algorithmic/GridLocalMinimumCounting-v0 | PASS | PASS | PASS | 0.0s |
| 10 | Algorithmic/LandformGenerationCounting-v0 | PASS | PASS | PASS | 0.1s |
| 11 | Algorithmic/LangtonAnt-QA-v0 | PASS | PASS | PASS | 0.1s |
| 12 | Algorithmic/Lifegame-QA-v0 | PASS | PASS | PASS | 0.0s |
| 13 | Algorithmic/MatrixPermutationBothDiagonalOne-v0 | PASS | PASS | PASS | 0.0s |
| 14 | Algorithmic/MatrixPermutationMainDiagonalOne-v0 | PASS | PASS | PASS | 0.0s |
| 15 | Algorithmic/MaxGridPathIntersection-v0 | PASS | PASS | PASS | 0.1s |
| 16 | Algorithmic/MonochromeBlockCounting-v0 | PASS | PASS | PASS | 0.1s |
| 17 | Algorithmic/RotateMatrix-v0 | PASS | PASS | PASS | 0.1s |
| 18 | Algorithmic/RottenOranges-v0 | PASS | PASS | PASS | 0.3s |
| 19 | Algorithmic/SpiralMatrix-v0 | PASS | PASS | PASS | 0.1s |
| 20 | Algorithmic/StoneIntervalsGame-v0 | PASS | PASS | PASS | 0.1s |
| 21 | Algorithmic/TuringMachine2d-QA-v0 | PASS | PASS | PASS | 4.7s |
| 22 | Arc/Arc1D-v0 | PASS | PASS | PASS | 0.4s |
| 23 | Arc/ArcAgi-v0 | PASS | **FAIL** | PASS | 6.3s |
| 24 | Arc/ReArc-v0 | PASS | **FAIL** | PASS | 0.3s |
| 25 | Cognition/Hue-QA-v0 | PASS | PASS | **FAIL** | 0.2s |
| 26 | Cognition/Maze3D-QA-v0 | PASS | PASS | PASS | 2.9s |
| 27 | Cognition/OddOneOutPoly-v0 | PASS | PASS | PASS | 0.2s |
| 28 | Cognition/RectangleCount-v0 | PASS | PASS | PASS | 0.3s |
| 29 | Cognition/RubiksCube-QA-v0 | PASS | PASS | PASS | 8.6s |
| 30 | Cognition/SequenceCompletionPoly-v0 | PASS | PASS | PASS | 0.5s |
| 31 | Cognition/SymmetryFillPoly-v0 | PASS | PASS | PASS | 1.4s |
| 32 | Cognition/TransformResultPoly-v0 | PASS | PASS | PASS | 0.4s |
| 33 | Geometry/ConvexHull-v0 | PASS | PASS | PASS | 0.0s |
| 34 | Geometry/LargestRectangleAmongPoints-v0 | **FAIL** | **FAIL** | **FAIL** | 0.6s |
| 35 | Geometry/SkaRockGarden-v0 | PASS | PASS | PASS | 0.1s |
| 36 | Geometry/SmallestCircle-v0 | PASS | PASS | PASS | 0.8s |
| 37 | Geometry/SumTriangleArea-v0 | PASS | PASS | PASS | 1.1s |
| 38 | Geometry/Tangram-QA-v0 | PASS | PASS | PASS | 0.1s |
| 39 | Geometry/VisibleLine-v0 | PASS | PASS | PASS | 0.1s |
| 40 | Graphs/FbiBinaryTree-v0 | PASS | PASS | PASS | 0.2s |
| 41 | Graphs/GraphContainTreeCounting-v0 | PASS | PASS | PASS | 0.1s |
| 42 | Graphs/GraphIsomorphism-v0 | PASS | PASS | PASS | 0.0s |
| 43 | Graphs/GridComponent-v0 | PASS | PASS | PASS | 0.0s |
| 44 | Graphs/HamiltonianPath-v0 | PASS | PASS | PASS | 0.1s |
| 45 | Graphs/LargestIsland-v0 | PASS | PASS | PASS | 0.0s |
| 46 | Graphs/LongestPath-v0 | PASS | PASS | PASS | 0.2s |
| 47 | Graphs/MaximumAchromaticNumber-v0 | PASS | PASS | PASS | 0.1s |
| 48 | Graphs/MaximumClique-v0 | PASS | PASS | PASS | 0.1s |
| 49 | Graphs/MaximumIndependentSetGrid-v0 | PASS | PASS | PASS | 0.2s |
| 50 | Graphs/MaximumIndependentSetTree-v0 | PASS | PASS | PASS | 0.1s |
| 51 | Graphs/MaximumWeightMatching-v0 | PASS | PASS | PASS | 0.1s |
| 52 | Graphs/MinimumChromaticNumber-v0 | PASS | PASS | PASS | 0.1s |
| 53 | Graphs/MinimumDirectedSpanningTree-v0 | PASS | PASS | PASS | 0.1s |
| 54 | Graphs/MinimumSpanningTreeCounting-v0 | PASS | PASS | PASS | 0.1s |
| 55 | Graphs/MixedGraphEulerianCircuit-v0 | PASS | PASS | PASS | 0.1s |
| 56 | Graphs/Patrol-v0 | PASS | PASS | PASS | 0.2s |
| 57 | Graphs/ShortestPath-v0 | PASS | PASS | PASS | 0.2s |
| 58 | Graphs/TreeCenter-v0 | PASS | PASS | PASS | 0.1s |
| 59 | Graphs/TreeChangeOneEdgeDiameter-v0 | PASS | PASS | PASS | 0.1s |
| 60 | Graphs/TreeColoring-v0 | PASS | PASS | PASS | 0.1s |
| 61 | Graphs/TreeDistanceEqualTriadCounting-v0 | PASS | PASS | PASS | 0.1s |
| 62 | Graphs/TreeEvenPartitioning-v0 | PASS | PASS | PASS | 0.1s |
| 63 | Graphs/TreeTopologicalSequenceCounting-v0 | PASS | PASS | PASS | 0.1s |
| 64 | Graphs/WeightedBinarytree-v0 | PASS | PASS | PASS | 0.1s |
| 65 | Logic/Binairo-v0 | PASS | PASS | PASS | 0.1s |
| 66 | Logic/BinarioNoAdjacencyRequirement-v0 | PASS | PASS | PASS | 0.0s |
| 67 | Logic/CampsitePuzzle-v0 | PASS | PASS | PASS | 0.0s |
| 68 | Logic/CircuitLogic-v0 | PASS | PASS | PASS | 0.4s |
| 69 | Logic/Futoshiki-v0 | PASS | PASS | PASS | 0.1s |
| 70 | Logic/GridParityConstruction-v0 | PASS | PASS | PASS | 0.0s |
| 71 | Logic/Kakurasu-v0 | PASS | PASS | **FAIL** | 0.1s |
| 72 | Logic/MagicSquarePuzzle-v0 | PASS | PASS | PASS | 0.1s |
| 73 | Logic/MiniSudoku-v0 | PASS | PASS | PASS | 0.0s |
| 74 | Logic/NQueens-v0 | PASS | PASS | PASS | 0.2s |
| 75 | Logic/Numbrix-v0 | PASS | PASS | PASS | 0.0s |
| 76 | Logic/Renzoku-v0 | PASS | PASS | PASS | 0.3s |
| 77 | Logic/SkyscraperPuzzle-v0 | PASS | PASS | PASS | 0.0s |
| 78 | Logic/StarBattle-QA-v0 | PASS | PASS | PASS | 0.1s |
| 79 | Logic/Survo-v0 | PASS | PASS | PASS | 0.1s |
| 80 | Logic/Tents-QA-v0 | PASS | PASS | PASS | 0.5s |
| 81 | Logic/Thermometers-v0 | PASS | PASS | PASS | 0.1s |
| 82 | Perception/3DReconstruction-QA-v0 | PASS | PASS | PASS | 5.3s |
| 83 | Perception/ChartToTable-v0 | PASS | PASS | PASS | 1.6s |
| 84 | Perception/ContourPlot-v0 | PASS | PASS | PASS | 3.4s |
| 85 | Perception/DAGToTopoOrder-v0 | PASS | PASS | PASS | 27.7s |
| 86 | Perception/FlowNetwork-v0 | PASS | PASS | **FAIL** | 1.8s |
| 87 | Perception/FunctionGraph-v0 | PASS | PASS | PASS | 2.0s |
| 88 | Perception/GraphToAdjacency-v0 | PASS | PASS | PASS | 1.8s |
| 89 | Perception/GraphToMST-v0 | PASS | PASS | PASS | 3.3s |
| 90 | Perception/ParametricCurve-v0 | PASS | PASS | PASS | 2.4s |
| 91 | Perception/PolarPlot-v0 | PASS | PASS | PASS | 3.3s |
| 92 | Perception/TreeToTraversal-v0 | PASS | PASS | PASS | 1.6s |
| 93 | Perception/VectorField-v0 | PASS | PASS | PASS | 4.6s |
| 94 | Puzzles/ChessRanger-QA-v0 | PASS | PASS | PASS | 2.0s |
| 95 | Puzzles/EightDigitPuzzle-v0 | PASS | PASS | PASS | 0.1s |
| 96 | Puzzles/Freecell-QA-v0 | PASS | PASS | PASS | 0.5s |
| 97 | Puzzles/Jewel2-QA-v0 | PASS | PASS | PASS | 21.0s |
| 98 | Puzzles/KloBlocks-v0 | PASS | PASS | PASS | 0.0s |
| 99 | Puzzles/KnightSwap-v0 | PASS | PASS | PASS | 1.5s |
| 100 | Puzzles/Maze-QA-v0 | PASS | PASS | PASS | 0.1s |
| 101 | Puzzles/NinePuzzle-v0 | PASS | PASS | PASS | 0.0s |
| 102 | Puzzles/Pacman-QA-v0 | PASS | PASS | PASS | 0.1s |
| 103 | Puzzles/PyramidChess-QA-v0 | PASS | PASS | PASS | 17.7s |
| 104 | Puzzles/RhythmGame-QA-v0 | PASS | PASS | **FAIL** | 0.1s |
| 105 | Puzzles/Snake-QA-v0 | PASS | PASS | PASS | 0.1s |
| 106 | Puzzles/SpaceInvaders-QA-v0 | PASS | PASS | PASS | 0.1s |
| 107 | Puzzles/SpiderSolitaire-QA-v0 | PASS | PASS | PASS | 0.2s |
| 108 | Puzzles/Tetris-QA-v0 | PASS | PASS | PASS | 0.1s |
| 109 | Puzzles/TetrisAttack-v0 | PASS | PASS | PASS | 0.1s |
| 110 | Puzzles/TicTacToe-QA-v0 | PASS | PASS | PASS | 0.0s |
| 111 | Puzzles/TowerOfHanoi-v0 | PASS | PASS | PASS | 0.1s |
| 112 | Puzzles/Tsumego-v0 | PASS | PASS | PASS | 0.1s |
| 113 | Puzzles/TwiddlePuzzle-v0 | PASS | PASS | PASS | 0.1s |
| 114 | Puzzles/UltraTicTacToe-QA-v0 | PASS | PASS | PASS | 0.2s |
| 115 | Puzzles/WordSearch-QA-v0 | PASS | PASS | PASS | 0.4s |
| 116 | Puzzles/Zuma-QA-v0 | PASS | PASS | PASS | 9.7s |

## Failure Details

### Arc/ArcAgi-v0

- **seed=1653**: empty reward = 0.05 (expected 0.0)
- **seed=89084**: empty reward = 0.05 (expected 0.0)
- **seed=30187**: empty reward = 0.05 (expected 0.0)
- **seed=69992**: empty reward = 0.05 (expected 0.0)
- **seed=47283**: empty reward = 0.05 (expected 0.0)

### Arc/ReArc-v0

- **seed=9211**: empty reward = 0.05 (expected 0.0)
- **seed=77028**: empty reward = 0.05 (expected 0.0)
- **seed=3812**: empty reward = 0.05 (expected 0.0)
- **seed=10075**: empty reward = 0.05 (expected 0.0)
- **seed=97835**: empty reward = 0.05 (expected 0.0)

### Cognition/Hue-QA-v0

- **seed=79792**: perturbed reward = 1.0 (expected < 1.0), perturbed='2'
  - oracle answer: `4`

### Geometry/LargestRectangleAmongPoints-v0

- **seed=45350**: oracle reward = None (expected 1.0); empty reward = None (expected 0.0); perturbed reward = None (expected < 1.0), perturbed=''; error: ValueError: cannot reshape array of size 10240000 into shape (800,800,4)
  - oracle answer: ``
- **seed=7799**: oracle reward = None (expected 1.0); empty reward = None (expected 0.0); perturbed reward = None (expected < 1.0), perturbed=''; error: ValueError: cannot reshape array of size 10240000 into shape (800,800,4)
  - oracle answer: ``
- **seed=8873**: oracle reward = None (expected 1.0); empty reward = None (expected 0.0); perturbed reward = None (expected < 1.0), perturbed=''; error: ValueError: cannot reshape array of size 10240000 into shape (800,800,4)
  - oracle answer: ``
- **seed=58419**: oracle reward = None (expected 1.0); empty reward = None (expected 0.0); perturbed reward = None (expected < 1.0), perturbed=''; error: ValueError: cannot reshape array of size 10240000 into shape (800,800,4)
  - oracle answer: ``
- **seed=56279**: oracle reward = None (expected 1.0); empty reward = None (expected 0.0); perturbed reward = None (expected < 1.0), perturbed=''; error: ValueError: cannot reshape array of size 10240000 into shape (800,800,4)
  - oracle answer: ``

### Logic/Kakurasu-v0

- **seed=29257**: perturbed reward = 1.0 (expected < 1.0), perturbed='0 0 0 0 1
0 1 1 0 0
1 0 0 0 0
1 0 1 1 1_WRONG'
  - oracle answer: `0 0 0 0 1
0 1 1 0 0
1 0 0 0 0
1 0 1 1 1`

### Perception/FlowNetwork-v0

- **seed=87396**: perturbed reward = 1.0 (expected < 1.0), perturbed='{"max_flow": 13, "PourMe": "S", "sink": "T"}'
  - oracle answer: `{"max_flow": 13, "source": "S", "sink": "T"}`
- **seed=67165**: perturbed reward = 1.0 (expected < 1.0), perturbed='{"max_flow": 9, "sourqe": "S", "sink": "T"}'
  - oracle answer: `{"max_flow": 9, "source": "S", "sink": "T"}`

### Puzzles/RhythmGame-QA-v0

- **seed=88939**: perturbed reward = 1.0 (expected < 1.0), perturbed='2'
  - oracle answer: `4`
