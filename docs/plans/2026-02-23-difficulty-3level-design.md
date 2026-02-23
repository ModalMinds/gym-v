# 3-Level Difficulty System Redesign

**Document Date:** 2026-02-23
**Status:** Design Specification
**Version:** 1.0

## Overview

This document specifies the redesign of the difficulty system from a 10-level (0-9) preset system to a **simplified 3-level system** that maps to meaningful difficulty increases across all 100+ environments in gym-v.

### Key Design Decisions

- **Levels:** 0 (default), 1 (harder), 2 (hardest)
- **Level 0 Semantics:** Empty dict `{}` → equivalent to not passing difficulty, preserving original environment behavior
- **Level 1 Semantics:** Moderate parameter increase that noticeably increases problem complexity
- **Level 2 Semantics:** Near-maximum valid parameters without breaking environment validity
- **Validation Requirement:** Accuracy must be **monotonically decreasing** across levels: `acc(0) > acc(1) > acc(2)`

### Goals

1. **Simplicity:** Reduce cognitive load—3 levels are intuitive compared to 10
2. **Consistency:** All environments follow the same difficulty philosophy
3. **Measurability:** Clear accuracy degradation validates design
4. **Backward Compatibility:** Level 0 produces identical behavior to no difficulty argument

---

## Architecture

### Implementation Principle

Each environment's `make()` function accepts an optional `difficulty` parameter:

```python
def make(env_id, **kwargs):
    # ... existing logic ...
    if 'difficulty' in kwargs:
        difficulty = kwargs.pop('difficulty')
        if difficulty in ENV_DIFFICULTY_PRESETS:
            param_updates = ENV_DIFFICULTY_PRESETS[difficulty]
            kwargs = _deep_merge(kwargs, param_updates)
    return env_class(**kwargs)
```

### Parameter Merging Strategy

- Use `_deep_merge()` to handle nested dictionaries (e.g., `dataset_kwargs` for reasoning-gym based envs)
- Explicit parameters in `kwargs` **override** preset defaults
- Presets are applied **before** environment instantiation, not during

### Preset Structure

```python
ENV_DIFFICULTY_PRESETS = {
    0: {},  # Default: no parameter changes
    1: {...},  # Moderate difficulty increase
    2: {...}   # Maximum reasonable difficulty
}
```

---

## Preset Proposals by Category

### Algorithmic (21 envs)

| # | Environment | Default Params | Level 1 (harder) | Level 2 (hardest) |
|---|---|---|---|---|
| 1 | AdditionTable | `min_n=3, max_n=10` | `min_n=8, max_n=18` | `min_n=15, max_n=26` |
| 2 | CirculatingGrid | `max_r_c=6` | `max_r_c=10` | `max_r_c=15` |
| 3 | CoinSquareGame | `max_n=10, weight_multiple=3` | `max_n=18, weight_multiple=5` | `max_n=28, weight_multiple=8` |
| 4 | FaceRightWay | `max_n=10` | `max_n=20` | `max_n=30` |
| 5 | GraMinimaGame | `max_n=6` | `max_n=12` | `max_n=20` |
| 6 | GridBFS | `max_n_m=6` | `max_n_m=10` | `max_n_m=15` |
| 7 | GridLocalMinimumCounting | `max_n_m=6` | `max_n_m=10` | `max_n_m=15` |
| 8 | GridTriangleCounting | `max_n_m=6` | `max_n_m=10` | `max_n_m=15` |
| 9 | LandformGenerationCounting | `max_n=10` | `max_n=18` | `max_n=28` |
| 10 | MatrixPermutationBothDiagonalOne | `max_n_m=4` | `max_n_m=6` | `max_n_m=8` |
| 11 | MatrixPermutationMainDiagonalOne | `max_n_m=4` | `max_n_m=6` | `max_n_m=8` |
| 12 | MatrixPooling | `max_n_m=6` | `max_n_m=10` | `max_n_m=15` |
| 13 | MatrixRMQCounting | `max_n_m=4` | `max_n_m=7` | `max_n_m=10` |
| 14 | MaxGridPathIntersection | `n=5` | `n=8` | `n=12` |
| 15 | MonochromeBlockCounting | `max_n_m=6` | `max_n_m=10` | `max_n_m=15` |
| 16 | StoneIntervalsGame | `max_n=10` | `max_n=18` | `max_n=28` |
| 17 | TuringMachine2d-QA | `num_states=2, grid_size=5, num_steps=5` | `num_states=3, grid_size=7, num_steps=8` | `num_states=4, grid_size=10, num_steps=12` |
| 18 | BinaryTreeLeafNumExpectation | `max_n=6` | `max_n=10` | `max_n=15` |
| 19 | CardColoringCounting | `max_n=6` | `max_n=10` | `max_n=15` |
| 20 | MoneyChargingGame | `max_n=6` | `max_n=12` | `max_n=20` |
| 21 | (Reserved for future) | — | — | — |

**Notes:**
- `NewNimGame` is skipped: N is set via `reset()` options rather than `__init__` kwargs
- All size/dimension increases follow geometric progression (~1.5-2× per level)

---

### Cognition (10 envs)

| # | Environment | Default Params | Level 1 (harder) | Level 2 (hardest) |
|---|---|---|---|---|
| 1 | FlowNetwork | `min_nodes=4, max_nodes=8, min_capacity=1, max_capacity=10` | `min_nodes=8, max_nodes=14, max_capacity=25` | `min_nodes=12, max_nodes=20, max_capacity=40` |
| 2 | OddOneOut | `num_points=16` | `num_points=25` | `num_points=36` |
| 3 | OddOneOutPoly | `num_points=16` | `num_points=25` | `num_points=36` |
| 4 | SequenceCompletion | `num_points=7` | `num_points=12` | `num_points=18` |
| 5 | SequenceCompletionPoly | `num_points=7` | `num_points=12` | `num_points=18` |
| 6 | SymmetryFill | `num_points=10` | `num_points=20` | `num_points=30` |
| 7 | SymmetryFillPoly | `num_points=10` | `num_points=20` | `num_points=30` |
| 8 | TransformResult | `num_points=10` | `num_points=16` | `num_points=24` |
| 9 | TransformResultPoly | `num_points=10` | `num_points=16` | `num_points=24` |
| 10 | TreeToTraversal | `max_n=8` | `max_n=14` | `max_n=20` |

**Notes:**
- Visual reasoning environments focus on `num_points` or sample size increases
- Geometric progression: 1.5-1.6× per level for consistency

---

### Geometry (8 envs)

| # | Environment | Default Params | Level 1 (harder) | Level 2 (hardest) |
|---|---|---|---|---|
| 1 | ConvexHull | `N=8` | `N=15` | `N=25` |
| 2 | LargestConvexPolygon | `max_n=6` | `max_n=10` | `max_n=15` |
| 3 | LargestRectangleAmongPoints | `max_n=8` | `max_n=14` | `max_n=22` |
| 4 | SkaRockGarden | `max_n=10` | `max_n=18` | `max_n=28` |
| 5 | SmallestCircle | `N=8` | `N=15` | `N=25` |
| 6 | SumTriangleArea | `max_n=10` | `max_n=18` | `max_n=28` |
| 7 | VisibleLine | `N=8` | `N=15` | `N=25` |
| 8 | SumManhattanCurvedSurface | `max_n=6` | `max_n=10` | `max_n=15` |

**Notes:**
- Point cloud size is the primary difficulty driver
- Consistent scaling: ~1.5-2.8× growth across levels

---

### Graphs (25 envs)

| # | Environment | Default Params | Level 1 (harder) | Level 2 (hardest) |
|---|---|---|---|---|
| 1 | FbiBinaryTree | `max_n=4` | `max_n=7` | `max_n=10` |
| 2 | GraphContainTreeCounting | `max_n=8` | `max_n=14` | `max_n=20` |
| 3 | GraphIsomorphism | `max_n=8` | `max_n=14` | `max_n=20` |
| 4 | GridComponent | `max_n_m=6` | `max_n_m=10` | `max_n_m=15` |
| 5 | HamiltonianPath | `max_n=8` | `max_n=12` | `max_n=16` |
| 6 | HamiltonianPathExistence | `max_n=8` | `max_n=12` | `max_n=16` |
| 7 | LongestPath | `max_n=8, edge_density=0.3` | `max_n=14, edge_density=0.5` | `max_n=20, edge_density=0.7` |
| 8 | MaximumAchromaticNumber | `max_n=8` | `max_n=14` | `max_n=20` |
| 9 | MaximumClique | `max_n=8, edge_density=0.3` | `max_n=14, edge_density=0.5` | `max_n=20, edge_density=0.7` |
| 10 | MaximumIndependentSetGrid | `max_n_m=4` | `max_n_m=6` | `max_n_m=8` |
| 11 | MaximumIndependentSetTree | `max_n=8` | `max_n=14` | `max_n=20` |
| 12 | MaximumWeightMatching | `max_n=8` | `max_n=14` | `max_n=20` |
| 13 | MinimumChromaticNumber | `max_n=8, edge_density=0.3` | `max_n=14, edge_density=0.5` | `max_n=20, edge_density=0.7` |
| 14 | MinimumDirectedSpanningTree | `max_n=8` | `max_n=14` | `max_n=20` |
| 15 | MinimumDominatingSetGrid | `max_n_m=4` | `max_n_m=6` | `max_n_m=8` |
| 16 | MinimumSpanningTreeCounting | `max_n=8` | `max_n=14` | `max_n=20` |
| 17 | MinimumWeightedSpanningTree | `max_n=8` | `max_n=14` | `max_n=20` |
| 18 | MixedGraphEulerianCircuit | `max_n=8` | `max_n=14` | `max_n=20` |
| 19 | Patrol | `max_n=8` | `max_n=14` | `max_n=20` |
| 20 | TreeChangeOneEdgeDiameter | `N=8` | `N=14` | `N=20` |
| 21 | TreeColoring | `max_n=8` | `max_n=14` | `max_n=20` |
| 22 | TreeDistanceEqualTriadCounting | `max_n=8` | `max_n=14` | `max_n=20` |
| 23 | TreeEvenPartitioning | `max_n=8` | `max_n=14` | `max_n=20` |
| 24 | TreeTopologicalSequenceCounting | `max_n=8` | `max_n=14` | `max_n=20` |
| 25 | WeightedBinarytree | `max_n=8` | `max_n=14` | `max_n=20` |

**Notes:**
- Graph size (node count) is primary difficulty factor
- Edge density increases for graph coloring and clique problems to increase hardness
- TreeCenter is not registered, so it is skipped
- Consistent 1.5-2.5× node scaling per level

---

### Logic (17 envs)

| # | Environment | Default Params | Level 1 (harder) | Level 2 (hardest) |
|---|---|---|---|---|
| 1 | Binairo | `size=6, num_hints=12` | `size=8, num_hints=10` | `size=10, num_hints=8` |
| 2 | BinarioNoAdjacencyRequirement | `max_n_m=4, sparsity=0.5` | `max_n_m=6, sparsity=0.35` | `max_n_m=8, sparsity=0.2` |
| 3 | CampsitePuzzle | `max_n_m=4, sparsity=0.5` | `max_n_m=6, sparsity=0.35` | `max_n_m=8, sparsity=0.2` |
| 4 | CircuitLogic | `dataset_kwargs={min_terms:2, max_terms:5, min_inputs:2, max_inputs:4, neg_prob:0.3}` | `dataset_kwargs={min_terms:5, max_terms:8, min_inputs:3, max_inputs:6, neg_prob:0.4}` | `dataset_kwargs={min_terms:8, max_terms:12, min_inputs:5, max_inputs:8, neg_prob:0.5}` |
| 5 | Futoshiki | `size=5` | `size=7` | `size=9` |
| 6 | GridParityConstruction | `max_n_m=4` | `max_n_m=7` | `max_n_m=10` |
| 7 | Kakurasu | `dataset_kwargs={min_rows:3, max_rows:5, min_cols:3, max_cols:5}` | `dataset_kwargs={min_rows:5, max_rows:7, min_cols:5, max_cols:7}` | `dataset_kwargs={min_rows:7, max_rows:9, min_cols:7, max_cols:9}` |
| 8 | MagicSquarePuzzle | `min_n=3, max_n=5, sparsity=0.5` | `min_n=5, max_n=8, sparsity=0.35` | `min_n=7, max_n=12, sparsity=0.2` |
| 9 | MiniSudoku | `dataset_kwargs={min_empty:8, max_empty:14}` | `dataset_kwargs={min_empty:14, max_empty:20}` | `dataset_kwargs={min_empty:22, max_empty:30}` |
| 10 | NQueens | `dataset_kwargs={n:8, min_remove:1, max_remove:5}` | `dataset_kwargs={n:10, min_remove:3, max_remove:9}` | `dataset_kwargs={n:12, min_remove:5, max_remove:11}` |
| 11 | Numbrix | `max_n_m=4, sparsity=0.5` | `max_n_m=6, sparsity=0.35` | `max_n_m=8, sparsity=0.2` |
| 12 | Renzoku | `size=9` | `size=16` | `size=25` |
| 13 | SkyscraperPuzzle | `n=3` | `n=5` | `n=7` |
| 14 | StarBattle-QA | `grid_size=6, stars_per_region=1` | `grid_size=8, stars_per_region=1` | `grid_size=10, stars_per_region=2` |
| 15 | Survo | `dataset_kwargs={min_board_size:5, max_board_size:7, min_empty:5, max_empty:8}` | `dataset_kwargs={min_board_size:5, max_board_size:7, min_empty:5, max_empty:8}` | `dataset_kwargs={min_board_size:7, max_board_size:9, min_empty:8, max_empty:12}` |
| 16 | Tents-QA | `grid_size=[13,13], num_trees=random` | `grid_size=[13,13], num_trees=17` | `grid_size=[17,17], num_trees=25` |
| 17 | Thermometers | `size=5` | `size=7` | `size=10` |

**Notes:**
- For reasoning-gym based envs, difficulty is applied via `dataset_kwargs` nested dict merge
- Sparsity decreases with difficulty (fewer hints/clues = harder)
- Grid size and constraint ranges increase with difficulty

---

### Puzzles (19 envs)

| # | Environment | Default Params | Level 1 (harder) | Level 2 (hardest) |
|---|---|---|---|---|
| 1 | ChessRanger-QA | `num_pieces=6` | `num_pieces=10` | `num_pieces=16` |
| 2 | EightDigitPuzzle | `n=3, m=3, steps=10` | `n=4, m=4, steps=16` | `n=5, m=5, steps=24` |
| 3 | Freecell-QA | `cascade_number=random` | `cascade_number=6` | `cascade_number=8` |
| 4 | Jewel2-QA | `size=5` | `size=7` | `size=10` |
| 5 | KloBlocks | `N=10` | `N=16` | `N=24` |
| 6 | KnightSwap | `dataset_kwargs={min_nodes:5, max_nodes:9, max_steps:20}` | `dataset_kwargs={min_nodes:9, max_nodes:14, max_steps:30}` | `dataset_kwargs={min_nodes:12, max_nodes:18, max_steps:40}` |
| 7 | Maze-QA | `size="small"` | `size="medium"` | `size="large"` |
| 8 | NinePuzzle | `max_n_m=3, steps=5` | `max_n_m=4, steps=8` | `max_n_m=5, steps=12` |
| 9 | Pacman-QA | `grid_size=16, wall_ratio=0.1` | `grid_size=22, wall_ratio=0.15` | `grid_size=30, wall_ratio=0.2` |
| 10 | PyramidChess-QA | `plot_level="Easy"` | `plot_level="Medium"` | `plot_level="Hard"` |
| 11 | RhythmGame-QA | `difficulty=random` | `difficulty="Medium"` | `difficulty="Hard"` |
| 12 | Snake-QA | `width=10, height=10` | `width=16, height=16, initial_snake_length=[20,40]` | `width=22, height=22, initial_snake_length=[35,60]` |
| 13 | SpaceInvaders-QA | `enemy_rows=4, enemy_cols=6` | `enemy_rows=5, enemy_cols=8, enemy_area_rows=10` | `enemy_rows=5, enemy_cols=10, enemy_area_rows=12` |
| 14 | SpiderSolitaire-QA | `num_waste=10` | `num_waste=14` | `num_waste=18` |
| 15 | Tetris-QA | `rows=12, cols=8` | `rows=18, cols=10` | `rows=24, cols=12` |
| 16 | TetrisAttack | `max_n=8` | `max_n=14` | `max_n=20` |
| 17 | TowerOfHanoi | `dataset_kwargs={min_disks:3, max_disks:7}` | `dataset_kwargs={min_disks:5, max_disks:9}` | `dataset_kwargs={min_disks:8, max_disks:12}` |
| 18 | Tsumego | `dataset_kwargs={min_board_size:9, max_board_size:13, max_stones:15}` | `dataset_kwargs={min_board_size:13, max_board_size:17, max_stones:25}` | `dataset_kwargs={min_board_size:17, max_board_size:19, max_stones:35}` |
| 19 | TwiddlePuzzle | `max_n_m=4, steps=3` | `max_n_m=6, steps=5` | `max_n_m=8, steps=8` |

**Notes:**
- `TicTacToe-QA` is skipped: 3x3 grid is fixed with no difficulty knobs
- `NewNimGame` is skipped: difficulty is set via reset() options, not __init__ kwargs
- Grid size, board dimensions, and step counts scale 1.5-2× per level
- For environments with categorical difficulty (e.g., `plot_level`), map 0→Easy, 1→Medium, 2→Hard

### Additional Puzzles (3 envs)

| # | Environment | Default Params | Level 1 (harder) | Level 2 (hardest) |
|---|---|---|---|---|
| 20 | UltraTicTacToe-QA | `plot_level="Easy"` | `plot_level="Medium"` | `plot_level="Hard"` |
| 21 | WordSearch-QA | `grid_size=random5-8` | `grid_size=10` | `grid_size=14` |
| 22 | Zuma-QA | `num_balls=random` | `num_balls=60` | `num_balls=120` |

---

## Implementation Checklist

- [ ] **Phase 1: Preset Definition**
  - [ ] Create `gym_v/config/difficulty_presets.py` with all presets above
  - [ ] Validate preset syntax (all dicts, no typos)
  - [ ] Add docstrings with difficulty philosophy

- [ ] **Phase 2: Integration**
  - [ ] Modify `gym_v/__init__.py` to expose `DIFFICULTY_PRESETS`
  - [ ] Update `make()` function to apply difficulty merging
  - [ ] Implement `_deep_merge()` utility for nested dicts

- [ ] **Phase 3: Testing (pytest)**
  - [ ] `tests/test_difficulty.py`: Reset all envs × 3 levels with 3 seeds each
  - [ ] Verify no crashes or validation errors
  - [ ] Document any skipped envs with reasons

- [ ] **Phase 4: Evaluation (GPT-5.2)**
  - [ ] Run 16 seeds × 3 attempts per environment
  - [ ] Collect accuracy metrics for all 3 difficulty levels
  - [ ] Generate per-environment HTML report
  - [ ] Verify monotonic accuracy decrease: `acc(0) ≥ acc(1) ≥ acc(2)`
  - [ ] Flag environments where monotonicity fails
  - [ ] Generate aggregate statistics

---

## Validation Strategy

### Pytest Validation

```python
# tests/test_difficulty.py

import pytest
import gym_v

DIFFICULTY_LEVELS = [0, 1, 2]
RANDOM_SEEDS = [42, 123, 999]

@pytest.mark.parametrize("env_id", gym_v.list_envs())
@pytest.mark.parametrize("difficulty", DIFFICULTY_LEVELS)
@pytest.mark.parametrize("seed", RANDOM_SEEDS)
def test_difficulty_reset_no_crash(env_id, difficulty, seed):
    """Test that all envs can be reset at all difficulty levels."""
    try:
        env = gym_v.make(env_id, difficulty=difficulty)
        env.reset(seed=seed)
        env.close()
    except NotImplementedError:
        pytest.skip(f"{env_id} does not support reset(seed=...)")
    except Exception as e:
        pytest.fail(f"{env_id} crashed at difficulty {difficulty}: {e}")
```

### GPT-5.2 Evaluation

**Protocol:**
1. For each environment in gym-v:
   - Sample 16 random seeds
   - For each seed, run 3 solution attempts
   - Record pass/fail for each (difficulty, seed, attempt)
   - Aggregate: accuracy = (passes / 3) per seed, then mean over 16 seeds

2. **Monotonicity Check:**
   - Compute `mean_accuracy[level]` for level in {0, 1, 2}
   - Verify: `mean_accuracy[0] ≥ mean_accuracy[1] ≥ mean_accuracy[2]`
   - Flag any environment that violates monotonicity

3. **Reporting:**
   - Generate HTML report per environment category (Algorithmic, Cognition, Geometry, etc.)
   - Include:
     - Environment name and category
     - Accuracy curve across difficulty levels
     - Monotonicity status (PASS/FAIL)
     - Per-seed breakdown (optional details)
   - Summary statistics: % of envs passing monotonicity per category

---

## Skipped Environments

| Environment | Reason |
|---|---|
| TicTacToe-QA | Fixed 3×3 grid; no parameterizable difficulty |
| NewNimGame | Difficulty set via `reset()` options, not `__init__` kwargs |
| TreeCenter | Not registered in gym-v |

---

## References

- **Previous Design:** `2026-02-22-difficulty-presets-redesign.md`
- **Implementation Details:** `2026-02-22-difficulty-presets-implementation.md`
- **Evaluation Framework:** GPT-5.2 with 16 random seeds per environment

---

## Change Log

| Date | Version | Changes |
|---|---|---|
| 2026-02-23 | 1.0 | Initial design document with all presets and validation plan |
