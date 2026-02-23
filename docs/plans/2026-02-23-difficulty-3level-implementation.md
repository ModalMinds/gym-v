# 3-Level Difficulty System Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace the current 10-level DIFFICULTY_PRESETS (0-9) with a 3-level system (0=default `{}`, 1=harder, 2=hardest) across all ~100 single-turn environments, then validate with pytest and GPT-5.2 evaluation.

**Architecture:** Each env's `DIFFICULTY_PRESETS` class variable is replaced in-place. Level 0 is always `{}` (empty dict, equivalent to default). Level 1 and 2 contain the parameter overrides from the design doc. New envs that didn't previously have presets get them added.

**Tech Stack:** Python, gym-v framework, pytest, Azure OpenAI GPT-5.2

---

### Task 1: Replace Algorithmic env presets (14 existing files)

**Files:**
- Modify: `gym_v/envs/single_turn/algorithmic/addition_table.py`
- Modify: `gym_v/envs/single_turn/algorithmic/circulating_grid.py`
- Modify: `gym_v/envs/single_turn/algorithmic/coin_square_game.py`
- Modify: `gym_v/envs/single_turn/algorithmic/face_right_way.py`
- Modify: `gym_v/envs/single_turn/algorithmic/gra_minima_game.py`
- Modify: `gym_v/envs/single_turn/algorithmic/grid_bfs.py`
- Modify: `gym_v/envs/single_turn/algorithmic/grid_local_minimum_counting.py`
- Modify: `gym_v/envs/single_turn/algorithmic/landform_generation_counting.py`
- Modify: `gym_v/envs/single_turn/algorithmic/matrix_permutation_both_diagonal_one.py`
- Modify: `gym_v/envs/single_turn/algorithmic/matrix_permutation_main_diagonal_one.py`
- Modify: `gym_v/envs/single_turn/algorithmic/max_grid_path_intersection.py`
- Modify: `gym_v/envs/single_turn/algorithmic/monochrome_block_counting.py`
- Modify: `gym_v/envs/single_turn/algorithmic/stone_intervals_game.py`
- Modify: `gym_v/envs/single_turn/algorithmic/turing_machine_2d.py`

**Step 1: Replace each file's DIFFICULTY_PRESETS**

For each file, replace the existing 10-level `DIFFICULTY_PRESETS` dict with the 3-level version. Level 0 is always `{}`.

Reference values from design doc:

| File | Level 1 | Level 2 |
|------|---------|---------|
| addition_table | `{"min_n": 8, "max_n": 18}` | `{"min_n": 15, "max_n": 26}` |
| circulating_grid | `{"max_r_c": 10}` | `{"max_r_c": 15}` |
| coin_square_game | `{"max_n": 18, "weight_multiple": 5}` | `{"max_n": 28, "weight_multiple": 8}` |
| face_right_way | `{"max_n": 20}` | `{"max_n": 30}` |
| gra_minima_game | `{"max_n": 12}` | `{"max_n": 20}` |
| grid_bfs | `{"max_n_m": 10}` | `{"max_n_m": 15}` |
| grid_local_minimum_counting | `{"max_n_m": 10}` | `{"max_n_m": 15}` |
| landform_generation_counting | `{"max_n": 18}` | `{"max_n": 28}` |
| matrix_permutation_both_diagonal_one | `{"max_n_m": 6}` | `{"max_n_m": 8}` |
| matrix_permutation_main_diagonal_one | `{"max_n_m": 6}` | `{"max_n_m": 8}` |
| max_grid_path_intersection | `{"n": 8}` | `{"n": 12}` |
| monochrome_block_counting | `{"max_n_m": 10}` | `{"max_n_m": 15}` |
| stone_intervals_game | `{"max_n": 18}` | `{"max_n": 28}` |
| turing_machine_2d | `{"num_states": 3, "grid_size": 7, "num_steps": 8}` | `{"num_states": 4, "grid_size": 10, "num_steps": 12}` |

Example transformation for `addition_table.py`:
```python
# Before (10-level):
DIFFICULTY_PRESETS: ClassVar[dict[int, dict]] = {
    0: {"min_n": 3, "max_n": 4},
    1: {"min_n": 3, "max_n": 7},
    ...
    9: {"min_n": 9, "max_n": 26},
}

# After (3-level):
DIFFICULTY_PRESETS: ClassVar[dict[int, dict]] = {
    0: {},
    1: {"min_n": 8, "max_n": 18},
    2: {"min_n": 15, "max_n": 26},
}
```

**Step 2: Quick smoke test**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py -k "Algorithmic" --timeout=60 -x -q`
Expected: All Algorithmic env tests pass

**Step 3: Commit**

```bash
git add gym_v/envs/single_turn/algorithmic/
git commit -m "refactor(difficulty): replace 10-level with 3-level presets for Algorithmic envs"
```

---

### Task 2: Replace Cognition env presets (5 existing files)

**Files:**
- Modify: `gym_v/envs/single_turn/cognition/flow_network.py`
- Modify: `gym_v/envs/single_turn/cognition/odd_one_out.py`
- Modify: `gym_v/envs/single_turn/cognition/sequence_completion.py`
- Modify: `gym_v/envs/single_turn/cognition/transform_result.py`
- Modify: `gym_v/envs/single_turn/cognition/tree_to_traversal.py`

**Step 1: Replace each file's DIFFICULTY_PRESETS**

| File | Level 1 | Level 2 |
|------|---------|---------|
| flow_network | `{"min_nodes": 8, "max_nodes": 14, "max_capacity": 25}` | `{"min_nodes": 12, "max_nodes": 20, "max_capacity": 40}` |
| odd_one_out | `{"num_points": 25}` | `{"num_points": 36}` |
| sequence_completion | `{"num_points": 12}` | `{"num_points": 18}` |
| transform_result | `{"num_points": 16}` | `{"num_points": 24}` |
| tree_to_traversal | `{"max_n": 14}` | `{"max_n": 20}` |

**Step 2: Smoke test**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py -k "Cognition" --timeout=60 -x -q`

**Step 3: Commit**

```bash
git add gym_v/envs/single_turn/cognition/
git commit -m "refactor(difficulty): replace 10-level with 3-level presets for Cognition envs"
```

---

### Task 3: Replace Geometry env presets (6 existing files)

**Files:**
- Modify: `gym_v/envs/single_turn/geometry/convex_hull.py`
- Modify: `gym_v/envs/single_turn/geometry/largest_rectangle_among_points.py`
- Modify: `gym_v/envs/single_turn/geometry/ska_rock_garden.py`
- Modify: `gym_v/envs/single_turn/geometry/smallest_circle.py`
- Modify: `gym_v/envs/single_turn/geometry/sum_triangle_area.py`
- Modify: `gym_v/envs/single_turn/geometry/visible_line.py`

**Step 1: Replace each file's DIFFICULTY_PRESETS**

| File | Level 1 | Level 2 |
|------|---------|---------|
| convex_hull | `{"N": 15}` | `{"N": 25}` |
| largest_rectangle_among_points | `{"max_n": 14}` | `{"max_n": 22}` |
| ska_rock_garden | `{"max_n": 18}` | `{"max_n": 28}` |
| smallest_circle | `{"N": 15}` | `{"N": 25}` |
| sum_triangle_area | `{"max_n": 18}` | `{"max_n": 28}` |
| visible_line | `{"N": 15}` | `{"N": 25}` |

**Step 2: Smoke test**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py -k "Geometry" --timeout=60 -x -q`

**Step 3: Commit**

```bash
git add gym_v/envs/single_turn/geometry/
git commit -m "refactor(difficulty): replace 10-level with 3-level presets for Geometry envs"
```

---

### Task 4: Replace Graphs env presets (22 existing files)

**Files:**
- Modify: all 22 files in `gym_v/envs/single_turn/graphs/` that have DIFFICULTY_PRESETS

**Step 1: Replace each file's DIFFICULTY_PRESETS**

| File | Level 1 | Level 2 |
|------|---------|---------|
| fbi_binary_tree | `{"max_n": 7}` | `{"max_n": 10}` |
| graph_contain_tree_counting | `{"max_n": 14}` | `{"max_n": 20}` |
| graph_isomorphism | `{"max_n": 14}` | `{"max_n": 20}` |
| grid_component | `{"max_n_m": 10}` | `{"max_n_m": 15}` |
| hamiltonian_path | `{"max_n": 12}` | `{"max_n": 16}` |
| longest_path | `{"max_n": 14, "edge_density": 0.5}` | `{"max_n": 20, "edge_density": 0.7}` |
| maximum_achromatic_number | `{"max_n": 14}` | `{"max_n": 20}` |
| maximum_clique | `{"max_n": 14, "edge_density": 0.5}` | `{"max_n": 20, "edge_density": 0.7}` |
| maximum_independent_set_grid | `{"max_n_m": 6}` | `{"max_n_m": 8}` |
| maximum_independent_set_tree | `{"max_n": 14}` | `{"max_n": 20}` |
| maximum_weight_matching | `{"max_n": 14}` | `{"max_n": 20}` |
| minimum_chromatic_number | `{"max_n": 14, "edge_density": 0.5}` | `{"max_n": 20, "edge_density": 0.7}` |
| minimum_directed_spanning_tree | `{"max_n": 14}` | `{"max_n": 20}` |
| minimum_spanning_tree_counting | `{"max_n": 14}` | `{"max_n": 20}` |
| mixed_graph_eulerian_circuit | `{"max_n": 14}` | `{"max_n": 20}` |
| patrol | `{"max_n": 14}` | `{"max_n": 20}` |
| tree_change_one_edge_diameter | `{"N": 14}` | `{"N": 20}` |
| tree_coloring | `{"max_n": 14}` | `{"max_n": 20}` |
| tree_distance_equal_triad_counting | `{"max_n": 14}` | `{"max_n": 20}` |
| tree_even_partitioning | `{"max_n": 14}` | `{"max_n": 20}` |
| tree_topological_sequence_counting | `{"max_n": 14}` | `{"max_n": 20}` |
| weighted_binarytree | `{"max_n": 14}` | `{"max_n": 20}` |

**Step 2: Smoke test**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py -k "Graphs" --timeout=60 -x -q`

**Step 3: Commit**

```bash
git add gym_v/envs/single_turn/graphs/
git commit -m "refactor(difficulty): replace 10-level with 3-level presets for Graphs envs"
```

---

### Task 5: Replace Logic env presets (11 existing files)

**Files:**
- Modify: `gym_v/envs/single_turn/logic/binairo.py`
- Modify: `gym_v/envs/single_turn/logic/binario_no_adjacency_requirement.py`
- Modify: `gym_v/envs/single_turn/logic/campsite_puzzle.py`
- Modify: `gym_v/envs/single_turn/logic/futoshiki.py`
- Modify: `gym_v/envs/single_turn/logic/grid_parity_construction.py`
- Modify: `gym_v/envs/single_turn/logic/magic_square_puzzle.py`
- Modify: `gym_v/envs/single_turn/logic/numbrix.py`
- Modify: `gym_v/envs/single_turn/logic/renzoku.py`
- Modify: `gym_v/envs/single_turn/logic/skyscraper_puzzle.py`
- Modify: `gym_v/envs/single_turn/logic/star_battle.py`
- Modify: `gym_v/envs/single_turn/logic/thermometers.py`

**Step 1: Replace each file's DIFFICULTY_PRESETS**

| File | Level 1 | Level 2 |
|------|---------|---------|
| binairo | `{"size": 8, "num_hints": 10}` | `{"size": 10, "num_hints": 8}` |
| binario_no_adjacency_requirement | `{"max_n_m": 6, "sparsity": 0.35}` | `{"max_n_m": 8, "sparsity": 0.2}` |
| campsite_puzzle | `{"max_n_m": 6, "sparsity": 0.35}` | `{"max_n_m": 8, "sparsity": 0.2}` |
| futoshiki | `{"size": 7}` | `{"size": 9}` |
| grid_parity_construction | `{"max_n_m": 7}` | `{"max_n_m": 10}` |
| magic_square_puzzle | `{"min_n": 5, "max_n": 8, "sparsity": 0.35}` | `{"min_n": 7, "max_n": 12, "sparsity": 0.2}` |
| numbrix | `{"max_n_m": 6, "sparsity": 0.35}` | `{"max_n_m": 8, "sparsity": 0.2}` |
| renzoku | `{"size": 16}` | `{"size": 25}` |
| skyscraper_puzzle | `{"n": 5}` | `{"n": 7}` |
| star_battle | `{"grid_size": 8, "stars_per_region": 1}` | `{"grid_size": 10, "stars_per_region": 2}` |
| thermometers | `{"size": 7}` | `{"size": 10}` |

**Step 2: Smoke test**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py -k "Logic" --timeout=60 -x -q`

**Step 3: Commit**

```bash
git add gym_v/envs/single_turn/logic/
git commit -m "refactor(difficulty): replace 10-level with 3-level presets for Logic envs"
```

---

### Task 6: Replace Puzzles env presets (12 existing files)

**Files:**
- Modify: `gym_v/envs/single_turn/puzzles/chess_ranger.py`
- Modify: `gym_v/envs/single_turn/puzzles/eight_digit_puzzle.py`
- Modify: `gym_v/envs/single_turn/puzzles/jewel2.py`
- Modify: `gym_v/envs/single_turn/puzzles/klo_blocks.py`
- Modify: `gym_v/envs/single_turn/puzzles/nine_puzzle.py`
- Modify: `gym_v/envs/single_turn/puzzles/pacman.py`
- Modify: `gym_v/envs/single_turn/puzzles/snake.py`
- Modify: `gym_v/envs/single_turn/puzzles/space_invaders.py`
- Modify: `gym_v/envs/single_turn/puzzles/spider_solitaire.py`
- Modify: `gym_v/envs/single_turn/puzzles/tetris.py`
- Modify: `gym_v/envs/single_turn/puzzles/tetris_attack.py`
- Modify: `gym_v/envs/single_turn/puzzles/twiddle_puzzle.py`

**Step 1: Replace each file's DIFFICULTY_PRESETS**

| File | Level 1 | Level 2 |
|------|---------|---------|
| chess_ranger | `{"num_pieces": 10}` | `{"num_pieces": 16}` |
| eight_digit_puzzle | `{"n": 4, "m": 4, "steps": 16}` | `{"n": 5, "m": 5, "steps": 24}` |
| jewel2 | `{"size": 7}` | `{"size": 10}` |
| klo_blocks | `{"N": 16}` | `{"N": 24}` |
| nine_puzzle | `{"max_n_m": 4, "steps": 8}` | `{"max_n_m": 5, "steps": 12}` |
| pacman | `{"grid_size": 22, "wall_ratio": 0.15}` | `{"grid_size": 30, "wall_ratio": 0.2}` |
| snake | `{"width": 16, "height": 16, "initial_snake_length": [20, 40]}` | `{"width": 22, "height": 22, "initial_snake_length": [35, 60]}` |
| space_invaders | `{"enemy_rows": 5, "enemy_cols": 8, "enemy_area_rows": 10}` | `{"enemy_rows": 5, "enemy_cols": 10, "enemy_area_rows": 12}` |
| spider_solitaire | `{"num_waste": 14}` | `{"num_waste": 18}` |
| tetris | `{"rows": 18, "cols": 10}` | `{"rows": 24, "cols": 12}` |
| tetris_attack | `{"max_n": 14}` | `{"max_n": 20}` |
| twiddle_puzzle | `{"max_n_m": 6, "steps": 5}` | `{"max_n_m": 8, "steps": 8}` |

**Step 2: Smoke test**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py -k "Puzzles" --timeout=60 -x -q`

**Step 3: Commit**

```bash
git add gym_v/envs/single_turn/puzzles/
git commit -m "refactor(difficulty): replace 10-level with 3-level presets for Puzzles envs"
```

---

### Task 7: Add DIFFICULTY_PRESETS to new envs (envs from design doc not yet having presets)

**Files to check and potentially modify:**
- `gym_v/envs/single_turn/algorithmic/grid_triangle_counting.py` (if exists)
- `gym_v/envs/single_turn/algorithmic/matrix_pooling.py` (if exists)
- `gym_v/envs/single_turn/algorithmic/matrix_rmq_counting.py` (if exists)
- `gym_v/envs/single_turn/algorithmic/binary_tree_leaf_num_expectation.py` (if exists)
- `gym_v/envs/single_turn/algorithmic/card_coloring_counting.py` (if exists)
- `gym_v/envs/single_turn/algorithmic/money_charging_game.py` (if exists)
- `gym_v/envs/single_turn/cognition/odd_one_out_poly.py` (if exists)
- `gym_v/envs/single_turn/cognition/sequence_completion_poly.py` (if exists)
- `gym_v/envs/single_turn/cognition/symmetry_fill.py` (if exists)
- `gym_v/envs/single_turn/cognition/symmetry_fill_poly.py` (if exists)
- `gym_v/envs/single_turn/cognition/transform_result_poly.py` (if exists)
- `gym_v/envs/single_turn/geometry/largest_convex_polygon.py` (if exists)
- `gym_v/envs/single_turn/geometry/sum_manhattan_curved_surface.py` (if exists)
- `gym_v/envs/single_turn/graphs/hamiltonian_path_existence.py` (if exists)
- `gym_v/envs/single_turn/graphs/minimum_dominating_set_grid.py` (if exists)
- `gym_v/envs/single_turn/graphs/minimum_weighted_spanning_tree.py` (if exists)
- `gym_v/envs/single_turn/logic/circuit_logic.py`
- `gym_v/envs/single_turn/logic/kakurasu.py`
- `gym_v/envs/single_turn/logic/mini_sudoku.py`
- `gym_v/envs/single_turn/logic/n_queens.py`
- `gym_v/envs/single_turn/logic/survo.py`
- `gym_v/envs/single_turn/logic/tents.py`
- `gym_v/envs/single_turn/puzzles/freecell.py`
- `gym_v/envs/single_turn/puzzles/knight_swap.py`
- `gym_v/envs/single_turn/puzzles/maze_qa.py`
- `gym_v/envs/single_turn/puzzles/pyramidchess.py`
- `gym_v/envs/single_turn/puzzles/rhythm_game.py`
- `gym_v/envs/single_turn/puzzles/tower_of_hanoi.py`
- `gym_v/envs/single_turn/puzzles/tsumego.py`
- `gym_v/envs/single_turn/puzzles/ultra_tictactoe.py`
- `gym_v/envs/single_turn/puzzles/word_search.py` (if exists)
- `gym_v/envs/single_turn/puzzles/zuma.py`

**Step 1: For each file that exists and doesn't already have DIFFICULTY_PRESETS**

Add the `ClassVar` import if needed and add `DIFFICULTY_PRESETS` class variable using values from the design doc. Use the same pattern:

```python
DIFFICULTY_PRESETS: ClassVar[dict[int, dict]] = {
    0: {},
    1: {<harder params>},
    2: {<hardest params>},
}
```

For `dataset_kwargs`-based envs (circuit_logic, kakurasu, mini_sudoku, n_queens, survo, knight_swap, tower_of_hanoi, tsumego), the presets use nested dicts:
```python
DIFFICULTY_PRESETS: ClassVar[dict[int, dict]] = {
    0: {},
    1: {"dataset_kwargs": {"min_terms": 5, "max_terms": 8, ...}},
    2: {"dataset_kwargs": {"min_terms": 8, "max_terms": 12, ...}},
}
```

**Step 2: Smoke test**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py --timeout=60 -x -q`

**Step 3: Commit**

```bash
git add gym_v/envs/single_turn/
git commit -m "feat(difficulty): add 3-level DIFFICULTY_PRESETS to additional envs"
```

---

### Task 8: Update test file for 3-level system

**Files:**
- Modify: `tests/test_difficulty.py`

**Step 1: Update the dummy env and tests**

The dummy env already uses 3 levels (0, 1, 2) — verify it matches the new convention where level 0 = `{}`.

Update `_DummyDifficultyEnv`:
```python
DIFFICULTY_PRESETS: dict[int, dict] = {
    0: {},           # default: no changes
    1: {"size": 8},  # harder
    2: {"size": 12}, # hardest
}
```

Update `test_difficulty_applies_preset` to test that difficulty=0 preserves the default size=5 (since preset is `{}`).

Update `test_difficulty_invalid_level` to test difficulty=3 instead of difficulty=5.

Update `test_integration_env_count_with_difficulty_presets` to adjust the minimum count if needed.

**Step 2: Run full test suite**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py --timeout=60 -q`
Expected: All tests pass, 0 failures

**Step 3: Commit**

```bash
git add tests/test_difficulty.py
git commit -m "test(difficulty): update tests for 3-level difficulty system"
```

---

### Task 9: Run full pytest validation

**Step 1: Run complete test suite**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py -v --timeout=60 2>&1 | tail -40`
Expected: All tests pass. Total test count should be ~(N_envs × 3 levels) + unit tests.

**Step 2: Fix any failures**

If any env×difficulty pair fails, check the preset parameters against the env's `__init__` constraints. Common issues:
- `min_n >= max_n` → adjust ranges
- Even-only size constraints (e.g., Binairo) → ensure sizes are even
- Parameter name mismatches → check actual `__init__` signature

**Step 3: Commit fixes if any**

```bash
git add -A
git commit -m "fix(difficulty): repair broken 3-level presets"
```

---

### Task 10: Update eval script for 3-level system

**Files:**
- Modify: `scripts/eval_difficulty.py`

**Step 1: Update eval script**

- Change default `--seeds` from 3 to 16
- Change default `--attempts` from 2 to 3
- Update `difficulty_levels` logic in `run_evaluation()` to only iterate levels 0, 1, 2 (not scanning all preset keys + `None`)
- Remove `None`/default evaluation (level 0 IS the default now)

**Step 2: Verify script runs**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python scripts/eval_difficulty.py --backend azure --max-envs 1 --seeds 2 --attempts 1 --max-workers 1`
Expected: Evaluates 1 env × 3 levels × 2 seeds × 1 attempt = 6 API calls

**Step 3: Commit**

```bash
git add scripts/eval_difficulty.py
git commit -m "refactor(eval): update eval script for 3-level difficulty system"
```

---

### Task 11: Push to PR and run GPT-5.2 evaluation (batch 1: first 10 envs)

**Step 1: Push all changes to remote**

```bash
git push origin jw/difficulty
```

**Step 2: Run evaluation batch 1**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python scripts/eval_difficulty.py --backend azure --max-envs 10 --seeds 16 --attempts 3 --max-workers 5 --output-dir reports/difficulty_eval_3level`

**Step 3: Review results**

Check that accuracy is monotonically decreasing for each env.
Flag any envs where `acc(0) < acc(1)` or `acc(1) < acc(2)`.

---

### Task 12: Run GPT-5.2 evaluation (remaining envs in batches)

**Step 1: Run evaluation batches**

Continue with `--env-filter` or `--max-envs` offset to cover all envs:
```bash
# Batch 2: envs 11-30
.venv/bin/python scripts/eval_difficulty.py --backend azure --seeds 16 --attempts 3 --max-workers 5 --output-dir reports/difficulty_eval_3level
```

Adjust batch sizes based on API rate limits and env count.

**Step 2: Generate HTML report**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python scripts/generate_difficulty_report.py`

**Step 3: Review monotonicity and fix non-monotonic envs**

For envs where accuracy doesn't decrease monotonically:
- Increase the parameter gap between levels
- Re-run evaluation for those specific envs

---

### Task 13: Final commit and PR update

**Step 1: Ensure all tests pass**

Run: `cd /Users/geniusgu/Code/projects/gym-unified/gym-v && .venv/bin/python -m pytest tests/test_difficulty.py -v --timeout=60 -q`

**Step 2: Push final changes**

```bash
git push origin jw/difficulty
```

**Step 3: Update PR description**

Update PR #78 with:
- Summary of 3-level system design
- Link to evaluation results
- Monotonicity validation status
