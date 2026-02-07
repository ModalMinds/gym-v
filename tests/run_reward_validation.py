"""Reward validation report for all single-turn gym-v environments.

Runs three checks per environment per seed:
  1. Ground-truth (oracle) answer  → reward == 1.0
  2. Empty answer ("")             → reward == 0.0
  3. Perturbed answer              → reward  < 1.0

Produces a Markdown report at tests/reward_validation_report.md
"""

from __future__ import annotations

import random
import string
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import gym_v

# ---------------------------------------------------------------------------
# Environment IDs (mirrors test_single_turn_envs.py)
# ---------------------------------------------------------------------------

ALL_ENV_IDS = [
    # Algorithmic
    "Algorithmic/AdditionTable-v0",
    "Algorithmic/BinaryMatrix-v0",
    "Algorithmic/CirculatingGrid-v0",
    "Algorithmic/CoinSquareGame-v0",
    "Algorithmic/FaceRightWay-v0",
    "Algorithmic/GameOfLife-v0",
    "Algorithmic/GraMinimaGame-v0",
    "Algorithmic/GridBFS-v0",
    "Algorithmic/GridLocalMinimumCounting-v0",
    "Algorithmic/LandformGenerationCounting-v0",
    "Algorithmic/LangtonAnt-QA-v0",
    "Algorithmic/Lifegame-QA-v0",
    "Algorithmic/MatrixPermutationBothDiagonalOne-v0",
    "Algorithmic/MatrixPermutationMainDiagonalOne-v0",
    "Algorithmic/MaxGridPathIntersection-v0",
    "Algorithmic/MonochromeBlockCounting-v0",
    "Algorithmic/RotateMatrix-v0",
    "Algorithmic/RottenOranges-v0",
    "Algorithmic/SpiralMatrix-v0",
    "Algorithmic/StoneIntervalsGame-v0",
    "Algorithmic/TuringMachine2d-QA-v0",
    # Arc
    "Arc/Arc1D-v0",
    "Arc/ArcAgi-v0",
    "Arc/ReArc-v0",
    # Cognition
    "Cognition/Hue-QA-v0",
    "Cognition/Maze3D-QA-v0",
    "Cognition/OddOneOutPoly-v0",
    "Cognition/RectangleCount-v0",
    "Cognition/RubiksCube-QA-v0",
    "Cognition/SequenceCompletionPoly-v0",
    "Cognition/SymmetryFillPoly-v0",
    "Cognition/TransformResultPoly-v0",
    # Geometry
    "Geometry/ConvexHull-v0",
    "Geometry/LargestRectangleAmongPoints-v0",
    "Geometry/SkaRockGarden-v0",
    "Geometry/SmallestCircle-v0",
    "Geometry/SumTriangleArea-v0",
    "Geometry/Tangram-QA-v0",
    "Geometry/VisibleLine-v0",
    # Graphs
    "Graphs/FbiBinaryTree-v0",
    "Graphs/GraphContainTreeCounting-v0",
    "Graphs/GraphIsomorphism-v0",
    "Graphs/GridComponent-v0",
    "Graphs/HamiltonianPath-v0",
    "Graphs/LargestIsland-v0",
    "Graphs/LongestPath-v0",
    "Graphs/MaximumAchromaticNumber-v0",
    "Graphs/MaximumClique-v0",
    "Graphs/MaximumIndependentSetGrid-v0",
    "Graphs/MaximumIndependentSetTree-v0",
    "Graphs/MaximumWeightMatching-v0",
    "Graphs/MinimumChromaticNumber-v0",
    "Graphs/MinimumDirectedSpanningTree-v0",
    "Graphs/MinimumSpanningTreeCounting-v0",
    "Graphs/MixedGraphEulerianCircuit-v0",
    "Graphs/Patrol-v0",
    "Graphs/ShortestPath-v0",
    "Graphs/TreeCenter-v0",
    "Graphs/TreeChangeOneEdgeDiameter-v0",
    "Graphs/TreeColoring-v0",
    "Graphs/TreeDistanceEqualTriadCounting-v0",
    "Graphs/TreeEvenPartitioning-v0",
    "Graphs/TreeTopologicalSequenceCounting-v0",
    "Graphs/WeightedBinarytree-v0",
    # Logic
    "Logic/Binairo-v0",
    "Logic/BinarioNoAdjacencyRequirement-v0",
    "Logic/CampsitePuzzle-v0",
    "Logic/CircuitLogic-v0",
    "Logic/Futoshiki-v0",
    "Logic/GridParityConstruction-v0",
    "Logic/Kakurasu-v0",
    "Logic/MagicSquarePuzzle-v0",
    "Logic/MiniSudoku-v0",
    "Logic/NQueens-v0",
    "Logic/Numbrix-v0",
    "Logic/Renzoku-v0",
    "Logic/SkyscraperPuzzle-v0",
    "Logic/StarBattle-QA-v0",
    "Logic/Survo-v0",
    "Logic/Tents-QA-v0",
    "Logic/Thermometers-v0",
    # Perception
    "Perception/3DReconstruction-QA-v0",
    "Perception/ChartToTable-v0",
    "Perception/ContourPlot-v0",
    "Perception/DAGToTopoOrder-v0",
    "Perception/FlowNetwork-v0",
    "Perception/FunctionGraph-v0",
    "Perception/GraphToAdjacency-v0",
    "Perception/GraphToMST-v0",
    "Perception/ParametricCurve-v0",
    "Perception/PolarPlot-v0",
    "Perception/TreeToTraversal-v0",
    "Perception/VectorField-v0",
    # Puzzles
    "Puzzles/ChessRanger-QA-v0",
    "Puzzles/EightDigitPuzzle-v0",
    "Puzzles/Freecell-QA-v0",
    "Puzzles/Jewel2-QA-v0",
    "Puzzles/KloBlocks-v0",
    "Puzzles/KnightSwap-v0",
    "Puzzles/Maze-QA-v0",
    "Puzzles/NinePuzzle-v0",
    "Puzzles/Pacman-QA-v0",
    "Puzzles/PyramidChess-QA-v0",
    "Puzzles/RhythmGame-QA-v0",
    "Puzzles/Snake-QA-v0",
    "Puzzles/SpaceInvaders-QA-v0",
    "Puzzles/SpiderSolitaire-QA-v0",
    "Puzzles/Tetris-QA-v0",
    "Puzzles/TetrisAttack-v0",
    "Puzzles/TicTacToe-QA-v0",
    "Puzzles/TowerOfHanoi-v0",
    "Puzzles/Tsumego-v0",
    "Puzzles/TwiddlePuzzle-v0",
    "Puzzles/UltraTicTacToe-QA-v0",
    "Puzzles/WordSearch-QA-v0",
    "Puzzles/Zuma-QA-v0",
]

NUM_SEEDS = 5
REPORT_PATH = Path(__file__).resolve().parent / "reward_validation_report.md"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_oracle(env, info: dict) -> str:
    """Extract oracle answer from info dict or env attribute."""
    for key in ("oracle_answer", "reference_answer"):
        val = info.get(key)
        if val is not None:
            if isinstance(val, str):
                return val
            if isinstance(val, list | tuple):
                if all(isinstance(row, list | tuple) for row in val):
                    return "\n".join(" ".join(map(str, row)) for row in val)
                return " ".join(map(str, val))
            return str(val)
    try:
        val = env.get_wrapper_attr("_oracle_answer")
        if val is not None:
            return str(val)
    except (AttributeError, KeyError):
        pass
    raise ValueError(f"No oracle answer found (info keys: {list(info.keys())})")


def _perturb(answer: str, rng: random.Random) -> str:
    """Randomly mutate 1-3 characters in the answer so it differs."""
    if not answer:
        return "WRONG_ANSWER"
    chars = list(answer)
    n = min(rng.randint(1, 3), len(chars))
    for _ in range(n):
        i = rng.randint(0, len(chars) - 1)
        chars[i] = rng.choice(string.ascii_letters + string.digits)
    result = "".join(chars)
    return result if result != answer else answer + "_WRONG"


# ---------------------------------------------------------------------------
# Result structures
# ---------------------------------------------------------------------------


@dataclass
class SeedResult:
    seed: int
    oracle_reward: float | None = None
    oracle_pass: bool = False
    empty_reward: float | None = None
    empty_pass: bool = False
    perturbed_reward: float | None = None
    perturbed_pass: bool = False
    perturbed_answer: str = ""
    oracle_answer: str = ""
    error: str | None = None


@dataclass
class EnvResult:
    env_id: str
    category: str = ""
    seeds: list[SeedResult] = field(default_factory=list)
    elapsed_s: float = 0.0
    error: str | None = None  # env-level error (e.g. make() fails)

    @property
    def all_oracle_pass(self) -> bool:
        return all(s.oracle_pass for s in self.seeds) and len(self.seeds) > 0

    @property
    def all_empty_pass(self) -> bool:
        return all(s.empty_pass for s in self.seeds) and len(self.seeds) > 0

    @property
    def all_perturbed_pass(self) -> bool:
        return all(s.perturbed_pass for s in self.seeds) and len(self.seeds) > 0

    @property
    def all_pass(self) -> bool:
        return self.all_oracle_pass and self.all_empty_pass and self.all_perturbed_pass


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_env(env_id: str) -> EnvResult:
    category = env_id.split("/")[0] if "/" in env_id else ""
    result = EnvResult(env_id=env_id, category=category)
    t0 = time.time()

    try:
        env = gym_v.make(env_id)
    except Exception:
        result.error = traceback.format_exc()
        result.elapsed_s = time.time() - t0
        return result

    rng = random.Random()
    seeds = [rng.randint(0, 99999) for _ in range(NUM_SEEDS)]

    for seed in seeds:
        sr = SeedResult(seed=seed)
        try:
            obs_dict, info_dict = env.reset(seed=seed)
            info = info_dict["agent_0"]
            oracle = _get_oracle(env, info)
            sr.oracle_answer = oracle

            # 1. oracle → reward == 1.0
            _, rwd, term, _, _ = env.step({"agent_0": oracle})
            sr.oracle_reward = rwd["agent_0"]
            sr.oracle_pass = abs(sr.oracle_reward - 1.0) < 1e-6

            # 2. empty → reward == 0.0
            env.reset(seed=seed)
            _, rwd_e, _, _, _ = env.step({"agent_0": ""})
            sr.empty_reward = rwd_e["agent_0"]
            sr.empty_pass = sr.empty_reward == 0.0

            # 3. perturbed → reward < 1.0
            env.reset(seed=seed)
            perturbed = _perturb(oracle, rng)
            sr.perturbed_answer = perturbed
            _, rwd_p, _, _, _ = env.step({"agent_0": perturbed})
            sr.perturbed_reward = rwd_p["agent_0"]
            sr.perturbed_pass = sr.perturbed_reward < 1.0

        except Exception:
            sr.error = traceback.format_exc()

        result.seeds.append(sr)

    try:
        env.close()
    except Exception:
        pass

    result.elapsed_s = time.time() - t0
    return result


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def _status(ok: bool) -> str:
    return "PASS" if ok else "**FAIL**"


def generate_report(results: list[EnvResult]) -> str:
    lines: list[str] = []

    total = len(results)
    env_pass = sum(1 for r in results if r.all_pass and r.error is None)
    env_fail = total - env_pass
    total_elapsed = sum(r.elapsed_s for r in results)

    # Collect per-check stats
    oracle_pass_count = sum(1 for r in results if r.all_oracle_pass and r.error is None)
    empty_pass_count = sum(1 for r in results if r.all_empty_pass and r.error is None)
    perturbed_pass_count = sum(
        1 for r in results if r.all_perturbed_pass and r.error is None
    )

    lines.append("# Reward Validation Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Seeds per env:** {NUM_SEEDS}")
    lines.append(f"**Total environments:** {total}")
    lines.append(f"**Total time:** {total_elapsed:.1f}s")
    lines.append("")

    # Summary
    lines.append("## Summary")
    lines.append("")
    lines.append("| Check | Pass | Fail | Rate |")
    lines.append("|-------|------|------|------|")
    lines.append(
        f"| Oracle answer = 1.0 | {oracle_pass_count} | "
        f"{total - oracle_pass_count} | "
        f"{oracle_pass_count / total * 100:.1f}% |"
    )
    lines.append(
        f"| Empty answer = 0.0 | {empty_pass_count} | "
        f"{total - empty_pass_count} | "
        f"{empty_pass_count / total * 100:.1f}% |"
    )
    lines.append(
        f"| Perturbed answer < 1.0 | {perturbed_pass_count} | "
        f"{total - perturbed_pass_count} | "
        f"{perturbed_pass_count / total * 100:.1f}% |"
    )
    lines.append(
        f"| **All checks** | **{env_pass}** | **{env_fail}** | "
        f"**{env_pass / total * 100:.1f}%** |"
    )
    lines.append("")

    # Per-category summary
    categories: dict[str, list[EnvResult]] = {}
    for r in results:
        categories.setdefault(r.category, []).append(r)

    lines.append("## By Category")
    lines.append("")
    lines.append("| Category | Total | All Pass | Oracle | Empty | Perturbed |")
    lines.append("|----------|-------|----------|--------|-------|-----------|")
    for cat in sorted(categories):
        cat_results = categories[cat]
        cat_total = len(cat_results)
        cat_all = sum(1 for r in cat_results if r.all_pass and r.error is None)
        cat_oracle = sum(
            1 for r in cat_results if r.all_oracle_pass and r.error is None
        )
        cat_empty = sum(
            1 for r in cat_results if r.all_empty_pass and r.error is None
        )
        cat_pert = sum(
            1 for r in cat_results if r.all_perturbed_pass and r.error is None
        )
        lines.append(
            f"| {cat} | {cat_total} | {cat_all}/{cat_total} | "
            f"{cat_oracle}/{cat_total} | {cat_empty}/{cat_total} | "
            f"{cat_pert}/{cat_total} |"
        )
    lines.append("")

    # Detailed per-env table
    lines.append("## Detailed Results")
    lines.append("")
    lines.append(
        "| # | Environment | Oracle (=1.0) | Empty (=0.0) | Perturbed (<1.0) | Time |"
    )
    lines.append(
        "|---|-------------|---------------|--------------|------------------|------|"
    )

    for i, r in enumerate(results, 1):
        if r.error:
            lines.append(f"| {i} | {r.env_id} | ERROR | ERROR | ERROR | {r.elapsed_s:.1f}s |")
        else:
            lines.append(
                f"| {i} | {r.env_id} | "
                f"{_status(r.all_oracle_pass)} | "
                f"{_status(r.all_empty_pass)} | "
                f"{_status(r.all_perturbed_pass)} | "
                f"{r.elapsed_s:.1f}s |"
            )
    lines.append("")

    # Failure details
    failures = [r for r in results if not r.all_pass or r.error]
    if failures:
        lines.append("## Failure Details")
        lines.append("")
        for r in failures:
            lines.append(f"### {r.env_id}")
            lines.append("")
            if r.error:
                lines.append("**Environment-level error:**")
                lines.append("```")
                lines.append(r.error.strip())
                lines.append("```")
                lines.append("")
                continue

            for sr in r.seeds:
                problems = []
                if not sr.oracle_pass:
                    problems.append(
                        f"oracle reward = {sr.oracle_reward} (expected 1.0)"
                    )
                if not sr.empty_pass:
                    problems.append(
                        f"empty reward = {sr.empty_reward} (expected 0.0)"
                    )
                if not sr.perturbed_pass:
                    problems.append(
                        f"perturbed reward = {sr.perturbed_reward} (expected < 1.0), "
                        f"perturbed='{sr.perturbed_answer}'"
                    )
                if sr.error:
                    problems.append(f"error: {sr.error.strip().splitlines()[-1]}")

                if problems:
                    lines.append(f"- **seed={sr.seed}**: " + "; ".join(problems))
                    if not sr.oracle_pass or not sr.perturbed_pass:
                        lines.append(f"  - oracle answer: `{sr.oracle_answer[:120]}`")
            lines.append("")
    else:
        lines.append("## No Failures")
        lines.append("")
        lines.append("All environments passed all checks across all seeds.")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print(f"Running reward validation for {len(ALL_ENV_IDS)} environments ...")
    print(f"Seeds per env: {NUM_SEEDS}")
    print()

    results: list[EnvResult] = []
    for i, env_id in enumerate(ALL_ENV_IDS, 1):
        print(f"[{i}/{len(ALL_ENV_IDS)}] {env_id} ... ", end="", flush=True)
        r = run_env(env_id)
        results.append(r)

        status = "PASS" if (r.all_pass and r.error is None) else "FAIL"
        print(f"{status} ({r.elapsed_s:.1f}s)")

        if r.error:
            print(f"  ERROR: {r.error.strip().splitlines()[-1]}")
        else:
            for sr in r.seeds:
                if not sr.oracle_pass or not sr.empty_pass or not sr.perturbed_pass:
                    parts = []
                    if not sr.oracle_pass:
                        parts.append(f"oracle={sr.oracle_reward}")
                    if not sr.empty_pass:
                        parts.append(f"empty={sr.empty_reward}")
                    if not sr.perturbed_pass:
                        parts.append(f"perturbed={sr.perturbed_reward}")
                    print(f"  seed={sr.seed}: {', '.join(parts)}")

    report = generate_report(results)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print()
    print(f"Report written to {REPORT_PATH}")

    # Print summary
    total = len(results)
    passed = sum(1 for r in results if r.all_pass and r.error is None)
    print(f"\nResult: {passed}/{total} environments fully passed")


if __name__ == "__main__":
    main()
