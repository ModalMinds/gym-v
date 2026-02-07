"""Reward validation — HTML report with failure examples & partial-reward examples.

Phase 1: Quick scan all 116 envs x 5 seeds — classify pass/fail & collect partials.
Phase 2: Re-run ONLY failing envs with 20 extra seeds to gather more examples.

Output: tests/reward_validation_report.html
"""

from __future__ import annotations

import html
import random
import string
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import gym_v

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ALL_ENV_IDS = [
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
    "Arc/Arc1D-v0",
    "Arc/ArcAgi-v0",
    "Arc/ReArc-v0",
    "Cognition/Hue-QA-v0",
    "Cognition/Maze3D-QA-v0",
    "Cognition/OddOneOutPoly-v0",
    "Cognition/RectangleCount-v0",
    "Cognition/RubiksCube-QA-v0",
    "Cognition/SequenceCompletionPoly-v0",
    "Cognition/SymmetryFillPoly-v0",
    "Cognition/TransformResultPoly-v0",
    "Geometry/ConvexHull-v0",
    "Geometry/LargestRectangleAmongPoints-v0",
    "Geometry/SkaRockGarden-v0",
    "Geometry/SmallestCircle-v0",
    "Geometry/SumTriangleArea-v0",
    "Geometry/Tangram-QA-v0",
    "Geometry/VisibleLine-v0",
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

PHASE1_SEEDS = 5
PHASE2_SEEDS = 20  # extra seeds for failing envs
REPORT_PATH = Path(__file__).resolve().parent / "reward_validation_report.html"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_oracle(env, info: dict) -> str:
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
# Data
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

    @property
    def is_partial(self) -> bool:
        """Perturbed reward is strictly between 0 and 1."""
        if self.perturbed_reward is None:
            return False
        return 0 < self.perturbed_reward < 1.0

    @property
    def has_any_fail(self) -> bool:
        return not self.oracle_pass or not self.empty_pass or not self.perturbed_pass or self.error is not None


@dataclass
class EnvResult:
    env_id: str
    category: str = ""
    seeds: list[SeedResult] = field(default_factory=list)
    elapsed_s: float = 0.0
    error: str | None = None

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
        if self.error:
            return False
        return self.all_oracle_pass and self.all_empty_pass and self.all_perturbed_pass

    @property
    def has_partial(self) -> bool:
        return any(s.is_partial for s in self.seeds)

    @property
    def partial_seeds(self) -> list[SeedResult]:
        return [s for s in self.seeds if s.is_partial]

    @property
    def fail_seeds(self) -> list[SeedResult]:
        return [s for s in self.seeds if s.has_any_fail]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_env(env_id: str, num_seeds: int, seed_offset: int = 0) -> EnvResult:
    category = env_id.split("/")[0] if "/" in env_id else ""
    result = EnvResult(env_id=env_id, category=category)
    t0 = time.time()

    try:
        env = gym_v.make(env_id)
    except Exception:
        result.error = traceback.format_exc()
        result.elapsed_s = time.time() - t0
        return result

    rng = random.Random(42 + seed_offset)
    seeds = [rng.randint(0, 99999) for _ in range(num_seeds)]

    for seed in seeds:
        sr = SeedResult(seed=seed)
        try:
            obs_dict, info_dict = env.reset(seed=seed)
            info = info_dict["agent_0"]
            oracle = _get_oracle(env, info)
            sr.oracle_answer = oracle

            # 1. oracle
            _, rwd, *_ = env.step({"agent_0": oracle})
            sr.oracle_reward = rwd["agent_0"]
            sr.oracle_pass = abs(sr.oracle_reward - 1.0) < 1e-6

            # 2. empty
            env.reset(seed=seed)
            _, rwd_e, *_ = env.step({"agent_0": ""})
            sr.empty_reward = rwd_e["agent_0"]
            sr.empty_pass = sr.empty_reward == 0.0

            # 3. perturbed
            env.reset(seed=seed)
            perturbed = _perturb(oracle, rng)
            sr.perturbed_answer = perturbed
            _, rwd_p, *_ = env.step({"agent_0": perturbed})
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
# HTML report
# ---------------------------------------------------------------------------

def _e(text: str) -> str:
    """HTML-escape."""
    return html.escape(text)


def _trunc(text: str, maxlen: int = 120) -> str:
    if len(text) <= maxlen:
        return text
    return text[:maxlen] + "..."


def _badge(ok: bool) -> str:
    if ok:
        return '<span class="badge pass">PASS</span>'
    return '<span class="badge fail">FAIL</span>'


def _reward_badge(r: float | None) -> str:
    if r is None:
        return '<span class="badge error">ERR</span>'
    if r == 1.0:
        return f'<span class="badge perfect">{r}</span>'
    if r == 0.0:
        return f'<span class="badge zero">{r}</span>'
    return f'<span class="badge partial">{r:.4f}</span>'


def generate_html(
    phase1: list[EnvResult],
    phase2: dict[str, EnvResult],
    total_elapsed: float,
) -> str:
    total = len(phase1)
    env_pass = sum(1 for r in phase1 if r.all_pass)
    env_fail = total - env_pass
    oracle_ok = sum(1 for r in phase1 if r.all_oracle_pass and r.error is None)
    empty_ok = sum(1 for r in phase1 if r.all_empty_pass and r.error is None)
    pert_ok = sum(1 for r in phase1 if r.all_perturbed_pass and r.error is None)

    # Collect all partial examples across phase1 + phase2
    partial_envs: dict[str, list[SeedResult]] = {}
    for r in phase1:
        if r.has_partial:
            partial_envs.setdefault(r.env_id, []).extend(r.partial_seeds)
    for env_id, r in phase2.items():
        if r.has_partial:
            partial_envs.setdefault(env_id, []).extend(r.partial_seeds)

    # Collect all failure examples across phase1 + phase2
    fail_envs: dict[str, list[SeedResult]] = {}
    for r in phase1:
        if not r.all_pass:
            fail_envs.setdefault(r.env_id, []).extend(r.fail_seeds)
    for env_id, r in phase2.items():
        if not r.all_pass:
            fail_envs.setdefault(env_id, []).extend(r.fail_seeds)

    # Category stats
    categories: dict[str, list[EnvResult]] = {}
    for r in phase1:
        categories.setdefault(r.category, []).append(r)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    parts: list[str] = []
    parts.append(f"""\
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Reward Validation Report</title>
<style>
:root {{
  --bg: #0d1117; --fg: #c9d1d9; --card: #161b22; --border: #30363d;
  --green: #3fb950; --red: #f85149; --yellow: #d29922; --blue: #58a6ff;
  --purple: #bc8cff; --gray: #8b949e;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
       background: var(--bg); color: var(--fg); line-height: 1.6; padding: 2rem; }}
h1 {{ color: #fff; margin-bottom: .5rem; font-size: 1.8rem; }}
h2 {{ color: var(--blue); margin: 2rem 0 1rem; font-size: 1.3rem;
      border-bottom: 1px solid var(--border); padding-bottom: .4rem; }}
h3 {{ color: var(--purple); margin: 1.5rem 0 .8rem; font-size: 1.1rem; }}
.meta {{ color: var(--gray); font-size: .9rem; margin-bottom: 1.5rem; }}
.summary-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 1rem; margin-bottom: 1.5rem;
}}
.summary-card {{
  background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  padding: 1.2rem; text-align: center;
}}
.summary-card .number {{ font-size: 2rem; font-weight: 700; }}
.summary-card .label {{ font-size: .85rem; color: var(--gray); margin-top: .2rem; }}
.green {{ color: var(--green); }}
.red {{ color: var(--red); }}
.yellow {{ color: var(--yellow); }}
table {{ width: 100%; border-collapse: collapse; margin: 1rem 0;
         background: var(--card); border-radius: 8px; overflow: hidden; }}
th {{ background: #1c2128; color: var(--blue); text-align: left;
     padding: .6rem .8rem; font-size: .85rem; font-weight: 600;
     border-bottom: 2px solid var(--border); white-space: nowrap; }}
td {{ padding: .5rem .8rem; border-bottom: 1px solid var(--border);
     font-size: .85rem; vertical-align: top; }}
tr:last-child td {{ border-bottom: none; }}
tr:hover {{ background: #1c2128; }}
tr.fail-row {{ background: rgba(248,81,73,.06); }}
.badge {{
  display: inline-block; padding: 2px 8px; border-radius: 4px;
  font-size: .78rem; font-weight: 600;
}}
.badge.pass {{ background: rgba(63,185,80,.15); color: var(--green); }}
.badge.fail {{ background: rgba(248,81,73,.15); color: var(--red); }}
.badge.error {{ background: rgba(248,81,73,.25); color: var(--red); }}
.badge.perfect {{ background: rgba(63,185,80,.15); color: var(--green); }}
.badge.zero {{ background: rgba(139,148,158,.15); color: var(--gray); }}
.badge.partial {{ background: rgba(210,153,34,.15); color: var(--yellow); }}
.example-box {{
  background: #1c2128; border: 1px solid var(--border); border-radius: 6px;
  padding: 1rem; margin: .5rem 0; font-size: .82rem;
}}
.example-box .field {{ margin-bottom: .4rem; }}
.example-box .label {{ color: var(--gray); font-weight: 600; min-width: 120px; display: inline-block; }}
.example-box .value {{ color: var(--fg); }}
.example-box code {{ background: #0d1117; padding: 2px 6px; border-radius: 3px;
                     font-family: 'SF Mono', Consolas, monospace; font-size: .8rem;
                     word-break: break-all; }}
.example-box .reward {{ font-weight: 700; }}
.example-box .reward.r-ok {{ color: var(--green); }}
.example-box .reward.r-bad {{ color: var(--red); }}
.example-box .reward.r-partial {{ color: var(--yellow); }}
details {{ margin: .5rem 0; }}
summary {{ cursor: pointer; color: var(--blue); font-weight: 600; padding: .3rem 0; }}
summary:hover {{ text-decoration: underline; }}
.tag {{ display: inline-block; padding: 1px 6px; border-radius: 3px;
       font-size: .75rem; margin-right: .3rem; }}
.tag.oracle-fail {{ background: rgba(248,81,73,.15); color: var(--red); }}
.tag.empty-fail {{ background: rgba(210,153,34,.15); color: var(--yellow); }}
.tag.pert-fail {{ background: rgba(188,140,255,.15); color: var(--purple); }}
.tag.crash {{ background: rgba(248,81,73,.3); color: var(--red); }}
.progress-bar {{ height: 8px; background: var(--border); border-radius: 4px;
                overflow: hidden; margin-top: .3rem; }}
.progress-bar .fill {{ height: 100%; border-radius: 4px; }}
.section-anchor {{ scroll-margin-top: 2rem; }}
</style>
</head>
<body>
<h1>Reward Validation Report</h1>
<div class="meta">
  Generated: {now} &nbsp;|&nbsp;
  Phase 1: {PHASE1_SEEDS} seeds/env &nbsp;|&nbsp;
  Phase 2: {PHASE2_SEEDS} extra seeds for failing envs &nbsp;|&nbsp;
  Total time: {total_elapsed:.1f}s
</div>
""")

    # ---- Summary cards ----
    pct = env_pass / total * 100
    parts.append(f"""\
<div class="summary-grid">
  <div class="summary-card">
    <div class="number {'green' if env_pass == total else 'yellow'}">{env_pass}/{total}</div>
    <div class="label">All Checks Pass</div>
    <div class="progress-bar"><div class="fill" style="width:{pct:.0f}%;background:var(--green)"></div></div>
  </div>
  <div class="summary-card">
    <div class="number {'green' if oracle_ok == total else 'red'}">{oracle_ok}/{total}</div>
    <div class="label">Oracle = 1.0</div>
  </div>
  <div class="summary-card">
    <div class="number {'green' if empty_ok == total else 'red'}">{empty_ok}/{total}</div>
    <div class="label">Empty = 0.0</div>
  </div>
  <div class="summary-card">
    <div class="number {'green' if pert_ok == total else 'red'}">{pert_ok}/{total}</div>
    <div class="label">Perturbed &lt; 1.0</div>
  </div>
  <div class="summary-card">
    <div class="number yellow">{len(partial_envs)}</div>
    <div class="label">Envs with Partial Rewards</div>
  </div>
  <div class="summary-card">
    <div class="number red">{env_fail}</div>
    <div class="label">Envs with Failures</div>
  </div>
</div>
""")

    # ---- Category table ----
    parts.append('<h2>By Category</h2>\n<table>\n<tr><th>Category</th><th>Total</th>'
                 '<th>All Pass</th><th>Oracle</th><th>Empty</th><th>Perturbed</th>'
                 '<th>Partial Reward</th></tr>\n')
    for cat in sorted(categories):
        cr = categories[cat]
        ct = len(cr)
        ca = sum(1 for r in cr if r.all_pass)
        co = sum(1 for r in cr if r.all_oracle_pass and r.error is None)
        ce = sum(1 for r in cr if r.all_empty_pass and r.error is None)
        cp = sum(1 for r in cr if r.all_perturbed_pass and r.error is None)
        cpart = sum(1 for r in cr if r.has_partial)
        row_cls = '' if ca == ct else ' class="fail-row"'
        parts.append(
            f'<tr{row_cls}><td><b>{_e(cat)}</b></td><td>{ct}</td>'
            f'<td>{_badge(ca == ct)} {ca}/{ct}</td>'
            f'<td>{co}/{ct}</td><td>{ce}/{ct}</td><td>{cp}/{ct}</td>'
            f'<td>{cpart}</td></tr>\n'
        )
    parts.append('</table>\n')

    # ---- Full results table ----
    parts.append('<h2>Detailed Results</h2>\n<table>\n'
                 '<tr><th>#</th><th>Environment</th><th>Oracle (=1.0)</th>'
                 '<th>Empty (=0.0)</th><th>Perturbed (&lt;1.0)</th>'
                 '<th>Partial?</th><th>Time</th></tr>\n')
    for i, r in enumerate(phase1, 1):
        if r.error:
            parts.append(
                f'<tr class="fail-row"><td>{i}</td><td>{_e(r.env_id)}</td>'
                f'<td colspan="4"><span class="badge error">ENV ERROR</span></td>'
                f'<td>{r.elapsed_s:.1f}s</td></tr>\n'
            )
        else:
            row_cls = '' if r.all_pass else ' class="fail-row"'
            partial_mark = '<span class="badge partial">YES</span>' if r.has_partial else ''
            parts.append(
                f'<tr{row_cls}><td>{i}</td><td>{_e(r.env_id)}</td>'
                f'<td>{_badge(r.all_oracle_pass)}</td>'
                f'<td>{_badge(r.all_empty_pass)}</td>'
                f'<td>{_badge(r.all_perturbed_pass)}</td>'
                f'<td>{partial_mark}</td>'
                f'<td>{r.elapsed_s:.1f}s</td></tr>\n'
            )
    parts.append('</table>\n')

    # ---- Failure details with examples ----
    if fail_envs:
        parts.append('<h2 id="failures" class="section-anchor">Failure Details</h2>\n')
        parts.append(f'<p style="color:var(--gray)">Showing examples from Phase 1 ({PHASE1_SEEDS} seeds) '
                     f'+ Phase 2 ({PHASE2_SEEDS} extra seeds) for each failing env.</p>\n')

        for env_id in sorted(fail_envs):
            seeds_list = fail_envs[env_id]
            # Classify failure types
            oracle_fails = [s for s in seeds_list if not s.oracle_pass and s.error is None]
            empty_fails = [s for s in seeds_list if not s.empty_pass and s.error is None]
            pert_fails = [s for s in seeds_list if not s.perturbed_pass and s.error is None]
            crash_seeds = [s for s in seeds_list if s.error is not None]

            tags = []
            if oracle_fails:
                tags.append('<span class="tag oracle-fail">Oracle != 1.0</span>')
            if empty_fails:
                tags.append('<span class="tag empty-fail">Empty != 0.0</span>')
            if pert_fails:
                tags.append('<span class="tag pert-fail">Perturbed == 1.0</span>')
            if crash_seeds:
                tags.append('<span class="tag crash">Crash</span>')

            parts.append(f'<h3>{_e(env_id)} {"".join(tags)}</h3>\n')

            # Show crash examples
            if crash_seeds:
                parts.append(f'<details open><summary>Crash Examples ({len(crash_seeds)} seeds)</summary>\n')
                for s in crash_seeds[:5]:
                    err_last = s.error.strip().splitlines()[-1] if s.error else ""
                    parts.append(
                        f'<div class="example-box">'
                        f'<div class="field"><span class="label">Seed:</span> {s.seed}</div>'
                        f'<div class="field"><span class="label">Error:</span> <code>{_e(err_last)}</code></div>'
                        f'</div>\n'
                    )
                parts.append('</details>\n')

            # Show oracle failure examples
            if oracle_fails:
                parts.append(f'<details open><summary>Oracle Reward != 1.0 ({len(oracle_fails)} examples)</summary>\n')
                for s in oracle_fails[:8]:
                    parts.append(
                        f'<div class="example-box">'
                        f'<div class="field"><span class="label">Seed:</span> {s.seed}</div>'
                        f'<div class="field"><span class="label">Oracle Answer:</span> <code>{_e(_trunc(s.oracle_answer))}</code></div>'
                        f'<div class="field"><span class="label">Oracle Reward:</span> '
                        f'<span class="reward r-bad">{s.oracle_reward}</span> (expected 1.0)</div>'
                        f'</div>\n'
                    )
                parts.append('</details>\n')

            # Show empty failure examples
            if empty_fails:
                parts.append(f'<details open><summary>Empty Reward != 0.0 ({len(empty_fails)} examples)</summary>\n')
                for s in empty_fails[:8]:
                    parts.append(
                        f'<div class="example-box">'
                        f'<div class="field"><span class="label">Seed:</span> {s.seed}</div>'
                        f'<div class="field"><span class="label">Empty Reward:</span> '
                        f'<span class="reward r-bad">{s.empty_reward}</span> (expected 0.0)</div>'
                        f'<div class="field"><span class="label">Oracle Answer:</span> <code>{_e(_trunc(s.oracle_answer))}</code></div>'
                        f'</div>\n'
                    )
                parts.append('</details>\n')

            # Show perturbed failure examples
            if pert_fails:
                parts.append(f'<details open><summary>Perturbed Reward == 1.0 ({len(pert_fails)} examples)</summary>\n')
                for s in pert_fails[:8]:
                    parts.append(
                        f'<div class="example-box">'
                        f'<div class="field"><span class="label">Seed:</span> {s.seed}</div>'
                        f'<div class="field"><span class="label">Oracle Answer:</span> <code>{_e(_trunc(s.oracle_answer))}</code></div>'
                        f'<div class="field"><span class="label">Perturbed:</span> <code>{_e(_trunc(s.perturbed_answer))}</code></div>'
                        f'<div class="field"><span class="label">Perturbed Reward:</span> '
                        f'<span class="reward r-bad">{s.perturbed_reward}</span> (expected &lt; 1.0)</div>'
                        f'</div>\n'
                    )
                parts.append('</details>\n')

    # ---- Partial reward examples ----
    parts.append('<h2 id="partials" class="section-anchor">Partial Reward Examples (0 &lt; reward &lt; 1)</h2>\n')
    if partial_envs:
        parts.append(f'<p style="color:var(--gray)">{len(partial_envs)} environments produced partial rewards '
                     f'on perturbed answers. These graders give credit for partially-correct answers.</p>\n')
        for env_id in sorted(partial_envs):
            seeds_list = partial_envs[env_id]
            # Deduplicate by seed
            seen = set()
            unique = []
            for s in seeds_list:
                if s.seed not in seen:
                    seen.add(s.seed)
                    unique.append(s)
            unique.sort(key=lambda s: s.perturbed_reward or 0, reverse=True)

            parts.append(f'<h3>{_e(env_id)} '
                         f'<span class="badge partial">{len(unique)} examples</span></h3>\n')
            parts.append('<details open><summary>Show examples</summary>\n')
            for s in unique[:10]:
                r_val = s.perturbed_reward
                parts.append(
                    f'<div class="example-box">'
                    f'<div class="field"><span class="label">Seed:</span> {s.seed}</div>'
                    f'<div class="field"><span class="label">Oracle Answer:</span> <code>{_e(_trunc(s.oracle_answer))}</code></div>'
                    f'<div class="field"><span class="label">Perturbed:</span> <code>{_e(_trunc(s.perturbed_answer))}</code></div>'
                    f'<div class="field"><span class="label">Reward:</span> '
                    f'<span class="reward r-partial">{r_val:.6f}</span></div>'
                    f'</div>\n'
                )
            parts.append('</details>\n')
    else:
        parts.append('<p>No environments produced partial rewards (all rewards are exactly 0.0 or 1.0).</p>\n')

    parts.append('</body></html>')
    return "".join(parts)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    total_t0 = time.time()

    # ---- Phase 1: scan all envs ----
    print(f"=== Phase 1: scanning {len(ALL_ENV_IDS)} envs x {PHASE1_SEEDS} seeds ===")
    phase1: list[EnvResult] = []
    for i, env_id in enumerate(ALL_ENV_IDS, 1):
        print(f"  [{i}/{len(ALL_ENV_IDS)}] {env_id} ... ", end="", flush=True)
        r = run_env(env_id, PHASE1_SEEDS)
        phase1.append(r)
        tag = "PASS" if r.all_pass else "FAIL"
        extra = ""
        if r.has_partial:
            extra = f"  (partial: {len(r.partial_seeds)} seeds)"
        print(f"{tag} ({r.elapsed_s:.1f}s){extra}")

    fail_ids = [r.env_id for r in phase1 if not r.all_pass]
    print(f"\nPhase 1 done. {len(phase1) - len(fail_ids)}/{len(phase1)} pass, "
          f"{len(fail_ids)} fail.\n")

    # ---- Phase 2: deep-dive failing envs ----
    phase2: dict[str, EnvResult] = {}
    if fail_ids:
        print(f"=== Phase 2: {len(fail_ids)} failing envs x {PHASE2_SEEDS} extra seeds ===")
        for i, env_id in enumerate(fail_ids, 1):
            print(f"  [{i}/{len(fail_ids)}] {env_id} ... ", end="", flush=True)
            r = run_env(env_id, PHASE2_SEEDS, seed_offset=10000)
            phase2[env_id] = r
            n_fail = len(r.fail_seeds)
            n_partial = len(r.partial_seeds)
            print(f"done ({r.elapsed_s:.1f}s) — {n_fail} fails, {n_partial} partials")
        print()

    total_elapsed = time.time() - total_t0

    report = generate_html(phase1, phase2, total_elapsed)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Report written to {REPORT_PATH}")
    print(f"Total time: {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()
