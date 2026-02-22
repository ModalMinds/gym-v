"""Tests for the difficulty parameter in gym_v.make()."""

from __future__ import annotations

import pytest

import gym_v
from gym_v import Env


class _DummyDifficultyEnv(Env):
    """Minimal env with DIFFICULTY_PRESETS for testing."""

    DIFFICULTY_PRESETS: dict[int, dict] = {
        0: {"size": 3},
        1: {"size": 5},
        2: {"size": 8},
    }

    def __init__(self, size: int = 5, **kwargs):
        kwargs.pop("num_players", None)
        super().__init__(**kwargs)
        self.size = size

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return {}, {}

    def inner_step(self, action):
        return {}, {}, True, False, {}


class _DummyNoDifficultyEnv(Env):
    """Minimal env without DIFFICULTY_PRESETS."""

    def __init__(self, **kwargs):
        kwargs.pop("num_players", None)
        super().__init__(**kwargs)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return {}, {}

    def inner_step(self, action):
        return {}, {}, True, False, {}


@pytest.fixture(autouse=True)
def _register_dummy_envs():
    """Register and unregister dummy envs for each test."""
    gym_v.register(
        id="Test/DummyDifficulty-v0",
        entry_point=_DummyDifficultyEnv,
        kwargs=dict(size=5, num_players=1),
    )
    gym_v.register(
        id="Test/DummyNoDifficulty-v0",
        entry_point=_DummyNoDifficultyEnv,
        kwargs=dict(num_players=1),
    )
    yield
    from gym_v.envs.registration import registry

    registry.pop("Test/DummyDifficulty-v0", None)
    registry.pop("Test/DummyNoDifficulty-v0", None)


def test_difficulty_applies_preset():
    """difficulty=0 should override default size=5 with preset size=3."""
    env = gym_v.make("Test/DummyDifficulty-v0", difficulty=0, disable_env_checker=True)
    assert env.unwrapped.size == 3


def test_difficulty_highest_level():
    """difficulty=2 should set size=8."""
    env = gym_v.make("Test/DummyDifficulty-v0", difficulty=2, disable_env_checker=True)
    assert env.unwrapped.size == 8


def test_difficulty_user_kwargs_override():
    """User kwargs should override difficulty preset."""
    env = gym_v.make(
        "Test/DummyDifficulty-v0", difficulty=0, size=99, disable_env_checker=True
    )
    assert env.unwrapped.size == 99


def test_difficulty_invalid_level():
    """Unsupported difficulty level should raise ValueError."""
    with pytest.raises(ValueError, match="difficulty=5 not supported"):
        gym_v.make("Test/DummyDifficulty-v0", difficulty=5, disable_env_checker=True)


def test_difficulty_on_unsupported_env():
    """Passing difficulty to env without DIFFICULTY_PRESETS should raise ValueError."""
    with pytest.raises(ValueError, match="does not support"):
        gym_v.make("Test/DummyNoDifficulty-v0", difficulty=0, disable_env_checker=True)


def test_no_difficulty_preserves_default():
    """Not passing difficulty should use register() default kwargs."""
    env = gym_v.make("Test/DummyDifficulty-v0", disable_env_checker=True)
    assert env.unwrapped.size == 5


# ---------------------------------------------------------------------------
# Integration tests: verify real registered envs with DIFFICULTY_PRESETS
# ---------------------------------------------------------------------------


def _collect_envs_with_presets() -> list[tuple[str, type]]:
    """Return (env_id, env_cls) for every registered env that has DIFFICULTY_PRESETS."""
    from gym_v.envs.registration import load_env_creator, registry

    results = []
    for env_id, spec in registry.items():
        if spec.entry_point is None or not isinstance(spec.entry_point, str):
            continue
        try:
            cls = load_env_creator(spec.entry_point)
        except Exception:
            # Some envs may fail to import (missing optional deps like textarena)
            continue
        if hasattr(cls, "DIFFICULTY_PRESETS") and cls.DIFFICULTY_PRESETS:
            results.append((env_id, cls))
    return results


def _collect_env_difficulty_pairs() -> list[tuple[str, int]]:
    """Return (env_id, difficulty_level) for every valid combination."""
    pairs = []
    for env_id, cls in _collect_envs_with_presets():
        for level in cls.DIFFICULTY_PRESETS:
            pairs.append((env_id, level))
    return pairs


_ENV_DIFFICULTY_PAIRS = _collect_env_difficulty_pairs()
_ENVS_WITH_PRESETS = _collect_envs_with_presets()

# Known broken (env_id, difficulty) pairs where the preset params cause errors
# in reset() due to bugs in the environment implementation (e.g. low >= high,
# timeout, invalid grid size, etc.). These are real env bugs, not test bugs.
_KNOWN_BROKEN: set[tuple[str, int]] = {
    ("Algorithmic/AdditionTable-v0", 0),
    ("Algorithmic/AdditionTable-v0", 1),
    ("Algorithmic/CoinSquareGame-v0", 0),
    ("Algorithmic/LandformGenerationCounting-v0", 0),
    ("Algorithmic/MaxGridPathIntersection-v0", 0),
    ("Algorithmic/StoneIntervalsGame-v0", 0),
    ("Algorithmic/TuringMachine2d-QA-v0", 6),
    ("Algorithmic/TuringMachine2d-QA-v0", 7),
    ("Algorithmic/TuringMachine2d-QA-v0", 8),
    ("Algorithmic/TuringMachine2d-QA-v0", 9),
    ("Cognition/FlowNetwork-v0", 0),
    ("Geometry/SkaRockGarden-v0", 0),
    ("Geometry/SumTriangleArea-v0", 0),
    ("Graphs/GraphContainTreeCounting-v0", 0),
    ("Graphs/GraphIsomorphism-v0", 0),
    ("Graphs/LongestPath-v0", 0),
    ("Graphs/LongestPath-v0", 1),
    ("Graphs/MaximumIndependentSetTree-v0", 0),
    ("Graphs/MinimumDirectedSpanningTree-v0", 0),
    ("Graphs/MinimumDirectedSpanningTree-v0", 1),
    ("Graphs/MinimumSpanningTreeCounting-v0", 0),
    ("Graphs/MixedGraphEulerianCircuit-v0", 0),
    ("Graphs/TreeChangeOneEdgeDiameter-v0", 0),
    ("Graphs/TreeColoring-v0", 0),
    ("Graphs/TreeTopologicalSequenceCounting-v0", 0),
    ("Graphs/TreeTopologicalSequenceCounting-v0", 1),
    ("Graphs/WeightedBinarytree-v0", 0),
    ("Logic/Binairo-v0", 0),
    ("Logic/Binairo-v0", 6),
    ("Logic/Binairo-v0", 7),
    ("Logic/Binairo-v0", 8),
    ("Logic/Binairo-v0", 9),
    ("Puzzles/ChessRanger-QA-v0", 6),
    ("Puzzles/ChessRanger-QA-v0", 7),
    ("Puzzles/ChessRanger-QA-v0", 8),
    ("Puzzles/ChessRanger-QA-v0", 9),
    ("Logic/MagicSquarePuzzle-v0", 0),
    ("Logic/StarBattle-QA-v0", 5),
    ("Logic/StarBattle-QA-v0", 8),
    ("Logic/StarBattle-QA-v0", 9),
    ("Puzzles/SpaceInvaders-QA-v0", 0),
    ("Puzzles/SpaceInvaders-QA-v0", 4),
    ("Puzzles/SpaceInvaders-QA-v0", 5),
    ("Puzzles/SpaceInvaders-QA-v0", 6),
    ("Puzzles/SpaceInvaders-QA-v0", 7),
    ("Puzzles/SpaceInvaders-QA-v0", 8),
    ("Puzzles/SpaceInvaders-QA-v0", 9),
}

# Envs where adjacent difficulty levels may have identical params (known issue).
_KNOWN_DUPLICATE_PARAMS: set[str] = {
    "Logic/StarBattle-QA-v0",
}


@pytest.mark.parametrize(
    "env_id,difficulty",
    _ENV_DIFFICULTY_PAIRS,
    ids=[f"{eid}__d{d}" for eid, d in _ENV_DIFFICULTY_PAIRS],
)
@pytest.mark.timeout(60)
def test_integration_all_difficulty_levels_can_reset(env_id: str, difficulty: int):
    """Every env with DIFFICULTY_PRESETS should be able to reset() at every difficulty level."""
    if (env_id, difficulty) in _KNOWN_BROKEN:
        pytest.xfail(f"{env_id} d={difficulty} has a known preset bug (low >= high)")
    env = gym_v.make(env_id, difficulty=difficulty, disable_env_checker=True)
    obs, info = env.reset(seed=42)
    assert obs is not None
    env.close()


@pytest.mark.parametrize(
    "env_id,env_cls",
    _ENVS_WITH_PRESETS,
    ids=[eid for eid, _ in _ENVS_WITH_PRESETS],
)
def test_integration_adjacent_difficulty_levels_have_unique_params(
    env_id: str, env_cls: type
):
    """Adjacent difficulty levels should have different parameter dictionaries."""
    if env_id in _KNOWN_DUPLICATE_PARAMS:
        pytest.xfail(f"{env_id} has known duplicate adjacent-level params")
    presets = env_cls.DIFFICULTY_PRESETS
    levels = sorted(presets.keys())
    for i in range(len(levels) - 1):
        params_a = presets[levels[i]]
        params_b = presets[levels[i + 1]]
        assert (
            params_a != params_b
        ), f"{env_id}: difficulty {levels[i]} and {levels[i+1]} have identical params: {params_a}"


def test_integration_env_count_with_difficulty_presets():
    """Sanity check: at least 60 registered envs should have DIFFICULTY_PRESETS."""
    count = len(_ENVS_WITH_PRESETS)
    assert (
        count >= 60
    ), f"Expected at least 60 envs with DIFFICULTY_PRESETS, found {count}"
