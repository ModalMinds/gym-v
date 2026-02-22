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
