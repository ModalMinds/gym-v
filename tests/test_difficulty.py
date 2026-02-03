"""Unit tests for the difficulty feature (simplified)."""

from __future__ import annotations

import pytest

from gym_v.utils.parameter_controller import (
    ParameterController,
    linear_scale,
    staged_value,
)


def test_linear_scale_caps_and_steps():
    assert linear_scale(0, 3, 10, 1) == 3
    assert linear_scale(5, 3, 10, 1) == 8
    assert linear_scale(100, 3, 10, 1) == 10


def test_staged_value_selects_highest_threshold():
    stages = [(0, "Easy"), (3, "Medium"), (6, "Hard")]
    assert staged_value(0, stages) == "Easy"
    assert staged_value(4, stages) == "Medium"
    assert staged_value(10, stages) == "Hard"


class TestParameterController:
    def test_static_mapping(self):
        class SimpleController(ParameterController):
            @staticmethod
            def get_parameters(difficulty: int):
                return {"size": min(10, 3 + difficulty)}

        assert SimpleController.get_parameters(0) == {"size": 3}
        assert SimpleController.get_parameters(5) == {"size": 8}


class TestControllerModules:
    def test_rlve_controller_mapping(self):
        from gym_v.envs.rlve.parameter_controllers import (
            RLVEDefaultController,
            RLVENumbrixController,
            get_controller_for_env,
        )

        params = RLVENumbrixController.get_parameters(0)
        assert params["max_n_m"] == 2
        assert params["sparsity"] == 0.3

        controller_cls = get_controller_for_env("UnknownEnv")
        assert controller_cls is RLVEDefaultController


class TestEnvDifficulty:
    def test_env_difficulty_init_and_validation(self):
        from gym_v.core import Env

        class TestEnv(Env):
            def inner_step(self, action):
                pass

            @property
            def description(self):
                return "Test"

        env = TestEnv()
        assert env.difficulty is None

        env = TestEnv(difficulty=5)
        assert env.difficulty == 5

        with pytest.raises(ValueError, match="non-negative"):
            TestEnv(difficulty=-1)
