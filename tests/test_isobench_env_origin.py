"""Smoke tests for IsoBench environments."""

from __future__ import annotations

import unittest
from unittest import mock

try:
    import datasets  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    raise unittest.SkipTest("datasets not installed; install gym-v[isobench].")

try:
    import gym_v
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "Failed to import `gym_v`. Run tests from the `gym-v/` directory "
        "(e.g. `cd gym-v && python -m unittest ...`) or install it with "
        "`pip install -e gym-v`."
    ) from e

import gym_v.envs  # noqa: F401  # register built-in envs
from PIL import Image


def _fake_load_dataset(dataset_name: str, task_name: str, split: str = "validation", **_kwargs):
    if task_name == "math_parity":
        return [
            {
                "label": "odd",
                "choices": ["even", "odd", "neither"],
                "image": Image.new("RGB", (16, 16), (10, 20, 30)),
                "metadata": {"source": "unit-test"},
            }
        ]
    if task_name == "chemistry":
        return [
            {
                "label": 1,
                "choices": ["A", "B", "C"],
                "question": "Which option is correct?",
                "image": None,
                "metadata": {"source": "unit-test"},
            }
        ]
    return [
        {
            "label": "no",
            "choices": ["yes", "no"],
            "image": None,
        }
    ]


class TestIsoBench(unittest.TestCase):
    def _make_env(self, env_id: str):
        from gym_v.envs.isobench import base as isobench_base

        with mock.patch.object(
            isobench_base, "load_dataset", side_effect=_fake_load_dataset
        ):
            return gym_v.make(env_id)

    def _assert_env(self, env_id: str):
        env = self._make_env(env_id)
        obs, info = env.reset(seed=123)

        self.assertIsNotNone(obs.image)
        self.assertIsInstance(obs.text, str)
        self.assertIn("isobench_index", info)

        oracle = info.get("oracle_answer")
        self.assertIsInstance(oracle, str)
        self.assertTrue(oracle)

        _, reward, terminated, truncated, info_ok = env.step(oracle)
        self.assertTrue(terminated)
        self.assertTrue(truncated)
        self.assertEqual(reward, 1.0)
        self.assertTrue(info_ok.get("correct", False))

        env.reset(seed=123)
        _, reward_bad, terminated_bad, truncated_bad, info_bad = env.step("__wrong__")
        self.assertTrue(terminated_bad)
        self.assertTrue(truncated_bad)
        self.assertEqual(reward_bad, 0.0)
        self.assertFalse(info_bad.get("correct", True))

    def test_math_parity(self):
        self._assert_env("IsoBench/MathParity-v0")

    def test_chemistry(self):
        self._assert_env("IsoBench/Chemistry-v0")


if __name__ == "__main__":
    unittest.main()
