"""Unified tests for all IsoBench environments (using the original dataset)."""

from __future__ import annotations

from pathlib import Path
import random
import unittest

try:
    from datasets import load_dataset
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

ISOBENCH_ENVS = {
    "IsoBench/MathParity-v0": "math_parity",
    "IsoBench/MathConvexity-v0": "math_convexity",
    "IsoBench/MathBreakpoint-v0": "math_breakpoint",
    "IsoBench/Chemistry-v0": "chemistry",
    "IsoBench/Physics-v0": "physics",
    "IsoBench/GraphConnectivity-v0": "graph_connectivity",
    "IsoBench/GraphMaxflow-v0": "graph_maxflow",
    "IsoBench/GraphIsomorphism-v0": "graph_isomorphism",
    "IsoBench/WinnerId-v0": "winner_id",
    "IsoBench/Puzzle-v0": "puzzle",
}

DATASET_NAME = "isobench/IsoBench"
DATASET_SPLIT = "validation"
_DATASET_CACHE: dict[str, object] = {}


def _load_isobench(task_name: str):
    dataset = _DATASET_CACHE.get(task_name)
    if dataset is None:
        dataset = load_dataset(DATASET_NAME, task_name, split=DATASET_SPLIT)
        _DATASET_CACHE[task_name] = dataset
    return dataset


class TestIsoBench(unittest.TestCase):
    """Test all IsoBench single-turn environments."""

    def _get_output_dir(self, env_id: str) -> Path:
        env_name = env_id.split("/")[1].replace("-v0", "")
        snake_name = "".join(
            f"_{c.lower()}" if c.isupper() else c for c in env_name
        ).lstrip("_")
        return Path(__file__).resolve().parent / f"test_output_isobench_{snake_name}"

    def _setup_output_dir(self, output_dir: Path) -> None:
        if output_dir.exists():
            for p in output_dir.glob("*"):
                if p.is_file():
                    p.unlink()
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

    def _expected_oracle(self, env, entry):
        choices = env._get_choices(entry)
        return env._process_ground_truth(entry, choices)

    def _test_env(self, env_id: str, task_name: str) -> None:
        output_dir = self._get_output_dir(env_id)
        self._setup_output_dir(output_dir)

        test_seed = random.randint(0, 9999)
        print(f"\n[{env_id}] Using random seed: {test_seed}")

        env = gym_v.make(env_id)
        obs, info = env.reset(seed=test_seed)

        self.assertIsNotNone(obs.image)
        obs.image.save(output_dir / "0_reset.png")

        print("\n" + "=" * 80)
        print(f"[{env_id}] SEED: {test_seed}")
        print(f"[{env_id}] DESCRIPTION:\n")
        desc = getattr(env, "description", "") or ""
        print(desc[:500] if len(desc) > 500 else desc)
        print(f"\n[{env_id}] OBS.TEXT:\n")
        text = obs.text or "No text"
        print(text[:500] if len(text) > 500 else text)
        print("=" * 80 + "\n")

        oracle = info.get("oracle_answer", None)
        self.assertIsNotNone(oracle, f"{env_id}: oracle_answer not found in info")
        action_oracle = oracle if isinstance(oracle, str) else str(oracle)

        _, reward, terminated, truncated, info_ok = env.step(action_oracle)
        self.assertTrue(terminated)
        self.assertTrue(truncated)
        self.assertIsInstance(reward, float)
        self.assertEqual(reward, 1.0)
        self.assertTrue(info_ok.get("correct", False))

        env.reset(seed=test_seed)
        _, reward2, terminated2, truncated2, info_bad = env.step("")
        self.assertTrue(terminated2)
        self.assertTrue(truncated2)
        self.assertIsInstance(reward2, float)
        self.assertEqual(reward2, 0.0)
        self.assertFalse(info_bad.get("correct", True))

        entry_idx = info.get("isobench_index")
        self.assertIsInstance(entry_idx, int)

        dataset = _load_isobench(task_name)
        entry = dataset[entry_idx]
        expected = self._expected_oracle(env, entry)
        self.assertEqual(
            oracle,
            expected,
            f"{env_id}: oracle_answer must match IsoBench dataset entry",
        )

        print(
            f"[ok] {env_id}: oracle matches IsoBench dataset (seed={test_seed}, entry={entry_idx})"
        )


def _make_test_method(env_id: str, task_name: str):
    def test_method(self):
        self._test_env(env_id, task_name)

    env_name = env_id.split("/")[1].replace("-v0", "")
    test_method.__name__ = f"test_{env_name.lower()}"
    test_method.__doc__ = f"Test {env_id} environment."
    return test_method


for _env_id, _task_name in ISOBENCH_ENVS.items():
    _test_method = _make_test_method(_env_id, _task_name)
    setattr(TestIsoBench, _test_method.__name__, _test_method)


if __name__ == "__main__":
    unittest.main()
