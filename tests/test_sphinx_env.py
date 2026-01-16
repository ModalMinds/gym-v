"""Unified tests for Sphinx environments."""

from __future__ import annotations

from pathlib import Path
import random
import unittest

try:
    import gym_v
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "Failed to import `gym_v`. Run tests from the `gym-v/` directory "
        "(e.g. `cd gym-v && python -m unittest ...`) or install it with "
        "`pip install -e gym-v`."
    ) from e


SPHINX_ENVS = {
    "Sphinx/TransformResult-v0": "transform_result",
    "Sphinx/SymmetryFill-v0": "symmetry_fill",
    "Sphinx/TransformResultPoly-v0": "transform_result_poly",
    "Sphinx/SymmetryFillPoly-v0": "symmetry_fill_poly",
}


class TestSphinx(unittest.TestCase):
    """Test Sphinx single-turn environments."""

    def _get_output_dir(self, env_id: str) -> Path:
        """Get output directory for a given environment."""
        env_name = env_id.split("/")[1].replace("-v0", "")
        snake_name = "".join(
            f"_{c.lower()}" if c.isupper() else c for c in env_name
        ).lstrip("_")
        return Path(__file__).resolve().parent / f"test_output_sphinx_{snake_name}"

    def _setup_output_dir(self, output_dir: Path) -> None:
        """Create or clean output directory."""
        if output_dir.exists():
            for p in output_dir.glob("*"):
                if p.is_file():
                    p.unlink()
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

    def _test_env(self, env_id: str, env_name: str) -> None:
        """Test a single Sphinx environment."""
        output_dir = self._get_output_dir(env_id)
        self._setup_output_dir(output_dir)

        test_seed = random.randint(0, 9999)
        print(f"\n[{env_id}] Using random seed: {test_seed}")

        env = gym_v.make(env_id)

        # 1. Reset - Sphinx envs now return dicts for multi-agent support
        obs_dict, info_dict = env.reset(seed=test_seed)

        # Assume agent_0 is the default agent (num_players=1)
        agent_id = "agent_0"
        self.assertIn(agent_id, obs_dict, f"{env_id}: {agent_id} not in obs_dict")
        obs = obs_dict[agent_id]
        info = info_dict[agent_id]

        # 2. Save image
        self.assertIsNotNone(obs.image, f"{env_id}: obs.image should not be None")
        obs.image.save(output_dir / "0_reset.png")

        # 3. Get oracle answer
        oracle = info.get("oracle_answer")
        self.assertIsInstance(
            oracle, str, f"{env_id}: oracle_answer should be a string"
        )
        self.assertGreater(
            len(oracle), 0, f"{env_id}: oracle_answer should not be empty"
        )

        print("\n" + "=" * 80)
        print(f"[{env_id}] SEED: {test_seed}")
        print(f"[{env_id}] DESCRIPTION:\n")
        print(env.description[:500] if len(env.description) > 500 else env.description)
        print(f"\n[{env_id}] OBS.TEXT:\n")
        text = obs.text or "No text"
        print(text[:500] if len(text) > 500 else text)
        print(f"\n[{env_id}] ORACLE ANSWER:\n")
        print(oracle[:300] + "..." if len(oracle) > 300 else oracle)
        print("=" * 80 + "\n")

        # 4. Verify reward with correct answer
        action_dict = {agent_id: oracle}
        obs_dict2, reward_dict, terminated_dict, truncated_dict, info_dict2 = env.step(
            action_dict
        )

        self.assertIn(agent_id, reward_dict)
        self.assertIn(agent_id, terminated_dict)

        self.assertTrue(
            terminated_dict[agent_id], f"{env_id}: terminated should be True after step"
        )
        self.assertIsInstance(
            reward_dict[agent_id], float, f"{env_id}: reward should be a float"
        )
        self.assertEqual(
            reward_dict[agent_id],
            1.0,
            f"{env_id}: Expected reward 1.0 for oracle answer, got {reward_dict[agent_id]}",
        )

        # 5. Verify info still contains oracle_answer after step
        oracle2 = info_dict2[agent_id].get("oracle_answer")
        self.assertIsNotNone(
            oracle2, f"{env_id}: info should contain oracle_answer after step"
        )

        # 6. Test with wrong answer
        env.reset(seed=test_seed)
        action_wrong = {agent_id: ""}
        obs_d_w, reward_d_w, term_d_w, trunc_d_w, info_d_w = env.step(action_wrong)

        self.assertTrue(
            term_d_w[agent_id], f"{env_id}: terminated should be True for wrong answer"
        )
        self.assertEqual(
            reward_d_w[agent_id],
            0.0,
            f"{env_id}: Expected reward 0.0 for wrong answer, got {reward_d_w[agent_id]}",
        )

        # 7. Test with multiple seeds (consistency check)
        print(f"[{env_id}] Testing with 3 additional seeds...")
        for i in range(3):
            seed = random.randint(0, 9999)
            obs_d, info_d = env.reset(seed=seed)

            obs_test = obs_d[agent_id]
            info_test = info_d[agent_id]
            oracle_test = info_test.get("oracle_answer")

            self.assertIsNotNone(
                obs_test.image, f"{env_id}: obs.image should not be None (seed={seed})"
            )
            obs_test.image.save(output_dir / f"{i + 1}_seed_{seed}.png")

            self.assertIsNotNone(
                oracle_test, f"{env_id}: oracle_answer should not be None (seed={seed})"
            )

            # Verify step works
            act_d = {agent_id: oracle_test}
            obs_s, rew_s, term_s, trunc_s, info_s = env.step(act_d)
            self.assertTrue(
                term_s[agent_id], f"{env_id}: terminated should be True (seed={seed})"
            )
            self.assertEqual(rew_s[agent_id], 1.0)

            print(f"  ✓ Seed {seed}: Generated valid puzzle with oracle answer")

        env.close()
        print(f"✅ {env_id}: All tests passed (primary_seed={test_seed})")


def _make_test_method(env_id: str, env_name: str):
    """Factory function to create test methods for each environment."""

    def test_method(self):
        self._test_env(env_id, env_name)

    test_method.__name__ = f"test_{env_name.lower()}"
    test_method.__doc__ = f"Test {env_id} environment."
    return test_method


# Dynamically add test methods for each environment
for _env_id, _env_name in SPHINX_ENVS.items():
    _test_method = _make_test_method(_env_id, _env_name)
    setattr(TestSphinx, _test_method.__name__, _test_method)


if __name__ == "__main__":
    unittest.main()
