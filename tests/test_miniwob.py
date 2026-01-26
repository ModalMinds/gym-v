"""Tests for BrowserGym MiniWoB environment integration.

This module tests the integration of MiniWoB environments from BrowserGym into gym-v.
Tests verify environment creation, observation format, action execution, and the
multi-agent dictionary interface for interactive web tasks.
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest

import gym_v
from gym_v.core import Observation

# Auto-configure MINIWOB_URL if not set
if "MINIWOB_URL" not in os.environ:
    # Try to find miniwob-plusplus relative to BrowserGym location
    browsergym_path = Path(__file__).resolve().parent.parent.parent / "BrowserGym"
    miniwob_path = browsergym_path / "miniwob-plusplus" / "miniwob" / "html" / "miniwob"

    if miniwob_path.exists():
        os.environ["MINIWOB_URL"] = f"file://{miniwob_path}/"
        print(f"Auto-configured MINIWOB_URL: {os.environ['MINIWOB_URL']}")
    else:
        raise RuntimeError(
            f"MINIWOB_URL not set and could not find miniwob-plusplus at {miniwob_path}. "
            "Please set MINIWOB_URL environment variable or run 'make setup-miniwob' in BrowserGym."
        )


MINIWOB_ENVS = {
    "BrowserGym/ClickTest-v0": "click_test",
    "BrowserGym/LoginUser-v0": "login_user",
    "BrowserGym/ClickButton-v0": "click_button",
    "BrowserGym/ChooseList-v0": "choose_list",
}


class TestMiniWoBEnvironments(unittest.TestCase):
    """Test suite for MiniWoB environment integration.

    Tests verify:
    1. Environment creation and reset
    2. Observation format (image, text, metadata)
    3. Action space and execution
    4. Multi-agent dictionary interface
    5. Episode termination
    """

    def _get_output_dir(self, env_id: str) -> Path:
        """Get output directory for environment test artifacts.

        Args:
            env_id: Environment ID (e.g., "BrowserGym/ClickTest-v0")

        Returns:
            Path to output directory
        """
        suite, name = env_id.split("/")
        name_clean = name.replace("-v0", "")
        snake_name = "".join(
            f"_{c.lower()}" if c.isupper() else c for c in name_clean
        ).lstrip("_")
        return (
            Path(__file__).resolve().parent
            / f"test_output_{suite.lower()}_{snake_name}"
        )

    def _setup_output_dir(self, output_dir: Path) -> None:
        """Create or clean output directory.

        Args:
            output_dir: Directory to setup
        """
        if output_dir.exists():
            for p in output_dir.glob("*"):
                if p.is_file():
                    p.unlink()
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

    def _test_env(self, env_id: str, env_name: str) -> None:
        """Test a single MiniWoB environment.

        Args:
            env_id: Environment ID for gym_v.make()
            env_name: Human-readable environment name
        """
        output_dir = self._get_output_dir(env_id)
        self._setup_output_dir(output_dir)

        test_seed = 42
        print(f"\n[{env_id}] Using seed: {test_seed}")

        env = gym_v.make(env_id, headless=True)

        # Test 1: Reset and observation format
        obs_dict, info_dict = env.reset(seed=test_seed)

        agent_id = "agent_0"
        self.assertIn(agent_id, obs_dict, f"{env_id}: agent_0 not in obs_dict")
        self.assertIn(agent_id, info_dict, f"{env_id}: agent_0 not in info_dict")

        obs: Observation = obs_dict[agent_id]
        info = info_dict[agent_id]

        # Test 2: Observation components
        self.assertIsNotNone(obs.image, f"{env_id}: obs.image is None")
        self.assertIsNotNone(obs.text, f"{env_id}: obs.text is None")
        self.assertIsInstance(obs.text, str, f"{env_id}: obs.text is not string")
        self.assertGreater(len(obs.text), 0, f"{env_id}: obs.text is empty")

        # Save initial screenshot
        obs.image.save(output_dir / "0_reset.png")

        # Test 3: Environment description
        desc = env.description
        self.assertIsInstance(desc, str, f"{env_id}: description is not string")
        self.assertGreater(len(desc), 0, f"{env_id}: description is empty")

        # Print diagnostic info
        print("\n" + "=" * 80)
        print(f"[{env_id}] SEED: {test_seed}")
        print(f"[{env_id}] DESCRIPTION:")
        desc_preview = desc[:500] if len(desc) > 500 else desc
        print(desc_preview)
        print(f"\n[{env_id}] INITIAL OBS.TEXT:")
        text_preview = obs.text[:500] if len(obs.text) > 500 else obs.text
        print(text_preview)
        print(f"\n[{env_id}] INFO KEYS: {list(info.keys())}")
        print("=" * 80 + "\n")

        # Test 4: Multi-step interaction
        # Try a simple action (may not succeed, but should not crash)
        # Use noop action to verify the environment can execute steps
        action_dict = {agent_id: "noop()"}
        obs_dict_step, reward_dict, terminated_dict, truncated_dict, info_dict_step = (
            env.step(action_dict)
        )

        # Verify return types
        self.assertIn(agent_id, obs_dict_step)
        self.assertIn(agent_id, reward_dict)
        self.assertIn(agent_id, terminated_dict)
        self.assertIn(agent_id, truncated_dict)
        self.assertIn(agent_id, info_dict_step)

        self.assertIsInstance(obs_dict_step[agent_id], Observation)
        self.assertIsInstance(reward_dict[agent_id], float)
        self.assertIsInstance(terminated_dict[agent_id], bool)
        self.assertIsInstance(truncated_dict[agent_id], bool)

        # Test 5: Episode terminates properly
        step_count = 1
        max_steps = 50  # Safety limit
        obs_dict = obs_dict_step

        while (
            not terminated_dict[agent_id]
            and not truncated_dict[agent_id]
            and step_count < max_steps
        ):
            # Continue with noop actions
            action_dict = {agent_id: "noop()"}
            obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict_step = (
                env.step(action_dict)
            )
            step_count += 1

            # Save screenshot every 5 steps
            if step_count % 5 == 0:
                obs_dict[agent_id].image.save(output_dir / f"step_{step_count}.png")

        # Episode should terminate or truncate eventually
        self.assertTrue(
            terminated_dict[agent_id] or truncated_dict[agent_id],
            f"{env_id}: Episode did not terminate after {max_steps} steps",
        )

        print(f"[{env_id}] Episode finished in {step_count} steps")
        print(
            f"[{env_id}] Terminated: {terminated_dict[agent_id]}, "
            f"Truncated: {truncated_dict[agent_id]}"
        )

        # Test 6: Multiple resets work correctly
        print(f"[{env_id}] Testing multiple resets...")
        for i in range(3):
            obs_dict_reset, info_dict_reset = env.reset(seed=test_seed + i)

            self.assertIn(agent_id, obs_dict_reset)
            obs_reset = obs_dict_reset[agent_id]

            self.assertIsNotNone(obs_reset.image)
            self.assertIsNotNone(obs_reset.text)
            self.assertGreater(len(obs_reset.text), 0)

            obs_reset.image.save(output_dir / f"reset_{i + 1}.png")
            print(f"  ✓ Reset {i + 1}: Observation valid")

        env.close()
        print(f"✅ {env_id}: All tests passed")


def _make_test_method(env_id: str, env_name: str):
    """Factory function to dynamically create test methods.

    Args:
        env_id: Environment ID
        env_name: Environment name for test method naming

    Returns:
        Test method function
    """

    def test_method(self):
        self._test_env(env_id, env_name)

    test_method.__name__ = f"test_{env_name}"
    test_method.__doc__ = f"Test {env_id} environment."
    return test_method


# Dynamically generate test methods for all MiniWoB environments
for _env_id, _env_name in MINIWOB_ENVS.items():
    _test_method = _make_test_method(_env_id, _env_name)
    setattr(TestMiniWoBEnvironments, _test_method.__name__, _test_method)


if __name__ == "__main__":
    unittest.main()
