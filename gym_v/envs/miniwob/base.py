"""Base wrapper for BrowserGym MiniWoB environments."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

import gymnasium as gym
import numpy as np
from PIL import Image

from gym_v import Env, Observation, get_logger

logger = get_logger()


class MiniWoBBase(Env):
    """Base class for MiniWoB environment wrappers.

    This wrapper adapts BrowserGym's MiniWoB environments to the gym-v interface.
    It handles:
    - Converting BrowserGym observations to gym-v Observation format
    - Converting gym-v actions to BrowserGym action strings
    - Managing episode lifecycle and rewards

    Args:
        task_name: Name of the MiniWoB task (e.g., "click-test", "login-user")
        headless: Whether to run browser in headless mode
        max_episode_steps: Maximum steps per episode
        num_players: Number of players (always 1 for MiniWoB)
        action_subsets: List of action subsets to enable (default: ["bid"])
    """

    def __init__(
        self,
        task_name: str,
        headless: bool = True,
        max_episode_steps: int | None = None,
        num_players: int = 1,
        action_subsets: list[str] | None = None,
        **kwargs,
    ):
        super().__init__(max_episode_steps=max_episode_steps, **kwargs)

        if num_players != 1:
            raise ValueError(f"MiniWoB only supports 1 player, got {num_players}")

        self._task_name = task_name
        self._headless = headless
        self.num_players = num_players
        self._agent_ids = {"agent_0"}

        # Lazy import to avoid requiring browsergym for all environments
        try:
            import browsergym.miniwob  # noqa: F401
            from browsergym.core.action.highlevel import HighLevelActionSet
        except ImportError as e:
            raise ImportError(
                "BrowserGym is required for MiniWoB environments. "
                "Install with: uv sync --extra browsergym"
            ) from e

        # Setup action mapping
        if action_subsets is None:
            action_subsets = ["bid"]  # Default to BID-based actions

        self._action_set = HighLevelActionSet(
            subsets=action_subsets,
            multiaction=True,
        )

        # Create BrowserGym environment
        self._env = gym.make(
            f"browsergym/miniwob.{task_name}",
            action_mapping=self._action_set.to_python_code,
            headless=headless,
        )

        self._current_obs = None
        logger.info(f"Created MiniWoB environment: {task_name}")

    @property
    def description(self) -> str:
        """Return description of the environment.

        Returns a description that includes:
        - The task goal
        - Available actions
        - Expected output format
        """
        action_desc = self._action_set.describe(
            with_long_description=False,
            with_examples=True,
        )

        return f"""You are controlling a web browser to complete the following task:

Goal: {self._get_current_goal()}

Available Actions:
{action_desc}

Output Format:
- Output action commands as strings
- Multiple actions can be separated by newlines
- Use BID (browser ID) from the observation to interact with elements

Examples:
click('a51')
fill('username_field', 'john')
click('submit_button')
"""

    def _get_current_goal(self) -> str:
        """Get the current task goal from observation."""
        if self._current_obs is None:
            return "Complete the task displayed on the screen."
        return self._current_obs.get("goal", "Complete the task.")

    def _convert_screenshot(self, screenshot: np.ndarray) -> Image.Image:
        """Convert numpy array screenshot to PIL Image.

        Args:
            screenshot: RGB screenshot as numpy array

        Returns:
            PIL Image object
        """
        if isinstance(screenshot, np.ndarray):
            return Image.fromarray(screenshot.astype(np.uint8))
        return screenshot

    def _create_observation(self, browsergym_obs: dict) -> Observation:
        """Convert BrowserGym observation to gym-v Observation.

        Args:
            browsergym_obs: Observation from BrowserGym

        Returns:
            gym-v Observation object
        """
        image = self._convert_screenshot(browsergym_obs["screenshot"])

        # Create text description
        text_parts = [f"Goal: {browsergym_obs['goal']}"]

        # Add last action feedback if available
        if browsergym_obs.get("last_action"):
            text_parts.append(f"Last action: {browsergym_obs['last_action']}")

        if browsergym_obs.get("last_action_error"):
            text_parts.append(f"Error: {browsergym_obs['last_action_error']}")

        text = "\n".join(text_parts)

        # Store metadata
        metadata = {
            "url": browsergym_obs.get("url", ""),
            "elapsed_time": float(browsergym_obs.get("elapsed_time", [0])[0]),
        }

        return Observation(image=image, text=text, metadata=metadata)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Observation], dict[str, Any]]:
        """Reset the environment to initial state.

        Args:
            seed: Random seed for reproducibility
            options: Additional options (unused)

        Returns:
            observations: Dictionary {agent_id: Observation}
            info: Dictionary {agent_id: dict} with additional information
        """
        super().reset(seed=seed)

        # Reset BrowserGym environment
        self._current_obs, browsergym_info = self._env.reset(seed=seed)

        logger.info(f"Reset MiniWoB task: {self._task_name}")

        # Convert to gym-v format
        obs = self._create_observation(self._current_obs)
        info = {"browsergym_info": browsergym_info}

        return {"agent_0": obs}, {"agent_0": info}

    def inner_step(
        self, action: dict[str, str]
    ) -> tuple[
        dict[str, Observation],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, Any],
    ]:
        """Execute one step in the environment.

        Args:
            action: Dictionary {agent_id: action_string}

        Returns:
            observations: Dictionary {agent_id: Observation}
            rewards: Dictionary {agent_id: float}
            terminated: Dictionary {agent_id: bool, "__all__": bool}
            truncated: Dictionary {agent_id: bool, "__all__": bool}
            info: Dictionary {agent_id: dict}
        """
        # Extract action for the single agent
        action_str = action.get("agent_0", "noop()")

        logger.debug(f"Executing action: {action_str}")

        # Execute action in BrowserGym
        (
            self._current_obs,
            reward,
            terminated,
            truncated,
            browsergym_info,
        ) = self._env.step(action_str)

        # Convert to gym-v format
        obs = self._create_observation(self._current_obs)

        # Package results
        observations = {"agent_0": obs}
        rewards = {"agent_0": float(reward)}
        terminated_dict = {"agent_0": bool(terminated), "__all__": bool(terminated)}
        truncated_dict = {"agent_0": bool(truncated), "__all__": bool(truncated)}
        info = {"agent_0": {"browsergym_info": browsergym_info}}

        return observations, rewards, terminated_dict, truncated_dict, info

    def render(self) -> Image.Image | None:
        """Render the current state.

        Returns:
            Current screenshot as PIL Image
        """
        if self._current_obs is None:
            return None
        return self._convert_screenshot(self._current_obs["screenshot"])

    def close(self):
        """Clean up resources."""
        if hasattr(self, "_env"):
            self._env.close()
        logger.info(f"Closed MiniWoB environment: {self._task_name}")
