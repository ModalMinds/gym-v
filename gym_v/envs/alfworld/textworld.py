"""TextWorld environment from Alfred"""

from __future__ import annotations

import os
import random
from textwrap import dedent
from typing import Any

from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
from PIL import Image
import yaml

from gym_v import Env, Observation, get_logger

logger = get_logger()


class AlfredTextWorldEnv(Env):
    """TextWorld environment from Alfred for household task completion.

    ALFWorld is a benchmark for learning a mapping from natural language
    instructions to sequences of actions for household tasks. The environment
    simulates an embodied agent in a household setting that needs to complete
    tasks like picking up objects, opening containers, and placing items.

    Args:
        data_path: Path to ALFWorld data directory (default: ~/.cache/alfworld)
        config_path: Path to ALFWorld config file
        split: Dataset split to use (train, eval_in_distribution, eval_out_of_distribution)
        game_index: Index of the game to use from the split (None for random)
    """

    def __init__(
        self,
        data_path: str | None = None,
        config_path: str | None = None,
        split: str = "eval_out_of_distribution",
        **kwargs,
    ):
        super().__init__(**kwargs)
        # Set up data path
        if data_path is None:
            data_path = os.path.expanduser("~/.cache/alfworld")
        os.environ["ALFWORLD_DATA"] = data_path
        self._data_path = data_path

        self.dummy_image = Image.new("RGB", (1, 1), (255, 255, 255))
        # Load config

        if config_path is None or not os.path.exists(config_path):
            raise ValueError(
                "Config folder not found. Please provide a valid config_path. "
            )

        with open(config_path) as reader:
            self._config = yaml.safe_load(reader)

        # Initialize environment
        self._alf_wrapper = AlfredTWEnv(self._config, train_eval=split)
        self._all_game_files = self._alf_wrapper.game_files.copy()

    @property
    def description(self) -> str:
        # TODO: fix description to match changing action space
        return dedent(
            """
            You are an embodied agent in a household environment. Your goal is to complete
            tasks by interacting with objects in the environment.

            Available actions include:
            - Navigation: go to <location>, look, inventory
            - Object manipulation: take <object> from <location>, put <object> in/on <location>
            - Container operations: open <container>, close <container>
            - Other: use <object>, clean <object> with <object>, heat <object> with <object>,
                     cool <object> with <object>, toggle <object>

            You receive observations describing your current location, visible objects, and
            the state of the environment. Use these observations to plan and execute actions
            to complete the given task.

            The task description will be provided at the start of each episode.
        """
        ).strip()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        # Set seed or random choose to choose one env from split envs
        if seed:
            rng = random.Random(seed)
            selected_game_file = rng.choice(self._all_game_files)
        else:
            selected_game_file = random.choice(self._all_game_files)
        self._alf_wrapper.game_files = [selected_game_file]
        self._env_init = self._alf_wrapper.init_env(batch_size=1)

        # Reset environment
        ob, info = self._env_init.reset()
        # Fix observation text
        ob_text = "\n".join(ob[0].split("\n\n")[1:])
        ob_text = (
            ob_text.split(". ", 1)[-1] if "You arrive at loc " in ob_text else ob_text
        )
        self._available_actions = info.get("admissible_commands", [[]])[0]
        self._task_type = "/".join(info["extra.gamefile"][0].split("/")[-3:-1])
        self._current_observation_text = ob_text

        logger.info("Reset ALFWorld environment")

        obs = Observation(image=self.render(), text=ob_text)
        info = {
            "task_type": self._task_type,
            "available_actions": self._available_actions,
        }

        return obs, info

    def render(self) -> Image.Image:
        # return dummy image to match api
        return self.dummy_image

    def inner_step(
        self, action: str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self._env_init is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        ob, _, done, info = self._env_init.step([action])
        # Fix observation text
        ob_text = ob[0].split(". ", 1)[-1] if "You arrive at loc " in ob[0] else ob[0]
        reward = float(info["won"][0])
        done = done[0]
        self._available_actions = info.get("admissible_commands", [[]])[0]
        self._current_observation_text = ob_text

        terminated = done and reward > 0
        truncated = done and reward == 0

        info_dict = {
            "available_actions": self._available_actions,
            "task_type": self._task_type,
            "won": reward > 0,
        }

        obs = Observation(image=self.render(), text=ob_text)

        return obs, reward, terminated, truncated, info_dict

    def close(self):
        """Clean up environment resources."""
        if self._env_init is not None:
            try:
                self._env_init.close()
            except Exception as e:
                logger.warning(f"Error closing environment: {e}")
            self._env_init = None
