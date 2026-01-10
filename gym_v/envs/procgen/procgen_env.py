"""Procgen environments integration for gym-v."""

from __future__ import annotations

from typing import Any, SupportsFloat

import gym
import numpy as np
from PIL import Image

try:
    import procgen  # noqa: F401
except ImportError as err:
    raise ImportError(
        "The procgen package is required. Please install it with `pip install procgen`."
    ) from err

from gym_v import Env, Observation, get_logger

logger = get_logger()

# Environment descriptions based on procgen documentation
ENV_DESCRIPTIONS = {
    "bigfish": "The player starts as a small fish and becomes bigger by eating other fish. The player may only eat fish smaller than itself, as determined solely by width. If the player comes in contact with a larger fish, the player is eaten and the episode ends.",
    "bossfight": "The player controls a small starship and must destroy a much bigger boss starship. The boss randomly selects from a set of possible attacks when engaging the player. The player must dodge the incoming projectiles or be destroyed.",
    "caveflyer": "The player must navigate a network of caves to reach the exit. Player movement mimics the Atari game 'Asteroids': the ship can rotate and travel forward or backward along the current axis.",
    "chaser": "Inspired by the Atari game 'MsPacman'. The player must collect all the green orbs. 3 large stars spawn that will make enemies vulnerable for a short time when collected.",
    "climber": "A simple platformer. The player must climb a sequence of platforms, collecting stars along the way. Lethal flying monsters are scattered throughout the level.",
    "coinrun": "A simple platformer. The goal is to collect the coin at the far right of the level. The agent must dodge stationary saw obstacles, enemies that pace back and forth, and chasms.",
    "dodgeball": "Loosely inspired by the Atari game 'Berzerk'. The player spawns in a room with a random configuration of walls and enemies. The player must hit enemies with balls while avoiding being hit.",
    "fruitbot": "A scrolling game where the player controls a robot that must navigate between gaps in walls and collect fruit along the way. Avoid non-fruit objects.",
    "heist": "The player must steal the gem hidden behind a network of locks. Each lock comes in one of three colors, and keys are scattered throughout the level.",
    "jumper": "A platformer with an open world layout. The player, a bunny, must navigate through the world to find the carrot. Capable of double jumping.",
    "leaper": "Inspired by the classic game 'Frogger'. The player must cross several lanes to reach the finish line, avoiding cars and hopping on logs.",
    "maze": "The player, a mouse, must navigate a maze to find the sole piece of cheese. Mazes are generated using Kruskal's algorithm.",
    "miner": "Inspired by 'BoulderDash'. The player, a robot, digs through dirt to collect diamonds while avoiding falling boulders.",
    "ninja": "A simple platformer. The player, a ninja, must jump across narrow ledges while avoiding bomb obstacles. Can toss throwing stars.",
    "plunder": "The player must destroy enemy pirate ships by firing cannonballs from its own ship. Time penalty for hitting friendly ships.",
    "starpilot": "A simple side scrolling shooter game. Enemies fire projectiles that directly target the player. Fast and slow enemies, turrets, and clouds.",
}

# Action mapping based on procgen.env.BaseProcgenEnv.get_combos
# 0: ("LEFT", "DOWN")
# 1: ("LEFT",)
# 2: ("LEFT", "UP")
# 3: ("DOWN",)
# 4: () -> NOOP
# 5: ("UP",)
# 6: ("RIGHT", "DOWN")
# 7: ("RIGHT",)
# 8: ("RIGHT", "UP")
# 9: ("D",)
# 10: ("A",)
# 11: ("W",)
# 12: ("S",)
# 13: ("Q",)
# 14: ("E",)

ACTION_COMBO_MAPPING = {
    0: ["left down", "down left"],
    1: ["left"],
    2: ["left up", "up left"],
    3: ["down"],
    4: ["noop", "wait", "do nothing", "stop"],
    5: ["up"],
    6: ["right down", "down right"],
    7: ["right"],
    8: ["right up", "up right"],
    9: ["d", "button d", "fire", "action d"],
    10: ["a", "button a", "jump", "action a"],  # 'jump' is often 'A' in these games
    11: ["w", "button w", "action w"],
    12: ["s", "button s", "action s"],
    13: ["q", "button q", "action q"],
    14: ["e", "button e", "action e"],
}

# Reverse mapping for easy lookup
STRING_TO_ACTION_ID = {}
for aid, phrases in ACTION_COMBO_MAPPING.items():
    for phrase in phrases:
        STRING_TO_ACTION_ID[phrase] = aid


class ProcgenEnv(Env):
    """Base class for Procgen environments wrapper."""

    def __init__(
        self,
        env_name: str,
        start_level: int = 0,
        num_levels: int = 0,
        distribution_mode: str = "hard",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.env_name = env_name
        self.start_level = start_level
        self.num_levels = num_levels
        self.distribution_mode = distribution_mode

        # Initialize the procgen environment via gym
        # We assume procgen registers envs as 'procgen:procgen-ENV_NAME-v0'
        env_id = f"procgen:procgen-{env_name}-v0"

        # Procgen kwargs
        procgen_kwargs = {
            "start_level": start_level,
            "num_levels": num_levels,
            "distribution_mode": distribution_mode,
            "render_mode": "rgb_array",
        }
        # Add any other kwargs that might be relevant for procgen

        self._env = gym.make(env_id, **procgen_kwargs)
        self._last_obs = None
        self._action_space_desc = self._get_action_space_description()

    @property
    def description(self) -> str:
        base_desc = ENV_DESCRIPTIONS.get(
            self.env_name, f"A procgen environment: {self.env_name}."
        )
        return f"{base_desc}\n\n{self._action_space_desc}"

    def _get_action_space_description(self) -> str:
        return (
            "Available actions: "
            "left, right, up, down, left up, left down, right up, right down, "
            "wait (noop), "
            "button a (often jump), button d (often fire/action), "
            "button w, button s, button q, button e."
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed, options=options)

        # Handle reset return value (Gymnasium vs Gym)
        # We try to pass seed/options, but some old envs might not accept them
        try:
            reset_result = self._env.reset(seed=seed, options=options)
        except TypeError:
            # Fallback for old gym API that doesn't accept seed/options in reset
            if seed is not None:
                self._env.seed(seed)
            reset_result = self._env.reset()

        if isinstance(reset_result, tuple) and len(reset_result) == 2:
            obs_raw, info = reset_result
        else:
            obs_raw = reset_result
            info = {}

        self._last_obs = obs_raw

        return self._process_observation(obs_raw), info

    def inner_step(
        self, action: str
    ) -> tuple[Observation, SupportsFloat, bool, bool, dict[str, Any]]:
        action_id = self._parse_action(action)

        step_result = self._env.step(action_id)

        # Procgen (via gym/gymnasium) typically returns a 4-tuple or 5-tuple.
        # However, specifically for Procgen:
        # 1. Native procgen is often wrapped by gym3 or old gym wrappers.
        # 2. But since we use `gym.make` (likely referencing the registration in procgen/gym_registration.py),
        #    it uses `ProcgenGym3Env` -> `ToGymEnv`.
        # The `gym3.ToGymEnv` adapter in older versions returned 4 values (obs, reward, done, info).
        # In newer Gymnasium versions, it might return 5.
        # We handle both to be robust against the installed gym/gymnasium version.

        if len(step_result) == 5:
            obs_raw, reward, terminated, truncated, info = step_result
        elif len(step_result) == 4:
            obs_raw, reward, done, info = step_result
            terminated = done
            truncated = False
        else:
            raise ValueError(f"Unexpected step result length: {len(step_result)}")

        self._last_obs = obs_raw

        return self._process_observation(obs_raw), reward, terminated, truncated, info

    def render(self) -> Image.Image:
        if self._last_obs is not None:
            return Image.fromarray(self._last_obs)

        # If no cached observation, try to render from the underlying environment directly.
        # This will raise an error if the environment is not ready or doesn't support render(),
        # which is preferred over returning a fallback black image.
        img_array = self._env.render()

        if isinstance(img_array, np.ndarray):
            return Image.fromarray(img_array)

        raise RuntimeError(
            "Unable to render: Environment not reset and underlying render() returned non-array."
        )

    def close(self):
        if hasattr(self, "_env"):
            self._env.close()
        super().close()

    def _parse_action(self, action: str) -> int:
        clean_action = action.lower().strip()
        if clean_action in STRING_TO_ACTION_ID:
            return STRING_TO_ACTION_ID[clean_action]

        # Fallback: try to match partial words or just log warning and NOOP
        logger.warning(f"Unknown action: {action}. Defaulting to NOOP.")
        return 4  # NOOP

    def _process_observation(self, obs_raw: np.ndarray) -> Observation:
        image = Image.fromarray(obs_raw)
        return Observation(
            image=image,
            text=f"Playing {self.env_name}. Level {self._env.unwrapped.options.get('start_level', '?') if hasattr(self._env.unwrapped, 'options') else '?'}",
        )


# Define specific classes for each game for easier registration
class BigFishEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("bigfish", **kwargs)


class BossFightEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("bossfight", **kwargs)


class CaveFlyerEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("caveflyer", **kwargs)


class ChaserEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("chaser", **kwargs)


class ClimberEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("climber", **kwargs)


class CoinRunEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("coinrun", **kwargs)


class DodgeballEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("dodgeball", **kwargs)


class FruitbotEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("fruitbot", **kwargs)


class HeistEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("heist", **kwargs)


class JumperEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("jumper", **kwargs)


class LeaperEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("leaper", **kwargs)


class MazeEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("maze", **kwargs)


class MinerEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("miner", **kwargs)


class NinjaEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("ninja", **kwargs)


class PlunderEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("plunder", **kwargs)


class StarPilotEnv(ProcgenEnv):
    def __init__(self, **kwargs):
        super().__init__("starpilot", **kwargs)
