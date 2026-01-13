"""Procgen environments integration for gym-v."""

from __future__ import annotations

from textwrap import dedent
from typing import Any, SupportsFloat

import gym as legacy_gym
import numpy as np
from PIL import Image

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
    10: ["a", "button a", "jump", "action a"],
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


class LegacyProcgenAdapter:
    """Adapter to convert legacy gym interface to gymnasium interface for Procgen.

    This adapter handles the differences between the old gym API (used by procgen)
    and the new gymnasium API used by gym-v.
    """

    def __init__(self, legacy_env: legacy_gym.Env):
        self._env = legacy_env

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        # Note: Procgen environments typically use start_level/num_levels for seeding
        # rather than a direct seed() call. We accept the seed parameter to maintain
        # API compatibility but rely on the environment's internal mechanism.
        obs = self._env.reset()
        return obs, {}

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, done, info = self._env.step(action)
        return obs, reward, done, False, info

    def render(self, mode: str = "rgb_array") -> Any:
        try:
            return self._env.render(mode=mode)
        except TypeError:
            return self._env.render()

    def close(self):
        self._env.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


class ProcgenEnv(Env):
    """Base class for Procgen environments wrapper.

    This class provides a unified interface for all Procgen games, handling
    rendering, action parsing, and observation construction.
    """

    def __init__(
        self,
        env_name: str,
        start_level: int = 0,
        num_levels: int = 0,
        distribution_mode: str = "hard",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._env_name = env_name
        self._start_level = start_level
        self._num_levels = num_levels
        self._distribution_mode = distribution_mode

        # Initialize via legacy gym and wrap with custom adapter
        env_id = f"procgen:procgen-{env_name}-v0"
        procgen_kwargs = {
            "start_level": start_level,
            "num_levels": num_levels,
            "distribution_mode": distribution_mode,
            "render_mode": "rgb_array",
        }

        raw_env = legacy_gym.make(env_id, **procgen_kwargs)
        self._env = LegacyProcgenAdapter(raw_env)
        self._action_space_desc = self._get_action_space_description()

    @property
    def description(self) -> str:
        base_desc = ENV_DESCRIPTIONS.get(
            self._env_name, f"A procgen environment: {self._env_name}."
        )
        return dedent(f"""
            {base_desc}

            {self._action_space_desc}
        """).strip()

    def _get_action_space_description(self) -> str:
        return dedent("""
            Available actions (output the action name only):
            - Movement: left, right, up, down
            - Diagonal movement: left up, left down, right up, right down
            - Wait/Stop: wait, noop
            - Button actions:
              - a (often jump)
              - d (often fire/action)
              - w, s, q, e (game-specific actions)

            Output format: Return only the action name (e.g., 'right', 'a', 'left up')
        """).strip()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed, options=options)

        obs, info = self._env.reset(seed=seed, options=options)

        logger.info(f"Reset Procgen {self._env_name} (Level {self._start_level}).")

        obs = Observation(
            image=self.render(),
            text=f"Playing {self._env_name}. Level {self._start_level}",
        )
        return obs, info

    def inner_step(
        self, action: str
    ) -> tuple[Observation, SupportsFloat, bool, bool, dict[str, Any]]:
        action_id = self._parse_action(action)

        _, reward, terminated, truncated, info = self._env.step(action_id)

        obs = Observation(
            image=self.render(),
            text=f"Playing {self._env_name}. Level {self._start_level}",
        )
        return obs, reward, terminated, truncated, info

    def render(self) -> Image.Image:
        """直接返回底层环境的高清渲染图。"""
        img_array = self._env.render()

        if isinstance(img_array, np.ndarray):
            return Image.fromarray(img_array)

        raise RuntimeError(f"Procgen环境 {self._env_name} 未能返回有效的图像数组。")

    def close(self):
        if hasattr(self, "_env"):
            self._env.close()
        super().close()

    def _parse_action(self, action: str) -> int:
        clean_action = action.lower().strip()
        if clean_action in STRING_TO_ACTION_ID:
            return STRING_TO_ACTION_ID[clean_action]

        logger.warning(f"Unknown action: {action}. Defaulting to NOOP.")
        return 4  # NOOP


# Define specific classes for each game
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
