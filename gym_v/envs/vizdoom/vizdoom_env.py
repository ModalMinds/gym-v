"""ViZDoom environment wrapper for gym-v."""

from __future__ import annotations

import os
from textwrap import dedent
from typing import Any

from PIL import Image

from gym_v import Env, Observation, get_logger

logger = get_logger()


class ViZDoomGymVEnv(Env):
    """Wrapper for ViZDoom environments.

    This adapter wraps ViZDoom's DoomGame to provide a gym_v.Env interface.
    It converts string-based actions (e.g., "MOVE_LEFT", "ATTACK", "MOVE_LEFT+ATTACK")
    into button masks and converts numpy image observations to PIL Images.

    Args:
        scenario: Scenario config file name (e.g., "basic.cfg")
        frame_skip: Number of frames to skip per action (default: 1)
        num_players: Number of agents (default: 1)
        **kwargs: Additional arguments passed to parent class

    Example:
        >>> env = ViZDoomGymVEnv(scenario="basic.cfg")
        >>> obs, info = env.reset()
        >>> obs, reward, terminated, truncated, info = env.step({"agent_0": "ATTACK"})
    """

    def __init__(
        self,
        scenario: str,
        frame_skip: int = 1,
        num_players: int = 1,
        **kwargs,
    ):
        super().__init__(**kwargs)

        import vizdoom.vizdoom as vzd

        self._vzd = vzd
        self._scenario = scenario
        self._frame_skip = frame_skip
        self.num_players = num_players
        self._agent_ids = {f"agent_{i}" for i in range(num_players)}

        # Find the scenarios path from vizdoom package
        import vizdoom

        scenarios_path = os.path.join(os.path.dirname(vizdoom.__file__), "scenarios")
        config_path = os.path.join(scenarios_path, scenario)

        # Initialize the DoomGame
        self._game = vzd.DoomGame()
        self._game.load_config(config_path)
        self._game.set_window_visible(False)
        self._game.set_screen_format(vzd.ScreenFormat.RGB24)
        self._game.set_audio_buffer_enabled(False)
        self._game.init()

        # Get available buttons configuration
        self._available_buttons = self._game.get_available_buttons()
        self._button_names = [str(b).split(".")[-1] for b in self._available_buttons]
        self._num_buttons = len(self._available_buttons)

        # Build button name to index mapping
        self._button_to_idx: dict[str, int] = {}
        for idx, button_name in enumerate(self._button_names):
            self._button_to_idx[button_name.upper()] = idx

        # Get available game variables
        self._game_variables = self._game.get_available_game_variables()
        self._game_variable_names = [
            str(v).split(".")[-1] for v in self._game_variables
        ]

        logger.info(f"Initialized ViZDoomGymVEnv for scenario: {scenario}")
        logger.info(f"Available buttons: {self._button_names}")
        logger.info(f"Game variables: {self._game_variable_names}")

    @property
    def description(self) -> str:
        return dedent(f"""
            This is a ViZDoom game environment: {self._scenario}.

            Available buttons: {self._button_names}
            Game variables: {self._game_variable_names}

            ## Output Format
            You must output ONLY the action string, nothing else. No explanation, no reasoning, just the action.

            ## Valid Actions
            - Single button: {", ".join(self._button_names)}
            - Combined buttons: Use "+" to press multiple buttons simultaneously
            - No action: NOOP

            ## Examples
            - Move left: MOVE_LEFT
            - Move right and attack: MOVE_RIGHT+ATTACK
            - Turn left while moving forward: TURN_LEFT+MOVE_FORWARD
            - Attack: ATTACK
            - No action: NOOP

            ## Your Response
            Output only one action per step. Example valid responses:
            MOVE_LEFT
            ATTACK
            MOVE_FORWARD+ATTACK
            NOOP
        """).strip()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Observation], dict[str, Any]]:
        super().reset(seed=seed)

        # Set seed if provided
        if seed is not None:
            self._game.set_seed(seed)

        # Start new episode
        self._game.new_episode()

        # Get initial state
        state = self._game.get_state()

        # Create observation
        image = self._get_image(state)
        text = self._get_observation_text(state)

        obs = Observation(image=image, text=text)
        info: dict[str, Any] = self._get_info(state)

        logger.info(f"Reset ViZDoom {self._scenario} environment.")

        return {agent_id: obs for agent_id in self._agent_ids}, {
            agent_id: info for agent_id in self._agent_ids
        }

    def inner_step(
        self, action: dict[str, str]
    ) -> tuple[
        dict[str, Observation],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, Any],
    ]:
        agent_id = next(iter(self._agent_ids))
        action_str = action[agent_id]

        # Convert string action to button list
        action_list = self._action_to_list(action_str)

        # Execute action
        reward = self._game.make_action(action_list, self._frame_skip)
        terminated = self._game.is_episode_finished()
        truncated = False

        # Get state (may be None if episode finished)
        state = self._game.get_state() if not terminated else None

        # Create observation
        image = self._get_image(state)
        text = self._get_observation_text(state)

        obs = Observation(image=image, text=text)
        info = self._get_info(state)
        info["action_parsed"] = self._get_action_meaning(action_str)

        return (
            {agent_id: obs for agent_id in self._agent_ids},
            {agent_id: float(reward) for agent_id in self._agent_ids},
            {
                **{agent_id: terminated for agent_id in self._agent_ids},
                "__all__": terminated,
            },
            {
                **{agent_id: truncated for agent_id in self._agent_ids},
                "__all__": truncated,
            },
            {agent_id: info for agent_id in self._agent_ids},
        )

    def render(self) -> Image.Image | list[Image.Image] | None:
        """Render the current frame as a PIL Image."""
        state = self._game.get_state()
        return self._get_image(state)

    def close(self):
        """Close the environment and release resources."""
        if hasattr(self, "_game") and self._game is not None:
            self._game.close()

    def _get_image(self, state) -> Image.Image:
        """Extract screen buffer as PIL Image."""
        if state is not None and state.screen_buffer is not None:
            return Image.fromarray(state.screen_buffer)
        else:
            # Return a blank image if no state
            height = self._game.get_screen_height()
            width = self._game.get_screen_width()
            return Image.new("RGB", (width, height), (0, 0, 0))

    def _action_to_list(self, action_str: str) -> list[float]:
        """Convert a string action to a button list.

        Supports:
        - Single buttons: "MOVE_LEFT", "ATTACK"
        - Combined buttons: "MOVE_LEFT+ATTACK", "MOVE_FORWARD+TURN_LEFT"
        - NOOP/NONE: No buttons pressed

        Args:
            action_str: String representation of the action

        Returns:
            List of button values (0.0 or 1.0)
        """
        action_list = [0.0] * self._num_buttons

        # Normalize action string
        action_upper = action_str.upper().strip()

        # Handle NOOP/NONE
        if action_upper in ("NOOP", "NONE", ""):
            return action_list

        # Split by "+" for combined actions
        buttons = [b.strip() for b in action_upper.split("+")]

        for button in buttons:
            if button in self._button_to_idx:
                idx = self._button_to_idx[button]
                action_list[idx] = 1.0
            else:
                logger.warning(
                    f"Unknown button '{button}'. Available: {list(self._button_to_idx.keys())}"
                )

        return action_list

    def _get_action_meaning(self, action_str: str) -> list[str]:
        """Get a list of button names being pressed."""
        action_upper = action_str.upper().strip()
        if action_upper in ("NOOP", "NONE", ""):
            return []
        return [
            b.strip()
            for b in action_upper.split("+")
            if b.strip() in self._button_to_idx
        ]

    def _get_observation_text(self, state) -> str | None:
        """Generate text description from game state.

        Args:
            state: ViZDoom game state

        Returns:
            Text description of current game state
        """
        if state is None:
            return "Episode finished."

        parts = [f"Scenario: {self._scenario}"]

        # Add game variables
        if state.game_variables is not None and len(state.game_variables) > 0:
            for name, value in zip(
                self._game_variable_names, state.game_variables, strict=False
            ):
                parts.append(f"{name}: {int(value)}")

        return " | ".join(parts) if parts else None

    def _get_info(self, state) -> dict[str, Any]:
        """Get info dictionary from game state."""
        info: dict[str, Any] = {}

        if state is not None and state.game_variables is not None:
            for name, value in zip(
                self._game_variable_names, state.game_variables, strict=False
            ):
                info[name.lower()] = int(value)

        return info
