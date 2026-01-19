"""Multi-goal intersection environment using MetaDrive."""

from __future__ import annotations

from textwrap import dedent
from typing import Any

from metadrive.envs.multigoal_intersection import MultiGoalIntersectionEnv
import numpy as np
from PIL import Image

from gym_v import Env, Observation, get_logger

logger = get_logger()


class MetaDriveMultiGoalIntersectionEnv(Env):
    """Multi-goal intersection environment using MetaDrive.

    The agent navigates through an intersection with multiple possible goals
    (u-turn, right turn, go straight, left turn). A goal is randomly selected
    at the start of each episode.

    Args:
        traffic_density: Density of traffic vehicles (0.0 to 1.0)
        num_players: Number of players (currently only supports 1)
    """

    def __init__(
        self,
        traffic_density: float = 0.0,
        num_players: int = 1,
        max_episode_steps: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._traffic_density = traffic_density
        self.num_players = num_players
        self._agent_ids = {f"agent_{i}" for i in range(num_players)}

        if max_episode_steps is None:
            max_episode_steps = 1000
        self._max_episode_steps = max_episode_steps

        self._metadrive_env = MultiGoalIntersectionEnv(
            dict(
                traffic_density=traffic_density,
                use_render=False,
                horizon=max_episode_steps,
                start_seed=0,
                num_scenarios=1000,
            )
        )

        self._action_map = {
            "forward": np.array([0.0, 1.0]),
            "left": np.array([-0.5, 0.5]),
            "right": np.array([0.5, 0.5]),
            "brake": np.array([0.0, -1.0]),
            "sharp_left": np.array([-1.0, 0.3]),
            "sharp_right": np.array([1.0, 0.3]),
        }

        self._current_goal = None

    @property
    def description(self) -> str:
        return dedent("""
            You are controlling a vehicle at an intersection with multiple possible goals.
            Your goal for this episode will be randomly assigned (u-turn, right turn, go straight, or left turn).
            Navigate to your assigned destination while avoiding collisions and staying on the road.

            Available actions: forward, left, right, brake, sharp_left, sharp_right

            Output format: Simply output the action name.
            Examples:
            forward
            left
            right
            brake
        """).strip()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Observation], dict[str, Any]]:
        super().reset(seed=seed)

        metadrive_seed = 0 if seed is None else seed % 1000

        obs_array, info = self._metadrive_env.reset(seed=metadrive_seed)

        self._current_goal = info.get("current_goal", "unknown")

        logger.info(
            f"Reset MetaDrive MultiGoal Intersection environment. Goal: {self._current_goal}"
        )

        obs = Observation(image=self.render(), text=self._get_observation_text())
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

        if action_str not in self._action_map:
            raise ValueError(
                f"Invalid action '{action_str}'. Valid actions: {list(self._action_map.keys())}"
            )

        action_array = self._action_map[action_str]
        obs_array, reward, terminated, truncated, info = self._metadrive_env.step(
            action_array
        )

        obs = Observation(image=self.render(), text=self._get_observation_text())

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

    def render(self) -> Image.Image | None:
        img_array = self._metadrive_env.render(mode="top_down", film_size=(800, 800))
        if img_array is not None:
            return Image.fromarray(img_array.astype(np.uint8))
        return None

    def _get_observation_text(self) -> str:
        vehicle = self._metadrive_env.agent
        speed = vehicle.speed_km_h if hasattr(vehicle, "speed_km_h") else 0.0
        steering = vehicle.steering if hasattr(vehicle, "steering") else 0.0

        text = f"Goal: {self._current_goal} | Speed: {speed:.1f} km/h | Steering: {steering:.2f}"

        # Check status
        if hasattr(vehicle, "arrive_destination") and vehicle.arrive_destination:
            text += " | Status: Goal reached!"
        elif hasattr(vehicle, "crash_vehicle") and vehicle.crash_vehicle:
            text += " | Status: Crashed!"
        elif hasattr(vehicle, "out_of_road") and vehicle.out_of_road:
            text += " | Status: Off road!"
        else:
            text += " | Status: Driving"

        return text

    def close(self):
        self._metadrive_env.close()
