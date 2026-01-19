"""Safe driving environment using MetaDrive with safety-focused rewards."""

from __future__ import annotations

from textwrap import dedent
from typing import Any

from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv
import numpy as np
from PIL import Image

from gym_v import Env, Observation, get_logger

logger = get_logger()


class MetaDriveSafeEnv(Env):
    """Safe driving environment using MetaDrive.

    This environment emphasizes safe driving behaviors with cost tracking
    and configurable accident probability.

    Args:
        map_config: Map configuration (number of blocks or map ID)
        traffic_density: Density of traffic vehicles (0.0 to 1.0)
        accident_prob: Probability of accidents occurring (0.0 to 1.0)
        num_players: Number of players (currently only supports 1)
    """

    def __init__(
        self,
        map_config: int = 3,
        traffic_density: float = 0.05,
        accident_prob: float = 0.8,
        num_players: int = 1,
        max_episode_steps: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._map_config = map_config
        self._traffic_density = traffic_density
        self._accident_prob = accident_prob
        self.num_players = num_players
        self._agent_ids = {f"agent_{i}" for i in range(num_players)}

        if max_episode_steps is None:
            max_episode_steps = 1000
        self._max_episode_steps = max_episode_steps

        self._metadrive_env = SafeMetaDriveEnv(
            dict(
                map=map_config,
                traffic_density=traffic_density,
                accident_prob=accident_prob,
                use_render=False,
                image_observation=False,
                horizon=max_episode_steps,
                start_seed=0,
                num_scenarios=100,
                crash_vehicle_done=False,
                crash_object_done=False,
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

    @property
    def description(self) -> str:
        return dedent("""
            You are controlling a vehicle in a driving simulator with a focus on safe driving.
            Your goal is to navigate to the destination while avoiding collisions, staying on the road,
            and minimizing safety costs.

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

        metadrive_seed = 0 if seed is None else seed % 100

        self._metadrive_env.reset(seed=metadrive_seed)

        logger.info("Reset MetaDrive Safe environment.")

        obs = Observation(image=self.render(), text=self._get_observation_text())
        info = {}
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
        obs_dict, reward, terminated, truncated, info = self._metadrive_env.step(
            action_array
        )

        obs = Observation(image=self.render(), text=self._get_observation_text(info))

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

    def _get_observation_text(self, info: dict[str, Any] | None = None) -> str:
        vehicle = self._metadrive_env.agent
        speed = vehicle.speed_km_h if hasattr(vehicle, "speed_km_h") else 0.0
        steering = vehicle.steering if hasattr(vehicle, "steering") else 0.0

        text = f"Speed: {speed:.1f} km/h | Steering: {steering:.2f}"

        # Add safety cost information
        if info and "total_cost" in info:
            text += f" | Total Cost: {info['total_cost']:.1f}"

        # Check status
        if hasattr(vehicle, "arrive_destination") and vehicle.arrive_destination:
            text += " | Status: Goal reached!"
        elif hasattr(vehicle, "crash_vehicle") and vehicle.crash_vehicle:
            text += " | Status: Crashed into vehicle!"
        elif hasattr(vehicle, "crash_object") and vehicle.crash_object:
            text += " | Status: Crashed into object!"
        elif hasattr(vehicle, "out_of_road") and vehicle.out_of_road:
            text += " | Status: Off road!"
        else:
            text += " | Status: Driving"

        return text

    def close(self):
        self._metadrive_env.close()
