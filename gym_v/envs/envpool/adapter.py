"""EnvPool adapter for gym-v."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    import envpool
except ImportError:
    envpool = None

from gym_v import Env, Observation, get_logger

logger = get_logger()


class EnvPoolAdapter(Env):
    """Adapter for EnvPool environments.

    Args:
        task_id: The EnvPool task ID (e.g., "Pong-v5", "CartPole-v5")
        max_episode_steps: Maximum steps per episode
        **kwargs: Additional arguments passed to envpool.make
    """

    def __init__(
        self,
        task_id: str,
        max_episode_steps: int | None = None,
        **kwargs,
    ):
        if envpool is None:
            raise ImportError(
                "EnvPool is not installed. Please install it with `pip install envpool`."
            )

        super().__init__(max_episode_steps=max_episode_steps)
        self.task_id = task_id
        self._agent_ids = {"agent_0"}

        # Ensure we use gymnasium interface and single environment
        if "env_type" not in kwargs:
            kwargs["env_type"] = "gymnasium"
        if "num_envs" not in kwargs:
            kwargs["num_envs"] = 1

        # Initialize envpool environment
        self._env = envpool.make(task_id, **kwargs)
        self._action_space = self._env.action_space

    @property
    def description(self) -> str:
        return f"EnvPool environment: {self.task_id}"

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Observation], dict[str, Any]]:
        super().reset(seed=seed)

        # envpool.reset() returns (obs, info)
        # We need to handle the batch dimension (since num_envs=1)
        obs, info = self._env.reset(seed=seed)

        obs = self._unbatch(obs)
        info = self._unbatch_info(info)

        observation = self._convert_observation(obs)

        return {agent_id: observation for agent_id in self._agent_ids}, {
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
        action_str = action.get(agent_id, "")

        # Parse action
        act = self._parse_action(action_str)

        # Step the environment
        obs, reward, terminated, truncated, info = self._env.step(act)

        # Unbatch results
        obs = self._unbatch(obs)
        reward = float(self._unbatch(reward))
        terminated = bool(self._unbatch(terminated))
        truncated = bool(self._unbatch(truncated))
        info = self._unbatch_info(info)

        observation = self._convert_observation(obs)

        return (
            {agent_id: observation for agent_id in self._agent_ids},
            {agent_id: reward for agent_id in self._agent_ids},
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

    def _parse_action(self, action_str: str) -> np.ndarray:
        """Parse string action to numpy array expected by envpool."""
        # Check if discrete or continuous based on action space
        # Note: envpool action space is usually gymnasium space

        try:
            if hasattr(self._action_space, "n"):  # Discrete
                val = int(action_str)
                # Envpool expects batch of actions
                return np.array([val], dtype=np.int32)
            else:  # Box/Continuous
                # Assume comma separated float string
                vals = [float(x) for x in action_str.split(",")]
                return np.array([vals], dtype=np.float32)
        except ValueError as e:
            logger.error(f"Failed to parse action '{action_str}': {e}")
            raise ValueError(f"Invalid action format: {action_str}") from e

    def _unbatch(self, x: Any) -> Any:
        """Remove batch dimension if present."""
        if hasattr(x, "shape") and x.shape[0] == 1:
            return x[0]
        return x

    def _unbatch_info(self, info: dict[str, Any]) -> dict[str, Any]:
        """Remove batch dimension from info dict values."""
        new_info = {}
        for k, v in info.items():
            new_info[k] = self._unbatch(v)
        return new_info

    def _convert_observation(self, obs: np.ndarray) -> Observation:
        """Convert envpool observation (numpy) to gym-v Observation."""
        # For pixel-based environments (Atari, ViZDoom, ProcGen, etc.)
        # Usually they return (C, H, W) or (H, W, C)

        # Helper to convert array to Image
        def array_to_image(arr: np.ndarray) -> Image.Image:
            if arr.dtype != np.uint8:
                if np.issubdtype(arr.dtype, np.floating):
                    arr = (arr * 255).clip(0, 255).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8)

            # Handle shapes
            if arr.ndim == 2:
                # (H, W) -> L
                return Image.fromarray(arr, mode="L")
            elif arr.ndim == 3:
                c, h, w = arr.shape
                # If C is 1, 3, or 4 and H, W > C, assume (C, H, W) -> transpose to (H, W, C)
                # This is common in RL envs (channel first)
                if c in [1, 3, 4] and h > c and w > c:
                    arr = np.transpose(arr, (1, 2, 0))

                # Check channels at last dim
                if arr.shape[-1] == 1:
                    return Image.fromarray(arr[..., 0], mode="L")
                elif arr.shape[-1] == 3:
                    return Image.fromarray(arr, mode="RGB")
                elif arr.shape[-1] == 4:
                    # Stacked frames or RGBA. For visualization, usually taking the last 3 (RGB) or last 1 (BW) is best if stacked.
                    # Or it could be RGBA.
                    # Heuristic: if it looks like stacked grayscale (e.g. Atari), take last frame.
                    # If it looks like RGBA (not common in RL, usually RGB), keep as is?
                    # Let's assume stacked frames for safety if C=4 is common in Atari.
                    # Actually, Atari FrameStack(4) is common.
                    return Image.fromarray(arr[..., -1], mode="L")
                else:
                    # Weird shape, maybe take first 3 channels?
                    return Image.fromarray(arr[..., :3], mode="RGB")

            raise ValueError(f"Unsupported image shape: {arr.shape}")

        if obs.ndim >= 2:
            try:
                image = array_to_image(obs)
                return Observation(
                    image=image,
                    text=f"Image shape: {obs.shape}",
                    metadata={"raw_shape": obs.shape},
                )
            except Exception:
                # Fallthrough if conversion fails (e.g. huge dimensions or weird format)
                pass

        # Fallback for 1D vector or failed image conversion
        # Create a visualization of the vector instead of black image
        vector_len = obs.shape[0] if obs.ndim == 1 else np.prod(obs.shape)
        width = max(200, vector_len * 20)
        height = 100
        image = Image.new("RGB", (width, height), color=(255, 255, 255))
        draw = ImageDraw.Draw(image)

        # Draw bars for vector values
        # Normalize roughly -1 to 1 for display if possible, or just raw
        if obs.ndim == 1:
            bar_width = width / vector_len
            min_val = np.min(obs)
            max_val = np.max(obs)
            range_val = max(0.1, max_val - min_val)

            for i, val in enumerate(obs):
                # Normalize to 0-1
                norm_val = (val - min_val) / range_val
                bar_height = norm_val * (height - 20)

                x0 = i * bar_width + 2
                y0 = height - 10 - bar_height
                x1 = (i + 1) * bar_width - 2
                y1 = height - 10

                # Color based on value
                color = (int(255 * (1 - norm_val)), int(255 * norm_val), 128)
                draw.rectangle([x0, y0, x1, y1], fill=color)

                # Draw value text if few enough items
                if vector_len < 10:
                    draw.text((x0, y1 - 10), f"{val:.2f}", fill=(0, 0, 0))
        else:
            draw.text((10, 40), f"Vector shape: {obs.shape}", fill=(0, 0, 0))

        # Convert array to string representation
        text_desc = np.array2string(
            obs, precision=4, separator=",", suppress_small=True
        )

        return Observation(
            image=image, text=text_desc, metadata={"raw_shape": obs.shape}
        )

    def close(self):
        # envpool doesn't always have close, but good to try
        if hasattr(self._env, "close"):
            self._env.close()
