from __future__ import annotations

import re
from typing import Any, SupportsFloat

from PIL import Image

from gym_v.core import Env, Observation, Wrapper
from gym_v.tools.persistent_python_tool import PersistentPythonTool


class ToolUseWrapper(Wrapper):
    """Enables the agent to use Python tools by intercepting code blocks in actions.

    If the action contains a Python code block (e.g., <python>...</python> or ```python...```),
    it is executed using the PersistentPythonTool. The output text and any generated images are
    returned as the observation.

    Key Features:
    - Persistent state: Variables are preserved between tool calls in the same episode.
    - Image injection: The current observation image is available as 'current_image' in the tool.
    - Matplotlib support: plt.show() output is captured and returned as the new observation image.
    """

    def __init__(self, env: Env, timeout: int = 30):
        super().__init__(env)
        self.tool = PersistentPythonTool(timeout=timeout)
        self._last_obs: Observation | None = None

    def step(
        self, action: str
    ) -> tuple[Observation, SupportsFloat, bool, bool, dict[str, Any]]:
        # 1. Parse action for code blocks
        code = self._extract_code(action)

        if code:
            # 2. Inject current image context
            # If we have a previous observation, inject its image so the tool can use it
            if self._last_obs and self._last_obs.image:
                self.tool.inject_variable("current_image", self._last_obs.image)

            # 3. Execute tool
            output_text, images = self.tool.execute(code)

            # 4. Handle image observation
            # Use the last generated image, or fallback to the previous frame
            obs_image = images[-1] if images else None

            if obs_image is None and self._last_obs is not None:
                obs_image = self._last_obs.image
            elif obs_image is None:
                # Fallback if we have no history
                obs_image = Image.new("RGB", (256, 256), color="black")

            # 5. Construct observation
            obs = Observation(
                image=obs_image,
                text=f"Tool Execution Result:\n{output_text}",
                metadata={"tool_used": True, "images_count": len(images)},
            )

            # Update last observation cache
            # Note: We update _last_obs even for tool steps, so the next tool call
            # sees the result of this tool call as 'current_image'
            self._last_obs = obs

            return (
                obs,
                0.0,
                False,
                False,
                {"tool_used": True, "output": output_text, "images_count": len(images)},
            )

        else:
            # 6. Passthrough to underlying environment
            obs, reward, terminated, truncated, info = self.env.step(action)
            self._last_obs = obs
            return obs, reward, terminated, truncated, info

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        # Reset tool state (clear variables)
        self.tool.reset()

        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = obs
        return obs, info

    def close(self):
        """Clean up tool resources."""
        if hasattr(self, "tool"):
            self.tool.terminate()
        return self.env.close()

    def _extract_code(self, action: str) -> str | None:
        """Extract Python code from action string."""
        # Pattern 1: <python>...</python>
        match = re.search(r"<python>(.*?)</python>", action, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Pattern 2: ```python...```
        match = re.search(r"```python(.*?)```", action, re.DOTALL)
        if match:
            return match.group(1).strip()

        return None
