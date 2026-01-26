"""Click-Test MiniWoB environment."""

from __future__ import annotations

from typing import Any

from gym_v.envs.miniwob.base import MiniWoBBase


class MiniWoBClickTestEnv(MiniWoBBase):
    """Click-Test environment from MiniWoB.

    A simple task where the agent must click a button labeled "Click Me!".
    This is one of the simplest MiniWoB tasks, useful for testing basic
    vision-language model capabilities.

    The task tests:
    - Basic visual understanding (identifying a button)
    - Understanding simple instructions
    - Executing a click action

    Args:
        headless: Whether to run browser in headless mode
        max_episode_steps: Maximum steps per episode (default: 5)
        num_players: Number of players (always 1)
    """

    def __init__(
        self,
        headless: bool = True,
        max_episode_steps: int | None = None,
        num_players: int = 1,
        **kwargs,
    ):
        if max_episode_steps is None:
            max_episode_steps = 5  # Click-test is very simple

        super().__init__(
            task_name="click-test",
            headless=headless,
            max_episode_steps=max_episode_steps,
            num_players=num_players,
            action_subsets=["bid", "coord"],  # Allow both BID and coordinate actions
            **kwargs,
        )

    @property
    def description(self) -> str:
        """Return task-specific description."""
        return """You are controlling a web browser. Your task is to click the button.

Task: Click the button labeled "Click Me!"

Available Actions:
- click(bid): Click an element by its browser ID
- mouse_click(x, y): Click at specific coordinates

Output Format:
Simply output the action command. For example:
click('button_id')

or:
mouse_click(100, 200)
"""
