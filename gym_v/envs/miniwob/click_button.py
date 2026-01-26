"""Click-Button MiniWoB environment."""

from __future__ import annotations

from typing import Any

from gym_v.envs.miniwob.base import MiniWoBBase


class MiniWoBClickButtonEnv(MiniWoBBase):
    """Click-Button environment from MiniWoB.

    A task where the agent must click a specific button among multiple options.
    The task goal specifies which button to click (e.g., "Click on the 'Submit' button").

    The task tests:
    - Visual discrimination between multiple buttons
    - Reading button labels
    - Understanding task goals with specific targets
    - Precise clicking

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
            max_episode_steps = 5

        super().__init__(
            task_name="click-button",
            headless=headless,
            max_episode_steps=max_episode_steps,
            num_players=num_players,
            action_subsets=["bid", "coord"],
            **kwargs,
        )

    @property
    def description(self) -> str:
        """Return task-specific description."""
        return """You are controlling a web browser. Your task is to click a specific button.

Task: Click on the button specified in the goal.
Multiple buttons may be present - you must identify and click the correct one.

Available Actions:
- click(bid): Click an element by its browser ID

Output Format:
Simply output the click command. For example:
click('button_id')
"""
