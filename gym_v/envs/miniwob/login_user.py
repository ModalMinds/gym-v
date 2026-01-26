"""Login-User MiniWoB environment."""

from __future__ import annotations

from typing import Any

from gym_v.envs.miniwob.base import MiniWoBBase


class MiniWoBLoginUserEnv(MiniWoBBase):
    """Login-User environment from MiniWoB.

    A task where the agent must fill in username and password fields
    and click the login button. The specific username and password are
    provided in the task goal.

    The task tests:
    - Reading and understanding task goals with specific values
    - Identifying form fields (username, password)
    - Filling text into input fields
    - Clicking submit buttons

    Example goal: "Enter the username 'john' and the password 'pass123'
    into the text fields and press login."

    Args:
        headless: Whether to run browser in headless mode
        max_episode_steps: Maximum steps per episode (default: 10)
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
            max_episode_steps = 10

        super().__init__(
            task_name="login-user",
            headless=headless,
            max_episode_steps=max_episode_steps,
            num_players=num_players,
            action_subsets=["bid"],  # BID-based actions are sufficient
            **kwargs,
        )

    @property
    def description(self) -> str:
        """Return task-specific description."""
        return """You are controlling a web browser. Your task is to log in.

Task: Enter the specified username and password and click login.
The exact values to enter are specified in the goal.

Available Actions:
- fill(bid, value): Fill a text field with the given value
- click(bid): Click an element

Output Format:
Output multiple actions, one per line. For example:
fill('username_field', 'john')
fill('password_field', 'secret')
click('login_button')

Note: You must use the exact username and password provided in the goal.
"""
