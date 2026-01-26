"""Choose-List MiniWoB environment."""

from __future__ import annotations

from typing import Any

from gym_v.envs.miniwob.base import MiniWoBBase


class MiniWoBChooseListEnv(MiniWoBBase):
    """Choose-List environment from MiniWoB.

    A task where the agent must select a specific option from a dropdown list
    and click submit. The option to select is specified in the task goal.

    The task tests:
    - Understanding dropdown menus
    - Reading list options
    - Selecting the correct option
    - Multi-step interactions (select then submit)

    Example goal: "Select 'France' from the list and click Submit."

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
            task_name="choose-list",
            headless=headless,
            max_episode_steps=max_episode_steps,
            num_players=num_players,
            action_subsets=["bid"],
            **kwargs,
        )

    @property
    def description(self) -> str:
        """Return task-specific description."""
        return """You are controlling a web browser. Your task is to select from a dropdown.

Task: Select the specified option from the dropdown list and click Submit.

Available Actions:
- select_option(bid, options): Select option(s) from a dropdown
- click(bid): Click an element

Output Format:
Output multiple actions, one per line. For example:
select_option('dropdown_id', ['France'])
click('submit_button')

Note: The option to select is specified in the goal.
"""
