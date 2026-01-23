"""Maze pathfinding environment for gym-v (multi-turn)."""

from __future__ import annotations

from importlib import resources
from queue import Queue
from textwrap import dedent
from typing import Any

from PIL import Image, ImageDraw

from gym_v import Env, Observation
from gym_v.logger import get_logger

logger = get_logger()


class RLVEMazeEnv(Env):
    """RLVE Maze pathfinding as a multi-turn environment.

    The agent navigates through a maze one step at a time.
    Each action is a single direction (L/R/U/D).
    The episode ends when the agent reaches the goal.
    """

    assets_dir = resources.files("gym_v.envs") / "assets"

    prompt_template = r"""You are in a {N}×{N} maze. Each cell in the grid is either a wall (`#`) or an open space (`.`).

Your task is to navigate from your current position (marked in green) to the goal (marked in red).
You may move only in the four cardinal directions: **up, down, left, and right**, and only through open spaces (`.`).

**Action Format:**
On each turn, output a single character representing your move:
- `L` = left
- `R` = right
- `U` = up
- `D` = down

For example, output `R` (without quotes) to move right."""

    action2delta = {
        "L": (0, -1),
        "R": (0, +1),
        "U": (-1, 0),
        "D": (+1, 0),
    }

    def __init__(
        self,
        n: int = 10,
        density: float = 0.3,
        cell_px: int = 24,
        padding: int = 16,
        num_players: int = 1,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self._n = n
        self._density = density
        self._cell_px = cell_px
        self._padding = padding
        self.num_players = num_players
        self._agent_ids = {f"agent_{i}" for i in range(num_players)}

        self._maze: list[list[str]] | None = None
        self._player_pos: tuple[int, int] | None = None
        self._goal_pos: tuple[int, int] | None = None
        self._prompt: str | None = None
        self._optimal_path: str | None = None
        self._steps_taken: int = 0
        self._last_image: Image.Image | None = None

    @property
    def description(self) -> str:
        if self._maze:
            size = len(self._maze)
            size_hint = f"{size} x {size}"
        else:
            size_hint = "N x N"
        return dedent(
            f"""
            Maze navigation task (multi-turn):
            Navigate from start (green) to goal (red) one step at a time.

            In the image:
            - Dark gray cells are walls (#)
            - Light gray cells are open spaces (.)
            - Green cell marks your current position
            - Red cell marks the goal
            - The grid is {size_hint}

            Action format: Single character L/R/U/D for each move.
            """
        ).strip()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Observation], dict[str, Any]]:
        super().reset(seed=seed)

        self._generate()
        self._prompt = self._prompt_generate()
        self._steps_taken = 0
        self._last_image = self.render()

        obs = Observation(
            image=self._last_image,
            text=self._prompt,
            metadata={
                "rlve_prompt": self._prompt,
                "player_pos": self._player_pos,
                "goal_pos": self._goal_pos,
                "optimal_path_length": len(self._optimal_path)
                if self._optimal_path
                else 0,
            },
        )
        info = {
            "optimal_path": self._optimal_path,
            "optimal_path_length": len(self._optimal_path) if self._optimal_path else 0,
        }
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
        action_str = action[agent_id].strip().upper()

        reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}

        N = len(self._maze)
        x, y = self._player_pos

        # Check if action is valid
        if len(action_str) == 0:
            reward = -0.5
            info["error"] = "empty_action"
        elif action_str[0] not in self.action2delta:
            reward = -0.5
            info["error"] = "invalid_action"
        else:
            # Take only the first character as action
            action_char = action_str[0]
            dx, dy = self.action2delta[action_char]
            nx, ny = x + dx, y + dy

            # Check bounds
            if not (0 <= nx < N and 0 <= ny < N):
                reward = -0.5
                info["error"] = "out_of_bounds"
            # Check wall collision
            elif self._maze[nx][ny] == "#":
                reward = -0.5
                info["error"] = "wall_collision"
            else:
                # Valid move
                self._player_pos = (nx, ny)
                self._steps_taken += 1
                reward = -0.1  # Small step penalty to encourage efficiency

                # Check if reached goal
                if self._player_pos == self._goal_pos:
                    terminated = True
                    # Bonus reward based on path efficiency
                    optimal_len = len(self._optimal_path) if self._optimal_path else 1
                    efficiency = optimal_len / max(self._steps_taken, 1)
                    reward = 1.0 * (efficiency**2)  # Higher reward for shorter paths
                    info["success"] = True
                    info["steps_taken"] = self._steps_taken
                    info["optimal_steps"] = optimal_len

        # Update image
        self._last_image = self.render()

        obs = Observation(
            image=self._last_image,
            text=f"Step {self._steps_taken}. Current position: {self._player_pos}. Goal: {self._goal_pos}.",
            metadata={
                "player_pos": self._player_pos,
                "goal_pos": self._goal_pos,
                "steps_taken": self._steps_taken,
            },
        )

        info["player_pos"] = self._player_pos
        info["goal_pos"] = self._goal_pos
        info["steps_taken"] = self._steps_taken

        return (
            {agent_id: obs for agent_id in self._agent_ids},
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

    def _generate(self) -> None:
        N = self._n
        if N < 2:
            raise ValueError("n must be >= 2")

        density = self._density
        if not (0.0 <= density < 1.0):
            raise ValueError("density should be between 0.0 and 1.0")

        # Generate maze until we find a valid path
        while True:
            maze = [
                ["#" if self.np_random.random() < density else "." for col in range(N)]
                for row in range(N)
            ]
            maze[0][0] = maze[N - 1][N - 1] = "."

            # BFS to find shortest path
            prev = [[None] * N for row in range(N)]
            prev[0][0] = (0, 0)
            q = Queue()
            q.put((0, 0))
            while not q.empty():
                x, y = q.get()
                for dx, dy in self.action2delta.values():
                    nx, ny = x + dx, y + dy
                    if (
                        0 <= nx < N
                        and 0 <= ny < N
                        and maze[nx][ny] == "."
                        and prev[nx][ny] is None
                    ):
                        prev[nx][ny] = (x, y)
                        q.put((nx, ny))

            if prev[N - 1][N - 1] is not None:
                break

        self._maze = maze
        self._player_pos = (0, 0)
        self._goal_pos = (N - 1, N - 1)

        # Reconstruct optimal path
        if prev[N - 1][N - 1] is not None:
            path = []
            x, y = N - 1, N - 1
            while (x, y) != (0, 0):
                px, py = prev[x][y]
                for action, (dx, dy) in self.action2delta.items():
                    if (x, y) == (px + dx, py + dy):
                        path.append(action)
                        break
                x, y = px, py
            path.reverse()
            self._optimal_path = "".join(path)

    def _prompt_generate(self) -> str:
        if self._maze is None:
            raise RuntimeError("No maze generated")
        N = len(self._maze)
        return self.prompt_template.format(N=N)

    def render(self) -> Image.Image | list[Image.Image] | None:
        if self._maze is None:
            raise RuntimeError("No maze generated")
        N = len(self._maze)
        cell_px = self._cell_px
        padding = self._padding

        width = padding * 2 + N * cell_px
        height = padding * 2 + N * cell_px
        img = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        # Draw cells
        for r in range(N):
            for c in range(N):
                x0 = padding + c * cell_px
                y0 = padding + r * cell_px
                x1 = x0 + cell_px
                y1 = y0 + cell_px

                # Determine cell color
                if (r, c) == self._player_pos:
                    # Current position (green)
                    fill_color = (100, 200, 100)
                elif (r, c) == self._goal_pos:
                    # Goal position (red)
                    fill_color = (200, 100, 100)
                elif self._maze[r][c] == "#":
                    # Wall (dark gray)
                    fill_color = (50, 50, 50)
                else:
                    # Open space (light gray)
                    fill_color = (240, 240, 240)

                draw.rectangle(
                    [x0, y0, x1, y1], fill=fill_color, outline=(180, 180, 180)
                )

        return img
