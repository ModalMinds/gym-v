"""Sudoku puzzle environment for gym-v (multi-turn)."""

from __future__ import annotations

from importlib import resources
from textwrap import dedent
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from gym_v import Env, Observation
from gym_v.logger import get_logger

logger = get_logger()


class RLVESudokuEnv(Env):
    """RLVE Sudoku puzzle as a multi-turn environment.

    The agent fills in one cell at a time.
    Each action is in the format: "row col value" (1-indexed).
    The episode ends when all cells are filled correctly or an invalid move is made.
    """

    assets_dir = resources.files("gym_v.envs") / "assets"

    prompt_template = r"""You are solving a Sudoku puzzle of size ({N} × {M}) × ({M} × {N}) = {NM} × {NM}.

Rules of Sudoku:
1. Each **row** must contain all digits from 1 to {NM}, without repetition.
2. Each **column** must contain all digits from 1 to {NM}, without repetition.
3. The grid is divided into {M} × {N} **subgrids**, where each subgrid is of size {N} × {M}. Each subgrid must also contain all digits from 1 to {NM}, without repetition.

**Action Format:**
On each turn, fill in ONE empty cell (marked as 0) by outputting:
  row col value
where row and col are 1-indexed positions, and value is the digit to place (1 to {NM}).

For example, `3 5 7` means: place the digit 7 at row 3, column 5.

Current puzzle state is shown in the image. Empty cells are highlighted with gray background."""

    def __init__(
        self,
        max_n: int = 3,
        max_m: int = 3,
        sparsity: float = 0.6,
        cell_px: int = 48,
        padding: int = 24,
        num_players: int = 1,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self._max_n = max_n
        self._max_m = max_m
        self._sparsity = sparsity
        self._cell_px = cell_px
        self._padding = padding
        self.num_players = num_players
        self._agent_ids = {f"agent_{i}" for i in range(num_players)}

        self._n: int | None = None
        self._m: int | None = None
        self._nm: int | None = None
        self._initial_sudoku: list[list[int]] | None = None  # Original puzzle (with 0s)
        self._current_sudoku: list[list[int]] | None = None  # Current state
        self._solution: list[list[int]] | None = None  # Complete solution
        self._prompt: str | None = None
        self._cells_to_fill: int = 0
        self._cells_filled: int = 0
        self._last_image: Image.Image | None = None

    @property
    def description(self) -> str:
        if self._n and self._m:
            size_hint = f"{self._n}×{self._m} blocks, {self._nm}×{self._nm} grid"
        else:
            size_hint = "N×M blocks, NM×NM grid"
        return dedent(
            f"""
            Sudoku puzzle (multi-turn):
            Fill in empty cells one at a time until the puzzle is complete.

            Rules:
            1) Each row must contain all digits from 1 to NM, without repetition.
            2) Each column must contain all digits from 1 to NM, without repetition.
            3) Each subgrid must contain all digits from 1 to NM, without repetition.

            In the image:
            - Numbers 1 to NM are displayed in cells
            - Empty cells (0) have light gray background
            - The puzzle has {size_hint}

            Action format: "row col value" (1-indexed), e.g., "3 5 7"
            """
        ).strip()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Observation], dict[str, Any]]:
        super().reset(seed=seed)

        self._generate()
        self._prompt = self._prompt_generate()
        self._cells_filled = 0
        self._last_image = self.render()

        obs = Observation(
            image=self._last_image,
            text=self._prompt,
            metadata={
                "rlve_prompt": self._prompt,
                "cells_to_fill": self._cells_to_fill,
                "cells_filled": self._cells_filled,
                "grid_size": self._nm,
            },
        )
        info = {
            "cells_to_fill": self._cells_to_fill,
            "solution": self._solution,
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
        action_str = action[agent_id].strip()

        reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}

        NM = self._nm

        # Parse action: "row col value"
        try:
            parts = action_str.split()
            if len(parts) != 3:
                raise ValueError("Invalid format")
            row, col, value = int(parts[0]), int(parts[1]), int(parts[2])
            # Convert to 0-indexed
            row -= 1
            col -= 1
        except (ValueError, IndexError):
            reward = -0.5
            info["error"] = "invalid_format"
            info["message"] = "Action must be 'row col value' (e.g., '3 5 7')"
            self._last_image = self.render()
            obs = Observation(
                image=self._last_image,
                text="Invalid action format. Use: row col value (1-indexed)",
                metadata={
                    "cells_to_fill": self._cells_to_fill,
                    "cells_filled": self._cells_filled,
                },
            )
            return self._make_return(obs, reward, terminated, truncated, info)

        # Validate position bounds
        if not (0 <= row < NM and 0 <= col < NM):
            reward = -0.5
            info["error"] = "out_of_bounds"
            info["message"] = f"Position ({row+1}, {col+1}) is out of bounds"
            self._last_image = self.render()
            obs = Observation(
                image=self._last_image,
                text=f"Position out of bounds. Grid is {NM}x{NM}.",
                metadata={
                    "cells_to_fill": self._cells_to_fill,
                    "cells_filled": self._cells_filled,
                },
            )
            return self._make_return(obs, reward, terminated, truncated, info)

        # Validate value range
        if not (1 <= value <= NM):
            reward = -0.5
            info["error"] = "invalid_value"
            info["message"] = f"Value {value} is out of range (1-{NM})"
            self._last_image = self.render()
            obs = Observation(
                image=self._last_image,
                text=f"Value must be between 1 and {NM}.",
                metadata={
                    "cells_to_fill": self._cells_to_fill,
                    "cells_filled": self._cells_filled,
                },
            )
            return self._make_return(obs, reward, terminated, truncated, info)

        # Check if cell is pre-filled (from initial puzzle)
        if self._initial_sudoku[row][col] != 0:
            reward = -0.5
            info["error"] = "cell_prefilled"
            info["message"] = (
                f"Cell ({row+1}, {col+1}) is pre-filled and cannot be changed"
            )
            self._last_image = self.render()
            obs = Observation(
                image=self._last_image,
                text=f"Cell ({row+1}, {col+1}) is pre-filled.",
                metadata={
                    "cells_to_fill": self._cells_to_fill,
                    "cells_filled": self._cells_filled,
                },
            )
            return self._make_return(obs, reward, terminated, truncated, info)

        # Check if cell is already filled by player
        if self._current_sudoku[row][col] != 0:
            reward = -0.3
            info["error"] = "cell_already_filled"
            info["message"] = f"Cell ({row+1}, {col+1}) is already filled"
            self._last_image = self.render()
            obs = Observation(
                image=self._last_image,
                text=f"Cell ({row+1}, {col+1}) is already filled.",
                metadata={
                    "cells_to_fill": self._cells_to_fill,
                    "cells_filled": self._cells_filled,
                },
            )
            return self._make_return(obs, reward, terminated, truncated, info)

        # Check if value is correct
        correct_value = self._solution[row][col]
        if value != correct_value:
            # Wrong value - give feedback but allow continuing
            reward = -0.2
            info["error"] = "wrong_value"
            info["message"] = (
                f"Value {value} at ({row+1}, {col+1}) violates Sudoku rules"
            )
            # Don't fill in wrong values, let them try again
            self._last_image = self.render()
            obs = Observation(
                image=self._last_image,
                text=f"Value {value} at ({row+1}, {col+1}) violates Sudoku rules. Try again.",
                metadata={
                    "cells_to_fill": self._cells_to_fill,
                    "cells_filled": self._cells_filled,
                },
            )
            return self._make_return(obs, reward, terminated, truncated, info)

        # Correct move!
        self._current_sudoku[row][col] = value
        self._cells_filled += 1
        reward = 0.1  # Small positive reward for correct placement

        info["success"] = True
        info["cell"] = (row + 1, col + 1)
        info["value"] = value
        info["cells_filled"] = self._cells_filled
        info["cells_remaining"] = self._cells_to_fill - self._cells_filled

        # Check if puzzle is complete
        if self._cells_filled >= self._cells_to_fill:
            terminated = True
            reward = 1.0  # Bonus for completing the puzzle
            info["puzzle_complete"] = True
            text = f"Congratulations! Puzzle completed in {self._cells_filled} moves!"
        else:
            text = f"Correct! Placed {value} at ({row+1}, {col+1}). {self._cells_to_fill - self._cells_filled} cells remaining."

        self._last_image = self.render()
        obs = Observation(
            image=self._last_image,
            text=text,
            metadata={
                "cells_to_fill": self._cells_to_fill,
                "cells_filled": self._cells_filled,
            },
        )

        return self._make_return(obs, reward, terminated, truncated, info)

    def _make_return(self, obs, reward, terminated, truncated, info):
        """Helper to create the return tuple."""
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
        max_n = self._max_n
        max_m = self._max_m
        if max_n < 2 or max_m < 2:
            raise ValueError("max_n and max_m must be >= 2")

        N = int(self.np_random.integers(2, max_n + 1))
        M = int(self.np_random.integers(2, max_m + 1))
        NM = N * M

        self._n = N
        self._m = M
        self._nm = NM

        # Generate base Latin square
        base = [
            [(M * (row % N) + row // N + column) % NM + 1 for column in range(NM)]
            for row in range(NM)
        ]

        # Apply permutation
        perm = list(range(1, NM + 1))
        self.np_random.shuffle(perm)
        grid = [
            [perm[base[row][column] - 1] for column in range(NM)] for row in range(NM)
        ]

        # Shuffle groups
        def shuffle_groups(data, group_size):
            G = len(data) // group_size
            for g in range(G):
                start = g * group_size
                slice_ = data[start : start + group_size]
                self.np_random.shuffle(slice_)
                data[start : start + group_size] = slice_
            groups = [data[g * group_size : (g + 1) * group_size] for g in range(G)]
            self.np_random.shuffle(groups)
            data[:] = [row for group in groups for row in group]

        shuffle_groups(grid, N)
        grid_t = list(map(list, zip(*grid, strict=False)))
        shuffle_groups(grid_t, M)
        grid = list(map(list, zip(*grid_t, strict=False)))

        # Random transpose
        if self.np_random.choice([True, False]):
            grid = list(map(list, zip(*grid, strict=False)))
            N, M = M, N
            self._n, self._m = N, M

        # Store complete solution
        self._solution = [row[:] for row in grid]

        # Apply sparsity to create puzzle
        sparsity = self._sparsity
        if not (0 < sparsity < 1):
            raise ValueError("sparsity should be between 0 and 1")

        empty_cells = self.np_random.choice(
            NM * NM, size=max(1, int(NM * NM * sparsity)), replace=False
        )
        self._cells_to_fill = len(empty_cells)

        for cell in empty_cells:
            row, column = divmod(cell, NM)
            grid[row][column] = 0

        self._initial_sudoku = [row[:] for row in grid]
        self._current_sudoku = [row[:] for row in grid]

    def _prompt_generate(self) -> str:
        if self._current_sudoku is None:
            raise RuntimeError("No sudoku generated")
        N, M = self._n, self._m
        NM = self._nm
        return self.prompt_template.format(N=N, M=M, NM=NM)

    def render(self) -> Image.Image | list[Image.Image] | None:
        if self._current_sudoku is None:
            raise RuntimeError("No sudoku generated")
        N, M = self._n, self._m
        NM = self._nm
        cell_px = self._cell_px
        padding = self._padding

        width = padding * 2 + NM * cell_px
        height = padding * 2 + NM * cell_px
        img = Image.new("RGB", (width, height), (248, 248, 248))
        draw = ImageDraw.Draw(img)

        # Load font
        font_path = None
        font_path_candidate = self.assets_dir / "DejaVuSans.ttf"
        if font_path_candidate.exists():
            font_path = str(font_path_candidate)

        if font_path:
            font = ImageFont.truetype(font_path, int(cell_px * 0.4))
        else:
            font = ImageFont.load_default()

        # Draw cell backgrounds
        for r in range(NM):
            for c in range(NM):
                x0 = padding + c * cell_px
                y0 = padding + r * cell_px
                x1 = x0 + cell_px
                y1 = y0 + cell_px

                # Background color
                if self._current_sudoku[r][c] == 0:
                    # Empty cell - gray background
                    draw.rectangle([x0, y0, x1, y1], fill=(235, 235, 235))
                elif self._initial_sudoku[r][c] == 0:
                    # Player-filled cell - light green background
                    draw.rectangle([x0, y0, x1, y1], fill=(220, 245, 220))

        # Draw thin grid lines (single cells)
        for r in range(NM + 1):
            y = padding + r * cell_px
            draw.line(
                (padding, y, padding + NM * cell_px, y), fill=(120, 120, 120), width=1
            )
        for c in range(NM + 1):
            x = padding + c * cell_px
            draw.line(
                (x, padding, x, padding + NM * cell_px), fill=(120, 120, 120), width=1
            )

        # Draw medium grid lines (subgrid boundaries)
        for i in range(M + 1):
            y = padding + i * N * cell_px
            draw.line(
                (padding, y, padding + NM * cell_px, y), fill=(10, 10, 10), width=2
            )
        for j in range(N + 1):
            x = padding + j * M * cell_px
            draw.line(
                (x, padding, x, padding + NM * cell_px), fill=(10, 10, 10), width=2
            )

        # Draw thick outer border
        draw.rectangle(
            [padding, padding, padding + NM * cell_px, padding + NM * cell_px],
            outline=(10, 10, 10),
            width=3,
        )

        # Draw numbers
        for r in range(NM):
            for c in range(NM):
                value = self._current_sudoku[r][c]
                if value != 0:
                    v = str(value)
                    bbox = draw.textbbox((0, 0), v, font=font)
                    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    cx = padding + c * cell_px + cell_px // 2
                    cy = padding + r * cell_px + cell_px // 2

                    # Different color for player-filled vs pre-filled
                    if self._initial_sudoku[r][c] == 0:
                        # Player filled - blue
                        color = (30, 100, 180)
                    else:
                        # Pre-filled - black
                        color = (20, 20, 20)

                    draw.text((cx - tw // 2, cy - th // 2), v, fill=color, font=font)

        return img
