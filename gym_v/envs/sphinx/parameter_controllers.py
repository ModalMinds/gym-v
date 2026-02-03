"""Parameter controllers for Sphinx environments."""

from __future__ import annotations

from typing import Any

from gym_v.utils.parameter_controller import (
    ParameterController,
    linear_scale_tight,
    tight_index,
)


class SphinxDefaultController(ParameterController):
    """Default controller for Sphinx environments."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {}


class SphinxGridController(ParameterController):
    """Controller for grid-based Sphinx tasks."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 3, 7, 1))
        # Colors start increasing when grid size >= 5 (min_grid + 2)
        # grid sizes: 3, 4, 5, 6, 7...
        # difficulties: 0, 1, 2, 3, 4...
        # difficulty 2 -> grid 5 -> colors start increasing
        colors_diff = max(0, difficulty - 2)
        num_colors = int(linear_scale_tight(colors_diff, 2, 5, 1))
        return {"grid_size": grid_size, "num_colors": num_colors}


class SphinxSymmetryFillGridController(ParameterController):
    """Controller for SymmetryFill grid cell size."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        cell_grid_size = int(linear_scale_tight(difficulty, 3, 7, 1))
        # Colors start increasing when size >= 5 (min + 2)
        colors_diff = max(0, difficulty - 2)
        num_colors = int(linear_scale_tight(colors_diff, 2, 5, 1))
        return {
            "cell_grid_size": cell_grid_size,
            "num_colors": num_colors,
        }


class SphinxSequenceController(ParameterController):
    """Controller for sequence length on Sphinx tasks."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"sequence_length": int(linear_scale_tight(difficulty, 3, 6, 1))}


class SphinxSequenceGridController(ParameterController):
    """Controller for sequence completion with grids."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        grid_size = int(linear_scale_tight(difficulty, 3, 7, 1))
        colors_diff = max(0, difficulty - 2)
        num_colors = int(linear_scale_tight(colors_diff, 2, 5, 1))
        sequence_length = int(linear_scale_tight(difficulty, 3, 6, 1))
        return {
            "grid_size": grid_size,
            "num_colors": num_colors,
            "sequence_length": sequence_length,
        }


class SphinxSequencePolyController(ParameterController):
    """Controller for sequence completion with polygons."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "num_points": int(linear_scale_tight(difficulty, 5, 10, 1)),
            "grid_divisions": int(linear_scale_tight(difficulty, 6, 12, 1)),
            "sequence_length": int(linear_scale_tight(difficulty, 3, 6, 1)),
        }


class SphinxPolyController(ParameterController):
    """Controller for polygon-based Sphinx tasks."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "num_points": int(linear_scale_tight(difficulty, 5, 10, 1)),
            "grid_divisions": int(linear_scale_tight(difficulty, 6, 12, 1)),
        }


class SphinxStyleController(ParameterController):
    """Controller for style-based Sphinx tasks."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        styles = ["simple", "colored", "nested", "complex"]
        return {"style": tight_index(difficulty, styles)}


def get_controller_for_env(
    env_class_name: str,
) -> type[ParameterController]:
    """Get the appropriate controller for a Sphinx environment."""
    controllers = {
        "SphinxOddOneOutEnv": SphinxGridController,
        "SphinxOddOneOutPolyEnv": SphinxPolyController,
        "SphinxSequenceCompletionEnv": SphinxSequenceGridController,
        "SphinxSequenceCompletionPolyEnv": SphinxSequencePolyController,
        "SphinxSymmetryFillEnv": SphinxSymmetryFillGridController,
        "SphinxSymmetryFillPolyEnv": SphinxStyleController,
        "SphinxTransformResultEnv": SphinxGridController,
        "SphinxTransformResultPolyEnv": SphinxPolyController,
    }

    return controllers.get(env_class_name, SphinxDefaultController)
