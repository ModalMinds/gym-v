"""Parameter controllers for Perception environments.

Perception environments test visual understanding capabilities.
Controllers map difficulty to parameters where supported.
"""

from __future__ import annotations

from typing import Any

from gym_v.utils.parameter_controller import (
    ParameterController,
    linear_scale_tight,
    tight_index,
)


class PerceptionDefaultController(ParameterController):
    """Default controller for Perception environments."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {}


class PerceptionChartToTableController(ParameterController):
    """Controller for ChartToTable (category count)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {"max_categories": int(linear_scale_tight(difficulty, 5, 12, 1))}


class PerceptionGraphBaseController(ParameterController):
    """Base logic for graph-based perception tasks."""

    @staticmethod
    def _get_graph_params(
        difficulty: int,
        min_nodes: int,
        max_nodes: int,
        edge_probability: float | None = None,
        edge_step: float = 0.05,
    ) -> dict[str, Any]:
        options = []

        # Determine number of steps for node scaling
        # Assuming linear_scale would effectively step by 1
        node_steps = (max_nodes - 1) - min_nodes

        for i in range(node_steps + 1):
            current_min = min_nodes + i
            current_max = min_nodes + 1 + i
            params = {"min_nodes": current_min, "max_nodes": current_max}
            if edge_probability is not None:
                params["edge_probability"] = min(0.9, edge_probability + i * edge_step)
            options.append(params)

        # Continue increasing edge_probability if we reached max nodes but probability < 0.9?
        # The original code continued increasing probability linearly with difficulty.
        # Let's add a few more steps for edge probability only
        if edge_probability is not None:
            last_prob = min(0.9, edge_probability + node_steps * edge_step)
            while last_prob < 0.9:
                last_prob = min(0.9, last_prob + edge_step)
                params = {
                    "min_nodes": max_nodes - 1,
                    "max_nodes": max_nodes,
                    "edge_probability": last_prob,
                }
                options.append(params)
                if last_prob >= 0.9:
                    break

        return tight_index(difficulty, options)


class PerceptionDAGToTopoOrderController(PerceptionGraphBaseController):
    """Controller for DAGToTopoOrder."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return PerceptionGraphBaseController._get_graph_params(
            difficulty, min_nodes=5, max_nodes=12, edge_probability=0.35
        )


class PerceptionGraphToAdjacencyController(PerceptionGraphBaseController):
    """Controller for GraphToAdjacency."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return PerceptionGraphBaseController._get_graph_params(
            difficulty, min_nodes=4, max_nodes=10, edge_probability=0.4
        )


class PerceptionFlowNetworkController(ParameterController):
    """Controller for flow network capacity + nodes."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "min_nodes": int(linear_scale_tight(difficulty, 5, 9, 1)),
            "max_nodes": int(linear_scale_tight(difficulty, 6, 10, 1)),
            "max_capacity": int(linear_scale_tight(difficulty, 10, 25, 2)),
        }


class PerceptionMSTController(ParameterController):
    """Controller for MST (nodes + weights)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "min_nodes": int(linear_scale_tight(difficulty, 5, 9, 1)),
            "max_nodes": int(linear_scale_tight(difficulty, 6, 10, 1)),
            "max_weight": int(linear_scale_tight(difficulty, 12, 30, 2)),
        }


class PerceptionTreeToTraversalController(ParameterController):
    """Controller for tree traversal (node counts)."""

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        return {
            "min_nodes": int(linear_scale_tight(difficulty, 5, 14, 1)),
            "max_nodes": int(linear_scale_tight(difficulty, 6, 15, 1)),
        }


def get_controller_for_env(
    env_class_name: str,
) -> type[ParameterController]:
    """Get the appropriate controller for a Perception environment."""
    controllers = {
        "PerceptionChartToTableEnv": PerceptionChartToTableController,
        "PerceptionDAGToTopoOrderEnv": PerceptionDAGToTopoOrderController,
        "PerceptionGraphToAdjacencyEnv": PerceptionGraphToAdjacencyController,
        "PerceptionGraphToMSTEnv": PerceptionMSTController,
        "PerceptionFlowNetworkEnv": PerceptionFlowNetworkController,
        "PerceptionTreeToTraversalEnv": PerceptionTreeToTraversalController,
        # Math function environments use default (empty) controller
        "PerceptionVectorFieldEnv": PerceptionDefaultController,
        "PerceptionFunctionGraphEnv": PerceptionDefaultController,
        "PerceptionContourPlotEnv": PerceptionDefaultController,
        "PerceptionParametricCurveEnv": PerceptionDefaultController,
        "PerceptionPolarPlotEnv": PerceptionDefaultController,
    }

    return controllers.get(env_class_name, PerceptionDefaultController)
