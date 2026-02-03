"""Centralized difficulty controller system for gym-v environments.

This module provides a domain-agnostic difficulty management system where
controllers are mapped directly to environment class names, independent
of their domain/namespace.

Public API:
    - get_controller_for_env: Look up controller by environment class name
    - ParameterController: Base class for implementing controllers
    - linear_scale_tight: Utility for linear parameter scaling
    - tight_index: Utility for index-based parameter selection
"""

from gym_v.utils.difficulty.base import (
    ParameterController,
    clamp_index,
    linear_scale,
    linear_scale_tight,
    tight_index,
)
from gym_v.utils.difficulty.registry import CONTROLLER_REGISTRY, get_controller_for_env

__all__ = [
    # Public API
    "get_controller_for_env",
    "CONTROLLER_REGISTRY",
    # Base classes
    "ParameterController",
    # Utility functions
    "linear_scale",
    "linear_scale_tight",
    "clamp_index",
    "tight_index",
]
