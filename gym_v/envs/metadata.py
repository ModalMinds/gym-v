"""Utilities for loading and querying environment metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_META_CACHE: dict | None = None


def load_metadata() -> dict:
    """Load the global meta.json file.

    Returns:
        The parsed metadata dictionary containing categories and environments.
    """
    global _META_CACHE
    if _META_CACHE is None:
        meta_path = Path(__file__).parent / "meta.json"
        with open(meta_path) as f:
            _META_CACHE = json.load(f)
    return _META_CACHE


def clear_metadata_cache() -> None:
    """Clear the metadata cache to force reload on next access."""
    global _META_CACHE
    _META_CACHE = None


def get_env_metadata(env_id: str) -> dict[str, Any]:
    """Get full metadata for an environment, merging category defaults.

    This function returns the environment metadata with category defaults
    applied first, then environment-specific values, then any overrides.

    Args:
        env_id: The environment ID (e.g., "Puzzles/Sudoku-v0").

    Returns:
        A dictionary containing the merged metadata for the environment.
        Returns an empty dict if the environment is not found.

    Example:
        >>> meta = get_env_metadata("Puzzles/Sudoku-v0")
        >>> meta["category"]
        'puzzles'
        >>> meta["interaction_mode"]
        'single_turn'
    """
    meta = load_metadata()
    env_meta = meta["environments"].get(env_id, {})

    if not env_meta:
        return {}

    category = env_meta.get("category")

    if category and category in meta["categories"]:
        defaults = meta["categories"][category].get("defaults", {})
        # Merge: defaults < env_meta < overrides
        result = {**defaults, **env_meta}
        # Apply overrides if present
        if "overrides" in env_meta:
            result.update(env_meta["overrides"])
    else:
        result = dict(env_meta)

    return result


def get_category_defaults(category: str) -> dict[str, Any]:
    """Get the default properties for a category.

    Args:
        category: The category name (e.g., "puzzle", "game", "navigation").

    Returns:
        A dictionary containing the default properties for the category.
        Returns an empty dict if the category is not found.
    """
    meta = load_metadata()
    cat_meta = meta["categories"].get(category, {})
    return cat_meta.get("defaults", {})


def get_category_description(category: str) -> str:
    """Get the description for a category.

    Args:
        category: The category name.

    Returns:
        The category description, or empty string if not found.
    """
    meta = load_metadata()
    cat_meta = meta["categories"].get(category, {})
    return cat_meta.get("description", "")


def list_categories() -> list[str]:
    """List all available categories.

    Returns:
        A list of category names.
    """
    meta = load_metadata()
    return list(meta["categories"].keys())


def list_envs_by_category(category: str) -> list[str]:
    """List all environment IDs in a category.

    Args:
        category: The category name (e.g., "puzzle", "game", "navigation").

    Returns:
        A list of environment IDs belonging to the specified category.

    Example:
        >>> envs = list_envs_by_category("puzzle")
        >>> "Puzzles/Sudoku-v0" in envs
        True
    """
    meta = load_metadata()
    return [
        env_id
        for env_id, env_meta in meta["environments"].items()
        if env_meta.get("category") == category
    ]


def list_envs_by_subcategory(subcategory: str) -> list[str]:
    """List all environment IDs with a specific subcategory.

    Args:
        subcategory: The subcategory name (e.g., "constraint_satisfaction", "graph_algo").

    Returns:
        A list of environment IDs with the specified subcategory.
    """
    meta = load_metadata()
    return [
        env_id
        for env_id, env_meta in meta["environments"].items()
        if env_meta.get("subcategory") == subcategory
    ]


def filter_envs(
    category: str | None = None,
    subcategory: str | None = None,
    interaction_mode: str | None = None,
    player_count: str | None = None,
    action_format: str | None = None,
    reasoning_types: list[str] | None = None,
    **kwargs: Any,
) -> list[str]:
    """Filter environments by metadata criteria.

    All specified criteria must match (AND logic). For reasoning_types,
    environments must have at least one of the specified types.

    Args:
        category: Filter by category (e.g., "puzzle", "game").
        subcategory: Filter by subcategory (e.g., "constraint_satisfaction").
        interaction_mode: Filter by interaction mode ("single_turn" or "multi_turn").
        player_count: Filter by player count ("single_player" or "multi_player").
        action_format: Filter by action format (e.g., "structured", "open_ended").
        reasoning_types: Filter by reasoning types. Environments must have at
            least one of the specified types.
        **kwargs: Additional metadata fields to filter by.

    Returns:
        A list of environment IDs matching all specified criteria.

    Example:
        >>> single_turn_puzzles = filter_envs(
        ...     category="puzzle",
        ...     interaction_mode="single_turn"
        ... )
        >>> "Puzzles/Sudoku-v0" in single_turn_puzzles
        True
    """
    meta = load_metadata()
    results = []

    for env_id in meta["environments"]:
        env_meta = get_env_metadata(env_id)

        # Check category
        if category is not None and env_meta.get("category") != category:
            continue

        # Check subcategory
        if subcategory is not None and env_meta.get("subcategory") != subcategory:
            continue

        # Check interaction_mode
        if (
            interaction_mode is not None
            and env_meta.get("interaction_mode") != interaction_mode
        ):
            continue

        # Check player_count
        if player_count is not None and env_meta.get("player_count") != player_count:
            continue

        # Check action_format
        if action_format is not None and env_meta.get("action_format") != action_format:
            continue

        # Check reasoning_types (at least one must match)
        if reasoning_types is not None:
            env_reasoning = env_meta.get("reasoning_types", [])
            if not any(rt in env_reasoning for rt in reasoning_types):
                continue

        # Check additional kwargs
        skip = False
        for key, value in kwargs.items():
            if env_meta.get(key) != value:
                skip = True
                break
        if skip:
            continue

        results.append(env_id)

    return results


def get_category_for_env(env_id: str) -> str | None:
    """Get the category for an environment.

    Args:
        env_id: The environment ID.

    Returns:
        The category name, or None if not found.
    """
    meta = load_metadata()
    env_meta = meta["environments"].get(env_id, {})
    return env_meta.get("category")


def get_reasoning_types(env_id: str) -> list[str]:
    """Get the reasoning types required for an environment.

    Args:
        env_id: The environment ID.

    Returns:
        A list of reasoning types (e.g., ["logical", "spatial"]).
    """
    meta = load_metadata()
    env_meta = meta["environments"].get(env_id, {})
    return env_meta.get("reasoning_types", [])


def count_envs_by_category() -> dict[str, int]:
    """Count the number of environments in each category.

    Returns:
        A dictionary mapping category names to environment counts.

    Example:
        >>> counts = count_envs_by_category()
        >>> counts["puzzle"]
        117
    """
    meta = load_metadata()
    counts: dict[str, int] = {}

    for env_meta in meta["environments"].values():
        category = env_meta.get("category", "unknown")
        counts[category] = counts.get(category, 0) + 1

    return counts


def get_all_subcategories(category: str | None = None) -> list[str]:
    """Get all unique subcategories, optionally filtered by category.

    Args:
        category: If specified, only return subcategories within this category.

    Returns:
        A sorted list of unique subcategory names.
    """
    meta = load_metadata()
    subcategories: set[str] = set()

    for env_meta in meta["environments"].values():
        if category is not None and env_meta.get("category") != category:
            continue
        subcat = env_meta.get("subcategory")
        if subcat:
            subcategories.add(subcat)

    return sorted(subcategories)
