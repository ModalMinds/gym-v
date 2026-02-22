#!/usr/bin/env python3
"""Auto-generate candidate DIFFICULTY_PRESETS for each gym-v environment.

Inspects every registered environment's __init__ signature, identifies
numeric parameters that plausibly affect task difficulty, and interpolates
them across 10 levels (0 = easiest, 9 = hardest).

Usage:
    .venv/bin/python scripts/generate_presets.py
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Environment ID prefixes that should be unconditionally skipped.
SKIP_PREFIXES = ("GenEval", "GenExam", "VLMEval", "Offline", "WISE")

# Parameters that are purely rendering / display and must never be treated as
# difficulty-relevant, regardless of type.
DISPLAY_PARAMS = frozenset(
    {
        "cell_size",
        "cell_px",
        "padding",
        "img_size",
        "base_image_width",
        "base_image_height",
        "num_players",
        "max_episode_steps",
        "tile_size",
        "image_size",
        "image_width",
        "image_height",
        "node_radius",
        "canvas_width",
        "canvas_height",
        "peg_width",
        "peg_height",
        "peg_size",
        "mini_board_size",
        "pile_width",
        "option_size",
        "line_width",
        "grid_divisions",
        "cell_width",
        "cell_height",
        "fig_size",
    }
)

# Parameters that are not clearly difficulty-related and should be skipped.
NON_DIFFICULTY_PARAMS = frozenset(
    {
        "question_type",
        "plot_level",
        "difficulty",
        "curve_type",
        "rewarding_strategy",
        "rewarding_weight",
        "rewarding_beta",
        "show_valid",
        "hardcore",
        "randomize_start_goal",
        "agent_start_pos",
        "game",
        "grader",
        "description",
        "shuffle",
        "opponents_hand_visible",
        "knock_reward",
        "gin_reward",
        "komi",
        "circular",
        "open",
        "dataset_kwargs",
        "dim_room",  # tuple, handled specially if needed
        "initial_snake_length",  # tuple
        "grid_size",  # often None or tuple or string
        "ball_radius",  # Zuma cosmetic
    }
)

# Parameters where HIGHER value = EASIER (reversed direction).
# For these, level 0 should have a HIGH value and level 9 a LOW value.
HIGHER_IS_EASIER = frozenset(
    {
        "clues",
        "num_hints",
        "sparsity",
        # min_* params in pair contexts are handled by pair logic
    }
)

# When we encounter min_*/max_* pairs, we keep them synchronized.
# Key = prefix, so "min_n"/"max_n" share prefix "n".

NUM_LEVELS = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_numeric_param(annotation, default) -> str | None:
    """Return 'int' or 'float' if the param looks numeric, else None."""
    # Check annotation first
    if annotation is not inspect.Parameter.empty:
        ann_str = str(annotation)
        if annotation is int or ann_str == "<class 'int'>" or ann_str == "int":
            return "int"
        if annotation is float or ann_str == "<class 'float'>" or ann_str == "float":
            return "float"

    # Fall back to type of default
    if isinstance(default, bool):
        return None
    if isinstance(default, int):
        return "int"
    if isinstance(default, float):
        return "float"
    return None


def _is_difficulty_relevant(name: str) -> bool:
    """Check if a parameter name seems difficulty-relevant."""
    if name in DISPLAY_PARAMS or name in NON_DIFFICULTY_PARAMS:
        return False
    if name == "kwargs" or name.startswith("_"):
        return False
    return True


def _detect_pairs(param_names: list[str]) -> dict[str, tuple[str, str]]:
    """Detect min_X/max_X pairs. Returns {base: (min_name, max_name)}."""
    mins = {}
    maxs = {}
    for n in param_names:
        if n.startswith("min_"):
            base = n[4:]
            mins[base] = n
        elif n.startswith("max_"):
            base = n[4:]
            maxs[base] = n
    pairs = {}
    for base in mins:
        if base in maxs:
            pairs[base] = (mins[base], maxs[base])
    return pairs


def _interpolate(
    easy_val: float, hard_val: float, level: int, num_levels: int = NUM_LEVELS
) -> float:
    """Linear interpolation from easy (level 0) to hard (level 9)."""
    t = level / (num_levels - 1)
    return easy_val + t * (hard_val - easy_val)


def _determine_range(
    name: str, default_val: float, dtype: str, is_higher_easier: bool
) -> tuple[float, float]:
    """Determine (easy_value, hard_value) for a parameter.

    The default value maps to approximately difficulty 2-3 (out of 0-9).
    """
    # For reversed params (higher = easier), easy has HIGH value, hard has LOW.
    if is_higher_easier:
        # default ≈ level 2.5 → easy is higher, hard is lower
        # easy = default * 1.5, hard = max(default * 0.2, 1 if int else 0.05)
        if dtype == "float":
            easy = (
                min(default_val * 1.6, 0.95)
                if default_val <= 1.0
                else default_val * 1.6
            )
            hard = max(default_val * 0.15, 0.05)
        else:
            easy = max(int(default_val * 1.8), default_val + 2)
            hard = max(int(default_val * 0.15), 1)
        return (easy, hard)

    # Normal direction: higher = harder
    if default_val <= 0:
        # edge case: default is 0 or negative
        if dtype == "int":
            return (0, 5)
        return (0.0, 1.0)

    # Default should map to ~level 2.5 out of 0-9
    # So: easy = default * ratio_easy, hard = default * ratio_hard
    # level 2.5 / 9 ≈ 0.278 of the range
    # easy + 0.278 * (hard - easy) = default
    # We pick easy ≈ default * 0.5, then hard = (default - easy) / 0.278 + easy
    if dtype == "float" and default_val <= 1.0:
        easy = max(default_val * 0.3, 0.05)
        hard = min(default_val * 3.0, 0.99)
    else:
        # For integers / large floats
        easy = max(default_val * 0.4, 1 if dtype == "int" else default_val * 0.3)
        hard = default_val * 3.0

    return (easy, hard)


def generate_presets_for_env(
    env_id: str,
    entry_point: str,
    registered_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Generate candidate presets for a single environment."""

    from gym_v.envs.registration import load_env_creator

    # Load the class
    try:
        cls = load_env_creator(entry_point)
    except Exception as e:
        return {"skip": True, "skip_reason": f"Import error: {e}"}

    # Inspect __init__
    try:
        sig = inspect.signature(cls.__init__)
    except (ValueError, TypeError) as e:
        return {"skip": True, "skip_reason": f"Cannot inspect: {e}"}

    params = {}
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            continue
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            continue
        if not _is_difficulty_relevant(name):
            continue
        dtype = _is_numeric_param(param.annotation, param.default)
        if dtype is None:
            continue

        # Get the effective default: prefer register kwargs, then signature default
        if name in registered_kwargs:
            default = registered_kwargs[name]
        elif param.default is not inspect.Parameter.empty:
            default = param.default
        else:
            continue

        # Must be a simple numeric value (not None, not tuple, not dict)
        if default is None or isinstance(default, tuple | list | dict):
            continue
        if not isinstance(default, int | float):
            continue
        if isinstance(default, bool):
            continue

        params[name] = {"dtype": dtype, "default": default}

    if not params:
        return {
            "skip": True,
            "skip_reason": "No difficulty-relevant numeric parameters",
        }

    # Detect min/max pairs
    pairs = _detect_pairs(list(params.keys()))
    paired_names = set()
    for _base, (min_name, max_name) in pairs.items():
        paired_names.add(min_name)
        paired_names.add(max_name)

    # Build ranges for each parameter
    ranges = {}  # name -> (easy, hard, dtype)

    for name, info in params.items():
        dtype = info["dtype"]
        default = info["default"]
        is_rev = name in HIGHER_IS_EASIER
        easy, hard = _determine_range(name, default, dtype, is_rev)
        ranges[name] = (easy, hard, dtype)

    # For min/max pairs, ensure min < max at every level
    for _base, (min_name, max_name) in pairs.items():
        if min_name not in ranges or max_name not in ranges:
            continue
        min_easy, min_hard, min_dt = ranges[min_name]
        max_easy, max_hard, max_dt = ranges[max_name]
        # Ensure min_easy < max_easy and min_hard < max_hard
        if min_easy >= max_easy:
            min_easy = max(max_easy * 0.4, 1 if min_dt == "int" else 0.1)
        if min_hard >= max_hard:
            min_hard = max(max_hard * 0.4, 1 if min_dt == "int" else 0.1)
        ranges[min_name] = (min_easy, min_hard, min_dt)
        ranges[max_name] = (max_easy, max_hard, max_dt)

    # Generate 10 levels
    presets = {}
    default_kwargs = {}
    for name, info in params.items():
        default_kwargs[name] = info["default"]

    for level in range(NUM_LEVELS):
        level_kwargs = {}
        for name, (easy, hard, dtype) in ranges.items():
            val = _interpolate(easy, hard, level)
            if dtype == "int":
                val = int(round(val))
            else:
                val = round(val, 2)
            level_kwargs[name] = val

        # Post-process: ensure min < max for pairs
        for _base, (min_name, max_name) in pairs.items():
            if min_name in level_kwargs and max_name in level_kwargs:
                mn = level_kwargs[min_name]
                mx = level_kwargs[max_name]
                if mn >= mx:
                    # Push them apart
                    dtype = ranges[min_name][2]
                    if dtype == "int":
                        level_kwargs[min_name] = mx - 1 if mx > 1 else 1
                        level_kwargs[max_name] = max(mx, mn + 1)
                    else:
                        level_kwargs[min_name] = round(mx * 0.8, 2)

        presets[str(level)] = level_kwargs

    return {
        "skip": False,
        "params_analyzed": sorted(params.keys()),
        "default_kwargs": default_kwargs,
        "presets": presets,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    # Add project root to path so gym_v is importable
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))

    import gym_v  # noqa: F401  — triggers env registration
    from gym_v.envs.registration import registry

    results = {}
    skipped_prefix = 0
    skipped_import = 0
    skipped_no_params = 0
    generated = 0

    env_ids = sorted(registry.keys())
    print(f"Processing {len(env_ids)} registered environments...")

    for env_id in env_ids:
        spec = registry[env_id]

        # Check skip prefixes
        bare_name = env_id.split("/")[-1] if "/" in env_id else env_id
        if any(bare_name.startswith(prefix) for prefix in SKIP_PREFIXES):
            results[env_id] = {
                "skip": True,
                "skip_reason": f"Excluded prefix: {bare_name}",
            }
            skipped_prefix += 1
            continue

        entry_point = spec.entry_point
        if entry_point is None or not isinstance(entry_point, str):
            results[env_id] = {"skip": True, "skip_reason": "No string entry_point"}
            skipped_import += 1
            continue

        registered_kwargs = dict(spec.kwargs) if spec.kwargs else {}

        result = generate_presets_for_env(env_id, entry_point, registered_kwargs)
        results[env_id] = result

        if result.get("skip"):
            reason = result.get("skip_reason", "")
            if "Import" in reason:
                skipped_import += 1
            else:
                skipped_no_params += 1
        else:
            generated += 1
            n_params = len(result["params_analyzed"])
            print(f"  [OK] {env_id}: {n_params} params")

    # Write output
    output_path = Path(__file__).resolve().parent / "presets_candidates.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Results written to {output_path}")
    print(f"  Generated presets: {generated}")
    print(f"  Skipped (prefix):  {skipped_prefix}")
    print(f"  Skipped (import):  {skipped_import}")
    print(f"  Skipped (no params): {skipped_no_params}")
    print(f"  Total:             {len(env_ids)}")


if __name__ == "__main__":
    main()
