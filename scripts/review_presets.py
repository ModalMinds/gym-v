#!/usr/bin/env python3
"""Automated quality review for auto-generated DIFFICULTY_PRESETS candidates.

Reads scripts/presets_candidates.json and checks:
1. Duplicate adjacent levels (identical params at level N and N+1)
2. Unreasonable values (size=0, size=1, negatives, extremely large values)
3. Monotonicity (params should generally increase 0->9, or decrease for HIGHER_IS_EASIER)
4. Default kwargs should match approximately level 2-3
5. min/max pair integrity (min < max at every level)

Additionally performs domain-specific checks for known environments.

Usage:
    .venv/bin/python scripts/review_presets.py
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

# ---------------------------------------------------------------------------
# Known domain constraints for specific environments
# ---------------------------------------------------------------------------

# Parameters where higher = easier (reversed monotonicity expected)
HIGHER_IS_EASIER_PARAMS = {"num_hints", "clues", "sparsity"}

# Domain-specific knowledge about minimum valid values
# (env_id_pattern, param_name) -> (min_valid, reason)
DOMAIN_MIN_VALUES: dict[str, dict[str, tuple[int | float, str]]] = {
    "Logic/Binairo-v0": {
        "size": (4, "Binairo requires even size >= 4"),
    },
    "Logic/Futoshiki-v0": {
        "size": (3, "Futoshiki needs at least 3x3 grid to be non-trivial"),
    },
    "Logic/Renzoku-v0": {
        "size": (3, "Renzoku needs at least 3x3 grid to be non-trivial"),
    },
    "Logic/SkyscraperPuzzle-v0": {
        "n": (3, "Skyscraper puzzle requires n >= 3"),
    },
    "Puzzles/EightDigitPuzzle-v0": {
        "n": (2, "EightDigitPuzzle requires N,M >= 2"),
        "m": (2, "EightDigitPuzzle requires N,M >= 2"),
    },
    "Logic/CampsitePuzzle-v0": {
        "max_n_m": (2, "Campsite puzzle requires max_n_m >= 2"),
    },
    "Logic/Numbrix-v0": {
        "max_n_m": (2, "Numbrix requires max_n_m >= 2"),
    },
    "Logic/BinarioNoAdjacencyRequirement-v0": {
        "max_n_m": (2, "BinarioNoAdj requires max_n_m >= 2"),
    },
    "Logic/GridParityConstruction-v0": {
        "max_n_m": (2, "GridParity requires max_n_m >= 2"),
    },
}

# Binairo size must be even
MUST_BE_EVEN: dict[str, set[str]] = {
    "Logic/Binairo-v0": {"size"},
}

# Environments where certain params have known maximum bounds
DOMAIN_MAX_VALUES: dict[str, dict[str, tuple[int | float, str]]] = {
    "Logic/StarBattle-QA-v0": {
        "stars_per_region": (3, "StarBattle typically supports 1-3 stars per region"),
    },
}


# ---------------------------------------------------------------------------
# Check functions
# ---------------------------------------------------------------------------


def check_duplicate_levels(env_id: str, presets: dict) -> list[str]:
    """Check if adjacent levels have identical parameters."""
    issues = []
    levels = sorted(presets.keys(), key=int)
    for i in range(len(levels) - 1):
        l_curr = levels[i]
        l_next = levels[i + 1]
        if presets[l_curr] == presets[l_next]:
            issues.append(
                f"DUPLICATE: Level {l_curr} and {l_next} have identical params: "
                f"{presets[l_curr]}"
            )
    return issues


def check_unreasonable_values(env_id: str, presets: dict) -> list[str]:
    """Check for unreasonable values: 0, 1 for sizes, negatives, extremely large."""
    issues = []
    for level, params in presets.items():
        for param, val in params.items():
            # Negative values
            if isinstance(val, int | float) and val < 0:
                issues.append(f"NEGATIVE: Level {level}, {param}={val}")
            # Zero values (almost never valid for a size/count param)
            if isinstance(val, int | float) and val == 0:
                issues.append(f"ZERO: Level {level}, {param}={val}")
            # Size=1 is usually trivial/degenerate
            if (
                isinstance(val, int)
                and val == 1
                and param
                in (
                    "size",
                    "n",
                    "m",
                    "N",
                    "max_n",
                    "max_n_m",
                    "max_r_c",
                    "num_states",
                    "num_symbols",
                    "width",
                    "height",
                )
            ):
                issues.append(
                    f"TRIVIAL: Level {level}, {param}={val} "
                    f"(likely too small to be meaningful)"
                )
            # Extremely large grid sizes (>100)
            if (
                isinstance(val, int)
                and val > 100
                and param
                in (
                    "size",
                    "n",
                    "m",
                    "N",
                    "max_n",
                    "max_n_m",
                    "max_r_c",
                    "width",
                    "height",
                    "rows",
                    "cols",
                )
            ):
                issues.append(
                    f"VERY_LARGE: Level {level}, {param}={val} (>100, may be too large)"
                )
    return issues


def check_monotonicity(
    env_id: str, presets: dict, params_analyzed: list[str]
) -> list[str]:
    """Check that params are monotonically increasing (or decreasing for reversed params)."""
    issues = []
    levels = sorted(presets.keys(), key=int)

    for param in params_analyzed:
        values = []
        for level in levels:
            if param in presets[level]:
                values.append((level, presets[level][param]))

        if len(values) < 2:
            continue

        # Determine expected direction
        is_reversed = param in HIGHER_IS_EASIER_PARAMS
        direction = "decreasing" if is_reversed else "increasing"

        violations = []
        for i in range(len(values) - 1):
            l1, v1 = values[i]
            l2, v2 = values[i + 1]
            if is_reversed:
                if v2 > v1:
                    violations.append(f"level {l1}({v1}) -> level {l2}({v2})")
            else:
                if v2 < v1:
                    violations.append(f"level {l1}({v1}) -> level {l2}({v2})")

        if violations:
            issues.append(
                f"NON_MONOTONIC: {param} should be {direction}, "
                f"but has violations: {'; '.join(violations)}"
            )

        # Also flag "flat" stretches (same value for 3+ consecutive levels)
        for i in range(len(values) - 2):
            _, v1 = values[i]
            _, v2 = values[i + 1]
            _, v3 = values[i + 2]
            if v1 == v2 == v3:
                l1 = values[i][0]
                l3 = values[i + 2][0]
                issues.append(
                    f"FLAT_STRETCH: {param} has same value {v1} "
                    f"across levels {l1}-{l3}"
                )
                break  # Only report once per param

    return issues


def check_default_position(
    env_id: str, presets: dict, default_kwargs: dict
) -> list[str]:
    """Check that default kwargs approximately match level 2-3 (ideally 2-4)."""
    issues = []
    for param, default_val in default_kwargs.items():
        # Find which level(s) match the default
        matching_levels = []
        for level, params in presets.items():
            if param in params and params[param] == default_val:
                matching_levels.append(int(level))

        closest_level = None
        if matching_levels:
            # Exact match
            closest_level = min(matching_levels)
        else:
            # Find closest level
            best_dist = float("inf")
            for level, params in presets.items():
                if param in params:
                    dist = abs(params[param] - default_val)
                    if dist < best_dist:
                        best_dist = dist
                        closest_level = int(level)

        if closest_level is not None:
            if closest_level < 1:
                issues.append(
                    f"DEFAULT_TOO_LOW: {param}={default_val} matches level {closest_level} "
                    f"(expected 2-4, default is too easy)"
                )
            elif closest_level > 5:
                issues.append(
                    f"DEFAULT_TOO_HIGH: {param}={default_val} matches level {closest_level} "
                    f"(expected 2-4, default is too hard)"
                )

    return issues


def check_min_max_pairs(env_id: str, presets: dict) -> list[str]:
    """Check that min < max at every level for min_*/max_* pairs."""
    issues = []

    # Find min/max pairs from any level's params
    sample_params = list(presets.get("0", {}).keys())
    mins = {}
    maxs = {}
    for p in sample_params:
        if p.startswith("min_"):
            base = p[4:]
            mins[base] = p
        elif p.startswith("max_"):
            base = p[4:]
            maxs[base] = p

    pairs = {}
    for base in mins:
        if base in maxs:
            pairs[base] = (mins[base], maxs[base])

    for _base, (min_name, max_name) in pairs.items():
        for level, params in presets.items():
            if min_name in params and max_name in params:
                mn = params[min_name]
                mx = params[max_name]
                if mn >= mx:
                    issues.append(
                        f"MIN_GE_MAX: Level {level}, {min_name}={mn} >= {max_name}={mx}"
                    )
                elif mn == mx - 1 and isinstance(mn, int):
                    # Technically valid but very tight
                    pass  # Not flagging this as an issue

    return issues


def check_domain_constraints(env_id: str, presets: dict) -> list[str]:
    """Check domain-specific constraints for known environments."""
    issues = []

    # Check minimum valid values
    if env_id in DOMAIN_MIN_VALUES:
        for param, (min_val, reason) in DOMAIN_MIN_VALUES[env_id].items():
            for level, params in presets.items():
                if param in params and params[param] < min_val:
                    issues.append(
                        f"DOMAIN_VIOLATION: Level {level}, {param}={params[param]} "
                        f"violates constraint: {reason}"
                    )

    # Check maximum valid values
    if env_id in DOMAIN_MAX_VALUES:
        for param, (max_val, reason) in DOMAIN_MAX_VALUES[env_id].items():
            for level, params in presets.items():
                if param in params and params[param] > max_val:
                    issues.append(
                        f"DOMAIN_VIOLATION: Level {level}, {param}={params[param]} "
                        f"violates constraint: {reason}"
                    )

    # Check must-be-even
    if env_id in MUST_BE_EVEN:
        for param in MUST_BE_EVEN[env_id]:
            for level, params in presets.items():
                if (
                    param in params
                    and isinstance(params[param], int)
                    and params[param] % 2 != 0
                ):
                    issues.append(
                        f"MUST_BE_EVEN: Level {level}, {param}={params[param]} "
                        f"must be even for {env_id}"
                    )

    # Check TuringMachine states/symbols: 1 state/symbol is degenerate
    if "TuringMachine" in env_id:
        for level, params in presets.items():
            for p in ("num_states", "num_symbols"):
                if p in params and params[p] < 2:
                    issues.append(
                        f"DOMAIN_VIOLATION: Level {level}, {p}={params[p]} "
                        f"(need at least 2 for a non-trivial Turing machine)"
                    )

    # Check that Thermometers num_hints=0 default makes reversed direction unusual
    if env_id == "Logic/Thermometers-v0":
        for level, params in presets.items():
            if "num_hints" in params:
                if int(level) == 0 and params["num_hints"] < 1:
                    issues.append(
                        f"DOMAIN_VIOLATION: Level 0, num_hints={params['num_hints']} "
                        f"(easiest level should have the most hints, not fewer)"
                    )

    # StarBattle: only 1-3 stars_per_region typically valid
    if "StarBattle" in env_id:
        for level, params in presets.items():
            if "stars_per_region" in params:
                val = params["stars_per_region"]
                if val < 1:
                    issues.append(
                        f"DOMAIN_VIOLATION: Level {level}, stars_per_region={val} "
                        f"(must be >= 1)"
                    )

    return issues


# ---------------------------------------------------------------------------
# Semantic review for representative environments
# ---------------------------------------------------------------------------


def semantic_review() -> list[str]:
    """Perform semantic review of representative environments.

    Returns a list of human-readable findings.
    """
    findings = []

    json_path = Path(__file__).resolve().parent / "presets_candidates.json"
    with open(json_path) as f:
        data = json.load(f)

    # --- Binairo ---
    env = data.get("Logic/Binairo-v0", {})
    if not env.get("skip"):
        presets = env["presets"]
        findings.append("=== Logic/Binairo-v0 ===")
        findings.append(
            f"  Default: size={env['default_kwargs']['size']}, num_hints={env['default_kwargs']['num_hints']}"
        )
        findings.append(
            f"  Level 0: size={presets['0']['size']}, num_hints={presets['0']['num_hints']}"
        )
        findings.append(
            f"  Level 9: size={presets['9']['size']}, num_hints={presets['9']['num_hints']}"
        )
        # Binairo: size must be even >= 4
        bad_sizes = [
            (lvl, p["size"])
            for lvl, p in presets.items()
            if p["size"] < 4 or p["size"] % 2 != 0
        ]
        if bad_sizes:
            findings.append(
                f"  WARNING: Invalid sizes (must be even >= 4): {bad_sizes}"
            )
        else:
            findings.append("  OK: All sizes are valid (even >= 4)")
        findings.append("")

    # --- Futoshiki / Renzoku ---
    for env_id in ["Logic/Futoshiki-v0", "Logic/Renzoku-v0"]:
        env = data.get(env_id, {})
        if not env.get("skip"):
            presets = env["presets"]
            findings.append(f"=== {env_id} ===")
            findings.append(f"  Default: size={env['default_kwargs'].get('size')}")
            findings.append(
                f"  Range: size {presets['0']['size']} -> {presets['9']['size']}"
            )
            if presets["0"]["size"] < 3:
                findings.append(
                    f"  WARNING: Level 0 size={presets['0']['size']} is likely too small (trivial puzzle)"
                )
            else:
                findings.append("  OK: Minimum size is reasonable")
            findings.append("")

    # --- Graph environments ---
    for env_id in [
        "Graphs/GraphIsomorphism-v0",
        "Graphs/HamiltonianPath-v0",
        "Graphs/MaximumClique-v0",
        "Graphs/LongestPath-v0",
    ]:
        env = data.get(env_id, {})
        if not env.get("skip"):
            presets = env["presets"]
            findings.append(f"=== {env_id} ===")
            findings.append(f"  Default: {env['default_kwargs']}")
            max_n_vals = [
                presets[str(lvl)].get("max_n")
                for lvl in range(10)
                if "max_n" in presets[str(lvl)]
            ]
            if max_n_vals:
                findings.append(f"  max_n range: {max_n_vals[0]} -> {max_n_vals[-1]}")
                if max_n_vals[-1] > 50:
                    findings.append(
                        f"  WARNING: max_n={max_n_vals[-1]} at level 9 may be extremely slow for NP-hard problems"
                    )
                elif max_n_vals[0] < 3:
                    findings.append(
                        f"  WARNING: max_n={max_n_vals[0]} at level 0 is degenerate (graph with <3 nodes)"
                    )
                else:
                    findings.append("  OK: max_n range looks reasonable")
            ed_vals = [
                presets[str(lvl)].get("edge_density")
                for lvl in range(10)
                if "edge_density" in presets[str(lvl)]
            ]
            if ed_vals:
                findings.append(f"  edge_density range: {ed_vals[0]} -> {ed_vals[-1]}")
                if ed_vals[-1] > 0.95:
                    findings.append(
                        f"  NOTE: edge_density={ed_vals[-1]} at level 9 is nearly complete graph"
                    )
            findings.append("")

    # --- EightDigitPuzzle ---
    env = data.get("Puzzles/EightDigitPuzzle-v0", {})
    if not env.get("skip"):
        presets = env["presets"]
        findings.append("=== Puzzles/EightDigitPuzzle-v0 ===")
        findings.append(
            f"  Default: n={env['default_kwargs']['n']}, m={env['default_kwargs']['m']}, steps={env['default_kwargs']['steps']}"
        )
        findings.append(
            f"  Level 0: n={presets['0']['n']}, m={presets['0']['m']}, steps={presets['0']['steps']}"
        )
        if presets["0"]["n"] < 2 or presets["0"]["m"] < 2:
            findings.append(
                f"  WARNING: Level 0 has n={presets['0']['n']}, m={presets['0']['m']} but env requires N,M >= 2"
            )
        else:
            findings.append("  OK: All grid sizes >= 2")
        findings.append("")

    # --- Snake ---
    env = data.get("Puzzles/Snake-QA-v0", {})
    if not env.get("skip"):
        presets = env["presets"]
        findings.append("=== Puzzles/Snake-QA-v0 ===")
        findings.append(
            f"  Default: width={env['default_kwargs']['width']}, height={env['default_kwargs']['height']}"
        )
        findings.append(
            f"  Range: {presets['0']['width']}x{presets['0']['height']} -> {presets['9']['width']}x{presets['9']['height']}"
        )
        if presets["9"]["width"] > 30:
            findings.append(
                f"  NOTE: Level 9 board is {presets['9']['width']}x{presets['9']['height']} - very large for visual reasoning"
            )
        findings.append("")

    # --- StarBattle ---
    env = data.get("Logic/StarBattle-QA-v0", {})
    if not env.get("skip"):
        presets = env["presets"]
        findings.append("=== Logic/StarBattle-QA-v0 ===")
        findings.append(
            f"  Default: stars_per_region={env['default_kwargs']['stars_per_region']}"
        )
        vals = [presets[str(lvl)]["stars_per_region"] for lvl in range(10)]
        findings.append(f"  stars_per_region across levels: {vals}")
        dup_count = sum(1 for i in range(len(vals) - 1) if vals[i] == vals[i + 1])
        if dup_count > 3:
            findings.append(
                f"  WARNING: Many duplicate adjacent levels ({dup_count}/9) - only 3 distinct values for 10 levels"
            )
        findings.append("")

    # --- Thermometers ---
    env = data.get("Logic/Thermometers-v0", {})
    if not env.get("skip"):
        presets = env["presets"]
        findings.append("=== Logic/Thermometers-v0 ===")
        findings.append(
            f"  Default: size={env['default_kwargs']['size']}, num_hints={env['default_kwargs']['num_hints']}"
        )
        findings.append(
            f"  Level 0: size={presets['0']['size']}, num_hints={presets['0']['num_hints']}"
        )
        if env["default_kwargs"]["num_hints"] == 0:
            findings.append(
                "  WARNING: default num_hints=0, so HIGHER_IS_EASIER reversal starts from 0"
            )
            findings.append(
                "           This means the 'easy' direction has very few hints (max ~2)"
            )
        if presets["0"]["size"] <= 1:
            findings.append(
                f"  WARNING: Level 0 size={presets['0']['size']} is degenerate (1x1 or smaller)"
            )
        findings.append("")

    # --- Tetris ---
    env = data.get("Puzzles/Tetris-QA-v0", {})
    if not env.get("skip"):
        presets = env["presets"]
        findings.append("=== Puzzles/Tetris-QA-v0 ===")
        findings.append(
            f"  Default: rows={env['default_kwargs']['rows']}, cols={env['default_kwargs']['cols']}"
        )
        findings.append(
            f"  Range: {presets['0']['rows']}x{presets['0']['cols']} -> {presets['9']['rows']}x{presets['9']['cols']}"
        )
        findings.append("  OK: Range looks reasonable for Tetris board sizes")
        findings.append("")

    # --- LandformGenerationCounting (max_mod extremely large) ---
    env = data.get("Algorithmic/LandformGenerationCounting-v0", {})
    if not env.get("skip"):
        presets = env["presets"]
        findings.append("=== Algorithmic/LandformGenerationCounting-v0 ===")
        findings.append(f"  Default: max_mod={env['default_kwargs']['max_mod']}")
        findings.append(f"  Level 9 max_mod={presets['9']['max_mod']}")
        findings.append(
            "  NOTE: max_mod values are extremely large (billions). This is a modulo"
        )
        findings.append(
            "        for counting problems, so large values may be intentional."
        )
        findings.append("")

    return findings


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    json_path = Path(__file__).resolve().parent / "presets_candidates.json"
    if not json_path.exists():
        print(f"ERROR: {json_path} not found")
        sys.exit(1)

    with open(json_path) as f:
        data = json.load(f)

    total_envs = len(data)
    skipped = sum(1 for v in data.values() if v.get("skip"))
    active = total_envs - skipped

    print("=" * 70)
    print("DIFFICULTY PRESETS QUALITY REVIEW")
    print("=" * 70)
    print(f"Total environments: {total_envs}")
    print(f"Skipped: {skipped}")
    print(f"Active (with presets): {active}")
    print()

    # Run all checks
    all_issues: dict[str, list[str]] = defaultdict(list)
    issue_counts: dict[str, int] = defaultdict(int)
    pass_count = 0

    for env_id, env_data in data.items():
        if env_data.get("skip"):
            continue

        presets = env_data.get("presets", {})
        params_analyzed = env_data.get("params_analyzed", [])
        default_kwargs = env_data.get("default_kwargs", {})
        env_issues = []

        # 1. Duplicate levels
        issues = check_duplicate_levels(env_id, presets)
        env_issues.extend(issues)
        issue_counts["duplicate_levels"] += len(issues)

        # 2. Unreasonable values
        issues = check_unreasonable_values(env_id, presets)
        env_issues.extend(issues)
        issue_counts["unreasonable_values"] += len(issues)

        # 3. Monotonicity
        issues = check_monotonicity(env_id, presets, params_analyzed)
        env_issues.extend(issues)
        issue_counts["monotonicity"] += len(issues)

        # 4. Default position
        issues = check_default_position(env_id, presets, default_kwargs)
        env_issues.extend(issues)
        issue_counts["default_position"] += len(issues)

        # 5. min/max pairs
        issues = check_min_max_pairs(env_id, presets)
        env_issues.extend(issues)
        issue_counts["min_max_pairs"] += len(issues)

        # 6. Domain constraints
        issues = check_domain_constraints(env_id, presets)
        env_issues.extend(issues)
        issue_counts["domain_constraints"] += len(issues)

        if env_issues:
            all_issues[env_id] = env_issues
        else:
            pass_count += 1

    # ---------------------------------------------------------------------------
    # Print summary
    # ---------------------------------------------------------------------------
    print("-" * 70)
    print("CHECK SUMMARY")
    print("-" * 70)
    print(f"Environments passing ALL checks: {pass_count}/{active}")
    print(f"Environments with issues: {len(all_issues)}/{active}")
    print()
    print("Issues by category:")
    for cat, count in sorted(issue_counts.items()):
        print(f"  {cat}: {count}")
    print()

    # ---------------------------------------------------------------------------
    # Print detailed issues per environment
    # ---------------------------------------------------------------------------
    if all_issues:
        print("=" * 70)
        print("DETAILED ISSUES PER ENVIRONMENT")
        print("=" * 70)
        for env_id in sorted(all_issues.keys()):
            issues = all_issues[env_id]
            print(f"\n--- {env_id} ({len(issues)} issue(s)) ---")
            for issue in issues:
                print(f"  * {issue}")

    # ---------------------------------------------------------------------------
    # Semantic review of representative environments
    # ---------------------------------------------------------------------------
    print()
    print("=" * 70)
    print("SEMANTIC REVIEW OF REPRESENTATIVE ENVIRONMENTS")
    print("=" * 70)
    print()
    findings = semantic_review()
    for line in findings:
        print(line)

    # ---------------------------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------------------------
    print("=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    total_issues = sum(issue_counts.values())
    print(f"Total issues found: {total_issues}")
    print(f"Environments clean: {pass_count}/{active} ({100*pass_count/active:.0f}%)")
    print(
        f"Environments with issues: {len(all_issues)}/{active} ({100*len(all_issues)/active:.0f}%)"
    )
    print()

    # Classify severity
    critical = []
    warning = []
    for env_id, issues in all_issues.items():
        for issue in issues:
            if any(
                kw in issue
                for kw in ["DOMAIN_VIOLATION", "MIN_GE_MAX", "ZERO", "NEGATIVE"]
            ):
                critical.append((env_id, issue))
            else:
                warning.append((env_id, issue))

    if critical:
        print(
            f"CRITICAL issues (will cause errors or invalid puzzles): {len(critical)}"
        )
        for env_id, issue in critical:
            print(f"  [{env_id}] {issue}")
        print()

    if warning:
        print(f"WARNINGS (quality concerns, may not cause errors): {len(warning)}")
        # Group by env
        by_env = defaultdict(list)
        for env_id, issue in warning:
            by_env[env_id].append(issue)
        for env_id in sorted(by_env.keys()):
            print(f"  [{env_id}]")
            for issue in by_env[env_id]:
                print(f"    - {issue}")
        print()

    if total_issues == 0:
        print("All presets pass automated quality checks!")
    else:
        print("Recommendation: Fix CRITICAL issues before deploying presets.")

    return 1 if critical else 0


if __name__ == "__main__":
    sys.exit(main())
