"""Write DIFFICULTY_PRESETS into each environment class file.

Reads the fixed presets_candidates.json and inserts a DIFFICULTY_PRESETS
ClassVar into each non-skipped environment class, right after the class
docstring (before any method definitions or other class body).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
PRESETS_PATH = ROOT / "scripts" / "presets_candidates.json"
INIT_PATH = ROOT / "gym_v" / "envs" / "__init__.py"


def build_entry_point_map() -> dict[str, str]:
    """Parse __init__.py to build env_id -> entry_point mapping."""
    content = INIT_PATH.read_text()
    pattern = r'register\(\s*id="([^"]+)",\s*entry_point="([^"]+)"'
    return dict(re.findall(pattern, content))


def entry_point_to_path_and_class(entry_point: str) -> tuple[Path, str]:
    """Convert 'gym_v.envs.foo.bar:BazEnv' to (Path, 'BazEnv')."""
    module_part, class_name = entry_point.split(":")
    rel_path = module_part.replace(".", "/") + ".py"
    return ROOT / rel_path, class_name


def format_value(v) -> str:
    """Format a Python value for source code."""
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, int):
        return repr(v)
    if isinstance(v, str):
        return repr(v)
    return repr(v)


def build_presets_source(presets: dict[str, dict]) -> str:
    """Build the DIFFICULTY_PRESETS source code block."""
    lines = ["    DIFFICULTY_PRESETS: ClassVar[dict[int, dict]] = {"]
    for level in sorted(presets.keys(), key=int):
        params = presets[level]
        param_strs = [f'"{k}": {format_value(v)}' for k, v in params.items()]
        lines.append(f"        {int(level)}: {{{', '.join(param_strs)}}},")
    lines.append("    }")
    return "\n".join(lines)


def ensure_future_annotations(content: str) -> str:
    """Add 'from __future__ import annotations' if not present."""
    if "from __future__ import annotations" in content:
        return content
    # Add at the very top, after any module docstring
    # Find the first non-docstring, non-comment line
    lines = content.split("\n")
    insert_idx = 0
    # Skip leading docstring if any
    if lines and lines[0].startswith('"""'):
        # Find closing """
        if '"""' in lines[0][3:]:
            insert_idx = 1
        else:
            for i in range(1, len(lines)):
                if '"""' in lines[i]:
                    insert_idx = i + 1
                    break
    elif lines and lines[0].startswith("'"):
        if "'''" in lines[0][3:]:
            insert_idx = 1
        else:
            for i in range(1, len(lines)):
                if "'''" in lines[i]:
                    insert_idx = i + 1
                    break
    lines.insert(insert_idx, "from __future__ import annotations\n")
    return "\n".join(lines)


def ensure_classvar_import(content: str) -> str:
    """Add ClassVar to typing imports if not present."""
    if "ClassVar" in content:
        return content
    # Try to add to existing 'from typing import ...' line
    match = re.search(r"from typing import (.+)", content)
    if match:
        imports = match.group(1).strip()
        new_imports = f"ClassVar, {imports}"
        content = content.replace(
            f"from typing import {imports}",
            f"from typing import {new_imports}",
        )
    else:
        # Add a new import line after 'from __future__ import annotations'
        content = content.replace(
            "from __future__ import annotations",
            "from __future__ import annotations\n\nfrom typing import ClassVar",
        )
    return content


def insert_presets_into_class(
    content: str, class_name: str, presets_source: str
) -> str:
    """Insert DIFFICULTY_PRESETS after the class docstring."""
    # If already has DIFFICULTY_PRESETS, replace it
    if "DIFFICULTY_PRESETS" in content:
        # Replace existing DIFFICULTY_PRESETS block
        pattern = r"    DIFFICULTY_PRESETS:.*?\n    \}"
        content = re.sub(pattern, presets_source, content, count=1, flags=re.DOTALL)
        return content

    # Find the class definition
    class_pattern = rf"class {re.escape(class_name)}\b[^\n]*:\n"
    class_match = re.search(class_pattern, content)
    if not class_match:
        raise ValueError(f"Could not find class {class_name}")

    class_start = class_match.end()

    # Find the end of the class docstring (if any) and any class-level attributes
    # We need to find the right insertion point: after docstring + any existing
    # class-level attributes (like Meta comments), before __init__ or other methods
    remaining = content[class_start:]

    # Skip: comment lines starting with #, blank lines, and the docstring
    lines = remaining.split("\n")
    insert_offset = 0
    i = 0

    # Skip comment lines (like # Meta: ...)
    while i < len(lines) and lines[i].strip().startswith("#"):
        insert_offset += len(lines[i]) + 1
        i += 1

    # Skip docstring
    if i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith('"""') or stripped.startswith("'''"):
            quote = stripped[:3]
            if stripped.count(quote) >= 2 and len(stripped) > 3:
                # Single-line docstring
                insert_offset += len(lines[i]) + 1
                i += 1
            else:
                # Multi-line docstring
                insert_offset += len(lines[i]) + 1
                i += 1
                while i < len(lines) and quote not in lines[i]:
                    insert_offset += len(lines[i]) + 1
                    i += 1
                if i < len(lines):
                    insert_offset += len(lines[i]) + 1
                    i += 1

    # Skip blank lines after docstring
    while i < len(lines) and lines[i].strip() == "":
        insert_offset += len(lines[i]) + 1
        i += 1

    # Now insert the presets before whatever comes next
    insertion_point = class_start + insert_offset
    content = (
        content[:insertion_point] + presets_source + "\n\n" + content[insertion_point:]
    )
    return content


def main():
    with open(PRESETS_PATH) as f:
        all_presets = json.load(f)

    ep_map = build_entry_point_map()

    success = 0
    skipped = 0
    errors = []

    for env_id, entry in all_presets.items():
        if entry.get("skip", False):
            skipped += 1
            continue

        presets = entry.get("presets", {})
        if not presets:
            skipped += 1
            continue

        if env_id not in ep_map:
            errors.append(f"{env_id}: not found in registry")
            continue

        entry_point = ep_map[env_id]
        file_path, class_name = entry_point_to_path_and_class(entry_point)

        if not file_path.exists():
            errors.append(f"{env_id}: file {file_path} not found")
            continue

        content = file_path.read_text()
        presets_source = build_presets_source(presets)

        try:
            content = ensure_future_annotations(content)
            content = ensure_classvar_import(content)
            content = insert_presets_into_class(content, class_name, presets_source)
            file_path.write_text(content)
            success += 1
            print(f"  OK: {env_id} -> {class_name}")
        except Exception as e:
            errors.append(f"{env_id}: {e}")

    print(f"\nDone: {success} written, {skipped} skipped, {len(errors)} errors")
    if errors:
        print("\nErrors:")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
