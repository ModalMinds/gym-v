#!/usr/bin/env python3
"""Generate comprehensive HTML report showing ALL environments at ALL difficulty levels."""

import base64
import importlib
import io
from pathlib import Path

from PIL import Image


def image_to_base64(img: Image.Image, max_size: int = 250) -> str:
    """Convert PIL Image to base64 string, resizing if needed."""
    if img.width > max_size or img.height > max_size:
        ratio = min(max_size / img.width, max_size / img.height)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode()


def get_difficulty_mapping(
    get_controller_func, env_class_name: str, difficulties: list[int]
) -> dict:
    """Extract difficulty mapping information from a controller."""
    mapping_info = {
        "parameters": {},
        "min_difficulty": min(difficulties),
        "max_difficulty": max(difficulties),
    }

    try:
        for diff in difficulties:
            # Get controller instance for this difficulty
            ctrl = get_controller_func(env_class_name, diff)
            params = ctrl.get_parameters()
            for key, value in params.items():
                if key not in mapping_info["parameters"]:
                    mapping_info["parameters"][key] = {
                        "values": {},
                        "type": type(value).__name__,
                    }
                mapping_info["parameters"][key]["values"][diff] = value
    except Exception as e:
        mapping_info["error"] = str(e)

    return mapping_info


def format_mapping_table(mapping_info: dict) -> str:
    """Format difficulty mapping as HTML table."""
    if "error" in mapping_info:
        return f'<div class="mapping-error">Error: {mapping_info["error"]}</div>'

    if not mapping_info["parameters"]:
        return '<div class="mapping-none">No parameters mapped (uses defaults)</div>'

    html = '<table class="mapping-table">'
    html += "<thead><tr><th>Parameter</th><th>Type</th>"

    all_diffs = set()
    for param_info in mapping_info["parameters"].values():
        all_diffs.update(param_info["values"].keys())
    sorted_diffs = sorted(all_diffs)

    for diff in sorted_diffs:
        html += f"<th>D={diff}</th>"
    html += "</tr></thead><tbody>"

    for param_name, param_info in mapping_info["parameters"].items():
        html += f'<tr><td class="param-name">{param_name}</td>'
        html += f'<td class="param-type">{param_info["type"]}</td>'

        values = param_info["values"]
        prev_val = None
        for diff in sorted_diffs:
            val = values.get(diff, "N/A")
            if isinstance(val, float):
                val_str = f"{val:.2f}"
            elif isinstance(val, dict):
                val_str = "{...}"
            elif isinstance(val, list):
                val_str = f"[{len(val)}]"
            else:
                val_str = str(val)

            changed = prev_val is not None and val != prev_val
            cell_class = "changed" if changed else ""
            html += f'<td class="{cell_class}">{val_str}</td>'
            prev_val = val

        html += "</tr>"

    html += "</tbody></table>"
    return html


# Environments to exclude from the report
EXCLUDED_ENVS = {
    "RLVEColoringCountingEnv",  # User requested removal
}


def discover_all_environments() -> list[tuple[str, str, str, list[int]]]:
    """Dynamically discover ALL environments that have difficulty support."""
    import os

    # Environment categories to scan
    categories = [
        ("rlve", "gym_v.envs.rlve", "gym_v/envs/rlve"),
        ("gamerl", "gym_v.envs.gamerl", "gym_v/envs/gamerl"),
        ("reasongym", "gym_v.envs.reasongym", "gym_v/envs/reasongym"),
        ("vgrp", "gym_v.envs.vgrp", "gym_v/envs/vgrp"),
        ("sphinx", "gym_v.envs.sphinx", "gym_v/envs/sphinx"),
    ]

    environments = []

    for category, module_prefix, dir_path in categories:
        ctrl_module_path = f"{module_prefix}.parameter_controllers"

        # Try to import controller module
        try:
            ctrl_module = importlib.import_module(ctrl_module_path)
            get_controller = getattr(ctrl_module, "get_controller_for_env", None)
            if get_controller is None:
                print(f"Warning: No get_controller_for_env in {ctrl_module_path}")
                continue
        except ImportError as e:
            print(f"Warning: Could not import {ctrl_module_path}: {e}")
            continue

        # Scan python files in the directory
        if not os.path.exists(dir_path):
            continue

        for filename in os.listdir(dir_path):
            if (
                not filename.endswith(".py")
                or filename.startswith("_")
                or filename == "parameter_controllers.py"
            ):
                continue

            module_name = filename[:-3]  # Remove .py
            env_module_path = f"{module_prefix}.{module_name}"

            try:
                module = importlib.import_module(env_module_path)
            except ImportError:
                continue

            # Find all Env classes in the module
            for name in dir(module):
                if not name.endswith("Env"):
                    continue
                if name == "Env":  # Skip base class
                    continue
                if name in EXCLUDED_ENVS:
                    continue

                obj = getattr(module, name)
                if not isinstance(obj, type):
                    continue

                # Skip if it's defined in a different module (imported)
                if obj.__module__ != env_module_path:
                    continue

                # Check if this env has difficulty parameter
                try:
                    import inspect

                    sig = inspect.signature(obj.__init__)
                    if "difficulty" not in sig.parameters:
                        continue
                except Exception:
                    continue

                # Determine difficulty range
                if category in ["vgrp", "sphinx"]:
                    difficulties = list(range(0, 6))
                else:
                    difficulties = list(range(0, 11, 2))

                environments.append(
                    (env_module_path, name, ctrl_module_path, difficulties)
                )

    return environments


def generate_report():
    """Generate comprehensive HTML report for all environments at all difficulty levels."""

    print("Discovering all environments...")
    environments = discover_all_environments()
    print(f"Found {len(environments)} environments")

    html_parts = []
    html_parts.append("""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Full Environment Difficulty Report</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 0; padding: 20px; background: #1a1a2e; color: #eee;
        }
        h1 { text-align: center; color: #00d4ff; margin-bottom: 10px; }
        .subtitle { text-align: center; color: #888; margin-bottom: 30px; }

        .nav {
            position: sticky; top: 0; background: #16213e;
            padding: 15px; border-radius: 10px; margin-bottom: 20px;
            z-index: 100; box-shadow: 0 4px 20px rgba(0,0,0,0.5);
            max-height: 200px; overflow-y: auto;
        }
        .nav-title { font-weight: bold; color: #00d4ff; margin-bottom: 10px; }
        .nav-section { margin-bottom: 10px; }
        .nav-section-title { color: #f39c12; font-size: 0.9em; margin-bottom: 5px; }
        .nav-links { display: flex; flex-wrap: wrap; gap: 5px; }
        .nav-links a {
            color: #7ec8e3; text-decoration: none; padding: 3px 8px;
            background: #0f3460; border-radius: 10px; font-size: 0.75em;
            transition: all 0.2s;
        }
        .nav-links a:hover { background: #00d4ff; color: #000; }

        .category {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 15px 25px; border-radius: 10px; margin: 30px 0 20px;
            font-size: 1.4em; font-weight: bold;
        }

        .env-section {
            background: #16213e; border-radius: 15px;
            padding: 20px; margin-bottom: 25px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }
        .env-header {
            display: flex; justify-content: space-between; align-items: center;
            margin-bottom: 15px; flex-wrap: wrap; gap: 10px;
        }
        .env-name { font-size: 1.3em; font-weight: bold; color: #00d4ff; }
        .env-stats {
            display: flex; gap: 10px; font-size: 0.85em; color: #888;
        }
        .env-stats span {
            background: #0f3460; padding: 4px 10px; border-radius: 12px;
        }

        .mapping-section {
            background: #0f3460; border-radius: 10px; padding: 12px;
            margin-bottom: 15px; border-left: 4px solid #00d4ff;
        }
        .mapping-title {
            font-weight: bold; color: #00d4ff; margin-bottom: 8px;
            font-size: 1em;
        }
        .mapping-table {
            width: 100%; border-collapse: collapse; font-size: 0.8em;
        }
        .mapping-table th, .mapping-table td {
            padding: 6px 8px; text-align: left; border-bottom: 1px solid #1a1a2e;
        }
        .mapping-table th {
            background: #1a1a2e; color: #7ec8e3; font-weight: bold;
        }
        .mapping-table td { color: #ccc; }
        .mapping-table td.param-name { color: #f39c12; font-weight: bold; }
        .mapping-table td.param-type { color: #888; font-style: italic; font-size: 0.9em; }
        .mapping-table td.changed {
            background: #27ae6033; color: #2ecc71; font-weight: bold;
        }
        .mapping-error { color: #e74c3c; font-size: 0.85em; }
        .mapping-none { color: #888; font-style: italic; font-size: 0.85em; }

        .difficulty-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
            gap: 12px;
        }
        .diff-card {
            background: #0f3460; border-radius: 10px; padding: 12px;
            border: 2px solid transparent;
            transition: all 0.3s;
        }
        .diff-card:hover { border-color: #00d4ff; transform: translateY(-2px); }
        .diff-card.error { border-color: #e74c3c; }

        .diff-header {
            display: flex; justify-content: space-between; align-items: center;
            margin-bottom: 10px;
        }
        .diff-level {
            font-weight: bold; font-size: 1em;
            padding: 3px 10px; border-radius: 15px;
        }
        .diff-level.d0 { background: #27ae60; color: #fff; }
        .diff-level.d1, .diff-level.d2 { background: #2ecc71; color: #fff; }
        .diff-level.d3, .diff-level.d4 { background: #f39c12; color: #fff; }
        .diff-level.d5, .diff-level.d6 { background: #e67e22; color: #fff; }
        .diff-level.d7, .diff-level.d8 { background: #e74c3c; color: #fff; }
        .diff-level.d9, .diff-level.d10 { background: #c0392b; color: #fff; }

        .reward-badge {
            padding: 3px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold;
        }
        .reward-1 { background: #27ae60; color: #fff; }
        .reward-0 { background: #e74c3c; color: #fff; }

        .img-container {
            background: #1a1a2e; border-radius: 6px; padding: 6px;
            margin-bottom: 10px; text-align: center;
        }
        .img-container img {
            max-width: 100%; max-height: 180px; border-radius: 4px;
        }

        .info-row {
            font-size: 0.8em;
        }
        .info-label {
            color: #7ec8e3; font-weight: bold;
            text-transform: uppercase; font-size: 0.7em;
        }
        .info-value {
            background: #1a1a2e; padding: 5px 8px; border-radius: 5px;
            max-height: 60px; overflow-y: auto;
            font-family: 'Monaco', monospace; font-size: 0.8em;
            white-space: pre-wrap; word-break: break-all;
            margin-top: 3px;
        }

        .params-badge {
            display: inline-block; background: #1a1a2e; padding: 2px 6px;
            border-radius: 8px; font-size: 0.7em; margin: 1px;
            color: #7ec8e3;
        }
        .params-row { margin-bottom: 6px; }

        .error-msg {
            background: #e74c3c33; border: 1px solid #e74c3c;
            padding: 8px; border-radius: 6px; font-size: 0.8em;
            color: #e74c3c;
        }

        .stats-bar {
            background: #16213e; padding: 20px; border-radius: 10px;
            margin-bottom: 20px; display: flex; gap: 30px; flex-wrap: wrap;
            justify-content: center;
        }
        .stat-item { text-align: center; }
        .stat-value { font-size: 2em; font-weight: bold; color: #00d4ff; }
        .stat-label { color: #888; font-size: 0.9em; }

        footer { text-align: center; color: #555; margin-top: 40px; padding: 20px; }
    </style>
</head>
<body>
    <h1>Full Environment Difficulty Report</h1>
    <p class="subtitle">ALL environments across ALL difficulty levels with parameter mapping</p>
""")

    # Group environments by category
    env_by_category = {}
    for env_module, class_name, ctrl_module, diffs in environments:
        category = env_module.split(".")[2]
        if category not in env_by_category:
            env_by_category[category] = []
        env_by_category[category].append((env_module, class_name, ctrl_module, diffs))

    total_envs = len(environments)
    total_tests = sum(len(diffs) for _, _, _, diffs in environments)

    html_parts.append(f"""
    <div class="stats-bar">
        <div class="stat-item">
            <div class="stat-value">{total_envs}</div>
            <div class="stat-label">Environments</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{total_tests}</div>
            <div class="stat-label">Total Tests</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{len(env_by_category)}</div>
            <div class="stat-label">Categories</div>
        </div>
    </div>
""")

    # Navigation
    html_parts.append('    <div class="nav">\n')
    html_parts.append('        <div class="nav-title">Quick Navigation</div>\n')

    category_names = {
        "rlve": "RLVE",
        "gamerl": "GameRL",
        "reasongym": "ReasoningGym",
        "vgrp": "VGRP",
        "sphinx": "Sphinx",
    }

    for category, envs in env_by_category.items():
        html_parts.append('        <div class="nav-section">\n')
        html_parts.append(
            f'            <div class="nav-section-title">{category_names.get(category, category)} ({len(envs)})</div>\n'
        )
        html_parts.append('            <div class="nav-links">\n')
        for _, class_name, _, _ in envs:
            short_name = (
                class_name.replace("Env", "")
                .replace("RLVE", "")
                .replace("GameRL", "")
                .replace("ReasoningGym", "")
                .replace("VGRP", "")
                .replace("Sphinx", "")
                .replace("QA", "")
            )
            if len(short_name) > 20:
                short_name = short_name[:18] + ".."
            html_parts.append(
                f'                <a href="#{class_name}">{short_name}</a>\n'
            )
        html_parts.append("            </div>\n")
        html_parts.append("        </div>\n")

    html_parts.append("    </div>\n")

    # Process each category
    success_count = 0
    error_count = 0

    for category, envs in env_by_category.items():
        category_display = {
            "rlve": "RLVE Environments",
            "gamerl": "GameRL Environments",
            "reasongym": "ReasoningGym Environments",
            "vgrp": "VGRP Environments",
            "sphinx": "Sphinx Environments",
        }.get(category, category.upper())

        html_parts.append(
            f'    <div class="category">{category_display} ({len(envs)})</div>\n'
        )

        for env_module_path, class_name, ctrl_module_path, difficulties in envs:
            # Get controller and mapping info
            try:
                ctrl_module = importlib.import_module(ctrl_module_path)
                get_controller = ctrl_module.get_controller_for_env
                # Get a sample controller instance to get its class name
                sample_ctrl = get_controller(class_name, 0)
                controller_name = type(sample_ctrl).__name__
                mapping_info = get_difficulty_mapping(
                    get_controller, class_name, difficulties
                )
                mapping_html = format_mapping_table(mapping_info)
            except Exception as e:
                mapping_html = f'<div class="mapping-error">Could not load controller: {str(e)[:80]}</div>'
                controller_name = "Unknown"
                mapping_info = {"parameters": {}}
                get_controller = None

            html_parts.append(f'    <div class="env-section" id="{class_name}">\n')
            html_parts.append('        <div class="env-header">\n')
            html_parts.append(f'            <div class="env-name">{class_name}</div>\n')
            html_parts.append('            <div class="env-stats">\n')
            html_parts.append(
                f"                <span>D: {min(difficulties)}-{max(difficulties)}</span>\n"
            )
            html_parts.append(f"                <span>{controller_name}</span>\n")
            html_parts.append("            </div>\n")
            html_parts.append("        </div>\n")

            html_parts.append(f"""        <div class="mapping-section">
            <div class="mapping-title">Difficulty → Parameter Mapping</div>
            {mapping_html}
        </div>
""")

            html_parts.append('        <div class="difficulty-grid">\n')

            for diff in difficulties:
                diff_class = f"d{min(diff, 10)}"

                try:
                    module = importlib.import_module(env_module_path)
                    env_class = getattr(module, class_name)

                    # Create environment with just difficulty - controller handles params internally
                    env = env_class(difficulty=diff)

                    obs_dict, info_dict = env.reset(seed=42)
                    agent_id = next(iter(obs_dict.keys()))
                    obs = obs_dict[agent_id]
                    info = info_dict[agent_id]

                    # Get current params from controller
                    try:
                        if get_controller is not None:
                            ctrl_instance = get_controller(class_name, diff)
                            current_params = ctrl_instance.get_parameters()
                        else:
                            current_params = {}
                        params_html = '<div class="params-row">'
                        for k, v in list(current_params.items())[
                            :3
                        ]:  # Show first 3 params
                            if isinstance(v, dict):
                                v_str = "{..}"
                            elif isinstance(v, float):
                                v_str = f"{v:.1f}"
                            else:
                                v_str = str(v)[:10]
                            params_html += (
                                f'<span class="params-badge">{k}={v_str}</span>'
                            )
                        params_html += "</div>"
                    except:
                        params_html = ""

                    # Get image
                    img = obs.image
                    img_html = ""
                    if img is not None:
                        if isinstance(img, list):
                            img = img[0] if img else None
                        if img is not None:
                            img_b64 = image_to_base64(img)
                            img_html = f'<div class="img-container"><img src="data:image/png;base64,{img_b64}" alt="D{diff}"></div>'

                    # Oracle answer
                    oracle_answer = str(info.get("oracle_answer", "N/A"))
                    if len(oracle_answer) > 80:
                        oracle_answer = oracle_answer[:80] + "..."

                    # Test reward
                    reward_html = ""
                    try:
                        oracle_full = info.get("oracle_answer", "")
                        if oracle_full:
                            _, rewards, _, _, _ = env.step({agent_id: str(oracle_full)})
                            reward = rewards[agent_id]
                            reward_class = "reward-1" if reward > 0 else "reward-0"
                            reward_html = f'<span class="reward-badge {reward_class}">R={reward:.1f}</span>'
                            success_count += 1
                    except Exception:
                        reward_html = '<span class="reward-badge reward-0">R=?</span>'

                    html_parts.append(f"""            <div class="diff-card">
                <div class="diff-header">
                    <span class="diff-level {diff_class}">D={diff}</span>
                    {reward_html}
                </div>
                {params_html}
                {img_html}
                <div class="info-row">
                    <span class="info-label">Answer</span>
                    <div class="info-value">{oracle_answer}</div>
                </div>
            </div>
""")

                except Exception as e:
                    error_count += 1
                    error_msg = f"{type(e).__name__}: {str(e)[:80]}"
                    html_parts.append(f"""            <div class="diff-card error">
                <div class="diff-header">
                    <span class="diff-level {diff_class}">D={diff}</span>
                    <span class="reward-badge reward-0">ERR</span>
                </div>
                <div class="error-msg">{error_msg}</div>
            </div>
""")

            html_parts.append("        </div>\n")
            html_parts.append("    </div>\n")

            param_count = len(mapping_info.get("parameters", {}))
            print(f"  {class_name}: {len(difficulties)} levels, {param_count} params")

    html_parts.append(f"""
    <footer>
        Generated by gym-v full difficulty report<br>
        Total: {total_envs} environments, {total_tests} tests<br>
        Success: {success_count} | Errors: {error_count}
    </footer>
</body>
</html>
""")

    output_path = Path(__file__).parent / "difficulty_report_full.html"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("".join(html_parts))

    print(f"\n{'='*60}")
    print(f"Report: {output_path}")
    print(f"Environments: {total_envs} | Tests: {total_tests}")
    print(f"Success: {success_count} | Errors: {error_count}")
    return output_path


if __name__ == "__main__":
    generate_report()
