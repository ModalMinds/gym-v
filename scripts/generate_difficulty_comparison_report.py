#!/usr/bin/env python3
"""Generate HTML report comparing difficulty levels for all environments.

This script creates a visual comparison report showing how difficulty affects
each environment's parameters and rendered output.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import traceback
from typing import Any

from PIL import Image


@dataclass
class DifficultyComparison:
    """Stores comparison data for one environment."""

    env_name: str
    domain: str
    difficulty_low: int
    difficulty_high: int
    params_low: dict[str, Any] = field(default_factory=dict)
    params_high: dict[str, Any] = field(default_factory=dict)
    image_low: str | None = None  # base64 encoded
    image_high: str | None = None  # base64 encoded
    description: str = ""
    answer_low: str = ""
    answer_high: str = ""
    reward_low: float | None = None
    reward_high: float | None = None
    controller_type: str = "Unknown"
    difficulty_explanation: str = ""
    error: str | None = None
    params_changed: bool = False


def image_to_base64(img: Image.Image, max_size: int = 400) -> str:
    """Convert PIL Image to base64 string, resizing if needed."""
    if max(img.size) > max_size:
        ratio = max_size / max(img.size)
        new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def get_difficulty_explanation(controller, env_name: str) -> str:
    """Generate explanation of how difficulty affects parameters."""
    if controller is None:
        return "No parameter controller configured - difficulty has no effect"

    ctrl_class = controller.__class__.__name__
    params = controller.get_parameters()
    param_names = list(params.keys())

    if "Linear" in ctrl_class:
        return f"Linear progression: {', '.join(param_names)} increase linearly with difficulty (0-10)"
    elif "Stage" in ctrl_class:
        return "Staged progression: parameters change at specific difficulty thresholds (stages)"
    elif "Composite" in ctrl_class:
        return f"Composite controller: combines multiple parameter progressions for {', '.join(param_names)}"
    elif "GridSize" in ctrl_class:
        return f"Grid size controller: grid dimensions scale with difficulty ({', '.join(param_names)})"
    elif "Graph" in ctrl_class:
        return "Graph controller: node count and edge density scale with difficulty"
    elif "Tree" in ctrl_class:
        return "Tree controller: tree size and complexity increase with difficulty"
    elif "Default" in ctrl_class:
        return f"Default controller: fixed parameters ({', '.join(param_names)}), no scaling"
    else:
        return f"{ctrl_class}: manages {', '.join(param_names)}"


def get_param_diff(
    params_low: dict, params_high: dict
) -> list[tuple[str, Any, Any, str]]:
    """Get parameter differences between two difficulty levels."""
    diffs = []
    all_keys = set(params_low.keys()) | set(params_high.keys())
    for key in sorted(all_keys):
        val_low = params_low.get(key, "N/A")
        val_high = params_high.get(key, "N/A")
        if val_low != val_high:
            if isinstance(val_low, (int, float)) and isinstance(val_high, (int, float)):
                change = val_high - val_low
                change_str = f"+{change}" if change > 0 else str(change)
            else:
                change_str = "changed"
            diffs.append((key, val_low, val_high, change_str))
    return diffs


def get_oracle(env, info) -> str:
    """Retrieve oracle answer from environment or info dict."""
    # Try wrapper attribute (ReasoningGym style)
    try:
        if hasattr(env, "get_wrapper_attr"):
            oracle = env.get_wrapper_attr("_oracle_answer")
            if oracle is not None:
                return str(oracle)
    except:
        pass

    # Try direct attribute
    if hasattr(env, "_oracle_answer") and env._oracle_answer is not None:
        return str(env._oracle_answer)

    # Try info dict
    if "oracle_answer" in info:
        return str(info["oracle_answer"])
    if "reference_answer" in info:
        return str(info["reference_answer"])

    return "N/A"


def test_env_difficulty(
    env_class, env_name: str, domain: str, d_low: int = 0, d_high: int = 5
) -> DifficultyComparison:
    """Test a single environment at two difficulty levels."""
    comparison = DifficultyComparison(
        env_name=env_name,
        domain=domain,
        difficulty_low=d_low,
        difficulty_high=d_high,
    )

    try:
        # Create environment at low difficulty
        env_low = env_class(difficulty=d_low)
        comparison.description = getattr(
            env_low, "description", "No description available"
        )

        obs_low, info_low = env_low.reset(seed=42)

        # Get oracle and reward
        oracle_low = get_oracle(env_low, info_low)
        comparison.answer_low = oracle_low

        if oracle_low != "N/A":
            try:
                # Assuming single agent "agent_0" for most envs
                _, rewards, _, _, _ = env_low.step({"agent_0": oracle_low})
                comparison.reward_low = rewards.get("agent_0", 0.0)
            except Exception as e:
                print(f"  Step failed for {env_name} (low): {e}")

        # Get controller info
        controller = getattr(env_low, "_parameter_controller", None)
        if controller is not None:
            comparison.controller_type = controller.__class__.__name__
            comparison.params_low = dict(controller.get_parameters())
            comparison.difficulty_explanation = get_difficulty_explanation(
                controller, env_name
            )

        # Get image
        if isinstance(obs_low, dict):
            # If obs is a dict of agents, pick first
            first_obs = next(iter(obs_low.values()))
            if hasattr(first_obs, "image") and first_obs.image is not None:
                comparison.image_low = image_to_base64(first_obs.image)
        elif hasattr(obs_low, "image") and obs_low.image is not None:
            comparison.image_low = image_to_base64(obs_low.image)

        # Create environment at high difficulty
        env_high = env_class(difficulty=d_high)
        obs_high, info_high = env_high.reset(seed=42)

        # Get oracle and reward
        oracle_high = get_oracle(env_high, info_high)
        comparison.answer_high = oracle_high

        if oracle_high != "N/A":
            try:
                _, rewards, _, _, _ = env_high.step({"agent_0": oracle_high})
                comparison.reward_high = rewards.get("agent_0", 0.0)
            except Exception as e:
                print(f"  Step failed for {env_name} (high): {e}")

        # Get controller info at high difficulty
        controller_high = getattr(env_high, "_parameter_controller", None)
        if controller_high is not None:
            comparison.params_high = dict(controller_high.get_parameters())

        # Get image
        if isinstance(obs_high, dict):
            first_obs = next(iter(obs_high.values()))
            if hasattr(first_obs, "image") and first_obs.image is not None:
                comparison.image_high = image_to_base64(first_obs.image)
        elif hasattr(obs_high, "image") and obs_high.image is not None:
            comparison.image_high = image_to_base64(obs_high.image)

        # Check if params changed
        comparison.params_changed = comparison.params_low != comparison.params_high

        # Also check if answer changed (sometimes params are hidden but answer changes complexity)
        if comparison.answer_low != comparison.answer_high:
            comparison.params_changed = True

    except Exception as e:
        comparison.error = f"{type(e).__name__}: {str(e)}"
        traceback.print_exc()

    return comparison


def get_all_env_classes() -> dict[str, list[tuple[str, type]]]:
    """Get all environment classes organized by domain."""
    envs_by_domain: dict[str, list[tuple[str, type]]] = {}

    # GameRL
    try:
        from gym_v.envs import gamerl

        gamerl_envs = []
        for name in dir(gamerl):
            if name.startswith("GameRL") and name.endswith("Env"):
                cls = getattr(gamerl, name)
                if isinstance(cls, type):
                    gamerl_envs.append((name, cls))
        envs_by_domain["GameRL"] = sorted(gamerl_envs, key=lambda x: x[0])
    except Exception as e:
        print(f"Error loading GameRL: {e}")

    # RLVE
    try:
        from gym_v.envs import rlve

        rlve_envs = []
        for name in dir(rlve):
            if name.startswith("RLVE") and name.endswith("Env"):
                cls = getattr(rlve, name)
                if isinstance(cls, type):
                    rlve_envs.append((name, cls))
        envs_by_domain["RLVE"] = sorted(rlve_envs, key=lambda x: x[0])
    except Exception as e:
        print(f"Error loading RLVE: {e}")

    # ReasoningGym
    try:
        from gym_v.envs import reasoninggym

        rg_envs = []
        for name in dir(reasoninggym):
            if name.startswith("ReasoningGym") and name.endswith("Env"):
                cls = getattr(reasoninggym, name)
                if isinstance(cls, type):
                    rg_envs.append((name, cls))
        envs_by_domain["ReasoningGym"] = sorted(rg_envs, key=lambda x: x[0])
    except Exception as e:
        print(f"Error loading ReasoningGym: {e}")

    # TextArena
    try:
        from gym_v.envs import textarena

        ta_envs = []
        for name in dir(textarena):
            if name.startswith("TextArena") and name.endswith("Env"):
                cls = getattr(textarena, name)
                if isinstance(cls, type):
                    ta_envs.append((name, cls))
        envs_by_domain["TextArena"] = sorted(ta_envs, key=lambda x: x[0])
    except Exception as e:
        print(f"Error loading TextArena: {e}")

    # VGRP
    try:
        from gym_v.envs import vgrp

        vgrp_envs = []
        for name in dir(vgrp):
            if name.startswith("VGRP") and name.endswith("Env"):
                cls = getattr(vgrp, name)
                if isinstance(cls, type):
                    vgrp_envs.append((name, cls))
        envs_by_domain["VGRP"] = sorted(vgrp_envs, key=lambda x: x[0])
    except Exception as e:
        print(f"Error loading VGRP: {e}")

    # Sphinx
    try:
        from gym_v.envs import sphinx

        sphinx_envs = []
        for name in dir(sphinx):
            if name.startswith("Sphinx") and name.endswith("Env"):
                cls = getattr(sphinx, name)
                if isinstance(cls, type):
                    sphinx_envs.append((name, cls))
        envs_by_domain["Sphinx"] = sorted(sphinx_envs, key=lambda x: x[0])
    except Exception as e:
        print(f"Error loading Sphinx: {e}")

    # Perception
    try:
        from gym_v.envs import perception

        perc_envs = []
        for name in dir(perception):
            if name.startswith("Perception") and name.endswith("Env"):
                cls = getattr(perception, name)
                if isinstance(cls, type):
                    perc_envs.append((name, cls))
        envs_by_domain["Perception"] = sorted(perc_envs, key=lambda x: x[0])
    except Exception as e:
        print(f"Error loading Perception: {e}")

    return envs_by_domain


def generate_html_report(comparisons: list[DifficultyComparison]) -> str:
    """Generate the full HTML report."""

    # Group by domain
    by_domain: dict[str, list[DifficultyComparison]] = {}
    for comp in comparisons:
        if comp.domain not in by_domain:
            by_domain[comp.domain] = []
        by_domain[comp.domain].append(comp)

    # Calculate statistics
    total = len(comparisons)
    working = sum(1 for c in comparisons if c.params_changed and not c.error)
    has_controller = sum(
        1 for c in comparisons if c.controller_type != "Unknown" and not c.error
    )
    errors = sum(1 for c in comparisons if c.error)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Difficulty Comparison Report - gym-v</title>
    <style>
        :root {{
            --primary: #2563eb;
            --success: #16a34a;
            --warning: #ca8a04;
            --error: #dc2626;
            --bg: #f8fafc;
            --card-bg: #ffffff;
            --border: #e2e8f0;
            --text: #1e293b;
            --text-muted: #64748b;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: var(--bg);
            color: var(--text);
            line-height: 1.6;
            padding: 20px;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}

        header {{
            text-align: center;
            padding: 40px 20px;
            background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%);
            color: white;
            border-radius: 16px;
            margin-bottom: 30px;
        }}

        header h1 {{
            font-size: 2.5rem;
            margin-bottom: 10px;
        }}

        header p {{
            opacity: 0.9;
            font-size: 1.1rem;
        }}

        .stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}

        .stat-card {{
            background: var(--card-bg);
            padding: 24px;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            text-align: center;
        }}

        .stat-card .number {{
            font-size: 2.5rem;
            font-weight: 700;
            color: var(--primary);
        }}

        .stat-card.success .number {{ color: var(--success); }}
        .stat-card.warning .number {{ color: var(--warning); }}
        .stat-card.error .number {{ color: var(--error); }}

        .stat-card .label {{
            color: var(--text-muted);
            font-size: 0.9rem;
            margin-top: 5px;
        }}

        .domain-nav {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 30px;
            padding: 20px;
            background: var(--card-bg);
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}

        .domain-nav a {{
            padding: 10px 20px;
            background: var(--bg);
            color: var(--text);
            text-decoration: none;
            border-radius: 8px;
            font-weight: 500;
            transition: all 0.2s;
        }}

        .domain-nav a:hover {{
            background: var(--primary);
            color: white;
        }}

        .domain-section {{
            margin-bottom: 40px;
        }}

        .domain-header {{
            display: flex;
            align-items: center;
            gap: 15px;
            padding: 20px;
            background: var(--card-bg);
            border-radius: 12px;
            margin-bottom: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}

        .domain-header h2 {{
            font-size: 1.5rem;
            color: var(--primary);
        }}

        .domain-stats {{
            display: flex;
            gap: 20px;
            margin-left: auto;
        }}

        .domain-stats span {{
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 500;
        }}

        .domain-stats .working {{
            background: #dcfce7;
            color: var(--success);
        }}

        .domain-stats .not-working {{
            background: #fef3c7;
            color: var(--warning);
        }}

        .env-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(600px, 1fr));
            gap: 20px;
        }}

        .env-card {{
            background: var(--card-bg);
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}

        .env-card.working {{
            border-left: 4px solid var(--success);
        }}

        .env-card.not-working {{
            border-left: 4px solid var(--warning);
        }}

        .env-card.error {{
            border-left: 4px solid var(--error);
        }}

        .env-header {{
            padding: 16px 20px;
            background: var(--bg);
            border-bottom: 1px solid var(--border);
        }}

        .env-header h3 {{
            font-size: 1.1rem;
            color: var(--text);
            margin-bottom: 5px;
        }}

        .env-header .controller-type {{
            font-size: 0.85rem;
            color: var(--text-muted);
        }}

        .env-header .status-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-left: 10px;
        }}

        .status-badge.working {{
            background: #dcfce7;
            color: var(--success);
        }}

        .status-badge.not-working {{
            background: #fef3c7;
            color: var(--warning);
        }}

        .env-explanation {{
            padding: 12px 20px;
            background: #f0f9ff;
            border-bottom: 1px solid var(--border);
            font-size: 0.9rem;
            color: #0369a1;
        }}

        .comparison {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1px;
            background: var(--border);
        }}

        .difficulty-panel {{
            background: var(--card-bg);
            padding: 16px;
        }}

        .difficulty-panel h4 {{
            font-size: 0.9rem;
            color: var(--text-muted);
            margin-bottom: 12px;
            text-align: center;
        }}

        .difficulty-panel h4 span {{
            display: inline-block;
            padding: 3px 12px;
            background: var(--primary);
            color: white;
            border-radius: 12px;
            font-weight: 600;
        }}

        .difficulty-panel img {{
            width: 100%;
            height: auto;
            border-radius: 8px;
            border: 1px solid var(--border);
            margin-bottom: 12px;
        }}

        .difficulty-panel .no-image {{
            width: 100%;
            height: 200px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: var(--bg);
            border-radius: 8px;
            color: var(--text-muted);
            margin-bottom: 12px;
        }}

        .params {{
            font-size: 0.85rem;
        }}

        .params table {{
            width: 100%;
            border-collapse: collapse;
        }}

        .params td {{
            padding: 6px 8px;
            border-bottom: 1px solid var(--border);
        }}

        .params td:first-child {{
            font-weight: 500;
            color: var(--text-muted);
        }}

        .params td:last-child {{
            text-align: right;
            font-family: 'Monaco', 'Menlo', monospace;
        }}

        .param-diff {{
            padding: 16px 20px;
            background: #fefce8;
            border-top: 1px solid var(--border);
        }}

        .param-diff h5 {{
            font-size: 0.85rem;
            color: var(--warning);
            margin-bottom: 10px;
        }}

        .param-diff .diff-item {{
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 6px 0;
            font-size: 0.85rem;
        }}

        .param-diff .param-name {{
            font-weight: 500;
            min-width: 120px;
        }}

        .param-diff .arrow {{
            color: var(--text-muted);
        }}

        .param-diff .change {{
            padding: 2px 8px;
            background: var(--success);
            color: white;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
        }}

        .error-message {{
            padding: 16px 20px;
            background: #fef2f2;
            color: var(--error);
            font-size: 0.9rem;
        }}

        .no-change {{
            padding: 16px 20px;
            background: #fefce8;
            color: var(--warning);
            font-size: 0.9rem;
            text-align: center;
        }}

        footer {{
            text-align: center;
            padding: 40px 20px;
            color: var(--text-muted);
            font-size: 0.9rem;
        }}

        @media (max-width: 768px) {{
            .env-grid {{
                grid-template-columns: 1fr;
            }}

            .comparison {{
                grid-template-columns: 1fr;
            }}

            header h1 {{
                font-size: 1.8rem;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Difficulty Comparison Report</h1>
            <p>Visual comparison of environments at different difficulty levels</p>
        </header>

        <div class="stats">
            <div class="stat-card">
                <div class="number">{total}</div>
                <div class="label">Total Environments</div>
            </div>
            <div class="stat-card success">
                <div class="number">{working}</div>
                <div class="label">Difficulty Working</div>
            </div>
            <div class="stat-card warning">
                <div class="number">{has_controller}</div>
                <div class="label">Has Controller</div>
            </div>
            <div class="stat-card error">
                <div class="number">{errors}</div>
                <div class="label">Errors</div>
            </div>
        </div>

        <nav class="domain-nav">
            <strong>Jump to:</strong>
"""

    for domain in by_domain.keys():
        html += f'            <a href="#{domain.lower()}">{domain}</a>\n'

    html += """        </nav>
"""

    # Generate domain sections
    for domain, comps in by_domain.items():
        working_count = sum(1 for c in comps if c.params_changed and not c.error)
        not_working_count = len(comps) - working_count

        html += f"""
        <section class="domain-section" id="{domain.lower()}">
            <div class="domain-header">
                <h2>{domain}</h2>
                <div class="domain-stats">
                    <span class="working">{working_count} working</span>
                    <span class="not-working">{not_working_count} unchanged</span>
                </div>
            </div>

            <div class="env-grid">
"""

        for comp in comps:
            if comp.error:
                card_class = "error"
                status_text = "Error"
                status_class = "not-working"
            elif comp.params_changed:
                card_class = "working"
                status_text = "Working"
                status_class = "working"
            else:
                card_class = "not-working"
                status_text = "No Change"
                status_class = "not-working"

            html += f"""
                <div class="env-card {card_class}">
                    <div class="env-header">
                        <h3>{comp.env_name}
                            <span class="status-badge {status_class}">{status_text}</span>
                        </h3>
                        <div class="controller-type">Controller: {comp.controller_type}</div>
                    </div>
"""

            if comp.difficulty_explanation:
                html += f"""
                    <div class="env-explanation">
                        <strong>Controller Logic:</strong> {comp.difficulty_explanation}
                    </div>
"""

            # Add Description
            if comp.description:
                desc_preview = comp.description.strip().split("\n")[0]
                if len(desc_preview) > 150:
                    desc_preview = desc_preview[:150] + "..."
                html += f"""
                    <div class="env-description" style="padding: 10px 20px; background: #fff; border-bottom: 1px solid var(--border); font-size: 0.85rem; color: #4b5563;">
                        <strong>Description:</strong> {desc_preview}
                    </div>
"""

            if comp.error:
                html += f"""
                    <div class="error-message">
                        {comp.error}
                    </div>
"""
            else:
                html += """
                    <div class="comparison">
                        <div class="difficulty-panel">
"""
                html += f"                            <h4><span>Difficulty {comp.difficulty_low}</span></h4>\n"

                if comp.image_low:
                    html += f'                            <img src="data:image/png;base64,{comp.image_low}" alt="Difficulty {comp.difficulty_low}">\n'
                else:
                    html += '                            <div class="no-image">No image available</div>\n'

                html += """                            <div class="params">
                                <table>
"""
                # Add Answer and Reward
                html += f"                                    <tr><td>Answer</td><td title='{comp.answer_low}'>{str(comp.answer_low)[:30] + '...' if len(str(comp.answer_low)) > 30 else str(comp.answer_low)}</td></tr>\n"
                html += f"                                    <tr><td>Reward</td><td>{comp.reward_low}</td></tr>\n"

                for key, val in sorted(comp.params_low.items()):
                    html += f"                                    <tr><td>{key}</td><td>{val}</td></tr>\n"

                html += """                                </table>
                            </div>
                        </div>
                        <div class="difficulty-panel">
"""
                html += f"                            <h4><span>Difficulty {comp.difficulty_high}</span></h4>\n"

                if comp.image_high:
                    html += f'                            <img src="data:image/png;base64,{comp.image_high}" alt="Difficulty {comp.difficulty_high}">\n'
                else:
                    html += '                            <div class="no-image">No image available</div>\n'

                html += """                            <div class="params">
                                <table>
"""
                # Add Answer and Reward
                html += f"                                    <tr><td>Answer</td><td title='{comp.answer_high}'>{str(comp.answer_high)[:30] + '...' if len(str(comp.answer_high)) > 30 else str(comp.answer_high)}</td></tr>\n"
                html += f"                                    <tr><td>Reward</td><td>{comp.reward_high}</td></tr>\n"

                for key, val in sorted(comp.params_high.items()):
                    html += f"                                    <tr><td>{key}</td><td>{val}</td></tr>\n"

                html += """                                </table>
                            </div>
                        </div>
                    </div>
"""

                # Show parameter diff if changed
                diffs = get_param_diff(comp.params_low, comp.params_high)
                if diffs:
                    html += """                    <div class="param-diff">
                        <h5>Parameter Changes</h5>
"""
                    for param_name, val_low, val_high, change in diffs:
                        html += f"""                        <div class="diff-item">
                            <span class="param-name">{param_name}</span>
                            <span>{val_low}</span>
                            <span class="arrow">\u2192</span>
                            <span>{val_high}</span>
                            <span class="change">{change}</span>
                        </div>
"""
                    html += """                    </div>
"""
                elif not comp.params_changed and not comp.error:
                    html += """                    <div class="no-change">
                        Parameters unchanged between difficulty levels
                    </div>
"""

            html += """                </div>
"""

        html += """            </div>
        </section>
"""

    html += """
        <footer>
            <p>Generated by gym-v difficulty comparison tool</p>
        </footer>
    </div>
</body>
</html>
"""

    return html


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate difficulty comparison report"
    )
    parser.add_argument(
        "--output",
        "-o",
        default="docs/difficulty_comparison.html",
        help="Output HTML file path",
    )
    parser.add_argument(
        "--domains",
        nargs="*",
        default=None,
        help="Specific domains to include (default: all)",
    )
    parser.add_argument(
        "--low",
        type=int,
        default=0,
        help="Low difficulty level (default: 0)",
    )
    parser.add_argument(
        "--high",
        type=int,
        default=5,
        help="High difficulty level (default: 5)",
    )
    args = parser.parse_args()

    print("Loading environment classes...")
    all_envs = get_all_env_classes()

    if args.domains:
        all_envs = {
            k: v
            for k, v in all_envs.items()
            if k.lower() in [d.lower() for d in args.domains]
        }

    print(
        f"Found {sum(len(v) for v in all_envs.values())} environments across {len(all_envs)} domains"
    )

    comparisons = []
    for domain, env_list in all_envs.items():
        print(f"\nTesting {domain} ({len(env_list)} environments)...")
        for i, (name, cls) in enumerate(env_list):
            print(f"  [{i+1}/{len(env_list)}] {name}...", end=" ", flush=True)
            comp = test_env_difficulty(cls, name, domain, args.low, args.high)
            if comp.error:
                print(f"ERROR: {comp.error[:50]}")
            elif comp.params_changed:
                print("OK (params changed)")
            else:
                print("OK (no change)")
            comparisons.append(comp)

    print(f"\nGenerating HTML report to {args.output}...")
    html = generate_html_report(comparisons)

    # Ensure directory exists
    from pathlib import Path

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html)

    # Print summary
    working = sum(1 for c in comparisons if c.params_changed and not c.error)
    errors = sum(1 for c in comparisons if c.error)
    print("\nSummary:")
    print(f"  Total: {len(comparisons)}")
    print(f"  Working (params change): {working}")
    print(f"  Errors: {errors}")
    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
