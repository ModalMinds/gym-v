#!/usr/bin/env python3
"""Generate HTML report showing environments at different difficulty levels."""

import base64
import io
from pathlib import Path
import traceback

from PIL import Image


def image_to_base64(img: Image.Image) -> str:
    """Convert PIL Image to base64 string."""
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def generate_report():
    """Generate HTML report for all environments."""

    # Environment configurations: (module_path, class_name, difficulties, extra_info)
    environments = [
        # RLVE environments
        ("gym_v.envs.rlve.numbrix", "RLVENumbrixEnv", [0, 5], {}),
        (
            "gym_v.envs.rlve.binario_no_adjacency_requirement",
            "RLVEBinarioNoAdjacencyRequirementEnv",
            [0, 5],
            {},
        ),
        ("gym_v.envs.rlve.coloring_counting", "RLVEColoringCountingEnv", [0, 5], {}),
        ("gym_v.envs.rlve.grid_bfs", "RLVEGridBFSEnv", [0, 5], {}),
        ("gym_v.envs.rlve.tree_center", "RLVETreeCenterEnv", [0, 5], {}),
        # GameRL environments
        ("gym_v.envs.gamerl.minesweeper", "GameRLMinesweeperEnv", [0, 5], {}),
        ("gym_v.envs.gamerl.maze", "GameRLMazeEnv", [0, 5], {}),
        ("gym_v.envs.gamerl.snake", "GameRLSnakeEnv", [0, 5], {}),
        ("gym_v.envs.gamerl.rubiks_cube", "GameRLRubiksCubeEnv", [0, 3], {}),
        ("gym_v.envs.gamerl.sudoku", "GameRLSudokuEnv", [0, 5], {}),
        ("gym_v.envs.gamerl.tetris", "GameRLTetrisEnv", [0, 5], {}),
        ("gym_v.envs.gamerl.sokoban", "GameRLSokobanEnv", [0, 3], {}),
        # ReasoningGym environments
        ("gym_v.envs.reasongym.sudoku", "ReasoningGymSudokuEnv", [0, 5], {}),
        ("gym_v.envs.reasongym.n_queens", "ReasoningGymNQueensEnv", [0, 5], {}),
        ("gym_v.envs.reasongym.maze", "ReasoningGymMazeEnv", [0, 5], {}),
        ("gym_v.envs.reasongym.game_of_life", "ReasoningGymGameOfLifeEnv", [0, 5], {}),
        (
            "gym_v.envs.reasongym.tower_of_hanoi",
            "ReasoningGymTowerOfHanoiEnv",
            [0, 5],
            {},
        ),
        # VGRP environments
        ("gym_v.envs.vgrp.battleships", "VGRPBattleshipsEnv", [0, 3], {}),
        ("gym_v.envs.vgrp.binairo", "VGRPBinairoEnv", [0, 3], {}),
        ("gym_v.envs.vgrp.futoshiki", "VGRPFutoshikiEnv", [0, 3], {}),
        ("gym_v.envs.vgrp.hitori", "VGRPHitoriEnv", [0, 3], {}),
        ("gym_v.envs.vgrp.renzoku", "VGRPRenzokuEnv", [0, 3], {}),
        ("gym_v.envs.vgrp.starbattle", "VGRPStarBattleEnv", [0, 3], {}),
        ("gym_v.envs.vgrp.thermometers", "VGRPThermometersEnv", [0, 3], {}),
    ]

    html_parts = []
    html_parts.append("""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Environment Difficulty Report</title>
    <style>
        * {
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            margin: 0;
            padding: 20px;
            background: #f5f5f5;
            color: #333;
        }
        h1 {
            text-align: center;
            color: #2c3e50;
            margin-bottom: 30px;
        }
        h2 {
            color: #34495e;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
            margin-top: 40px;
        }
        .env-section {
            background: white;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .env-name {
            font-size: 1.5em;
            font-weight: bold;
            color: #2980b9;
            margin-bottom: 20px;
        }
        .difficulty-comparison {
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
        }
        .difficulty-card {
            flex: 1;
            min-width: 400px;
            background: #f8f9fa;
            border-radius: 8px;
            padding: 15px;
            border: 1px solid #e0e0e0;
        }
        .difficulty-header {
            font-size: 1.2em;
            font-weight: bold;
            color: #e74c3c;
            margin-bottom: 15px;
            padding: 8px 12px;
            background: #ffeaea;
            border-radius: 6px;
            display: inline-block;
        }
        .difficulty-header.low {
            background: #e8f8f5;
            color: #1abc9c;
        }
        .difficulty-header.high {
            background: #fdf2e9;
            color: #e67e22;
        }
        .image-container {
            text-align: center;
            margin: 15px 0;
            background: white;
            padding: 10px;
            border-radius: 8px;
            border: 1px solid #ddd;
        }
        .image-container img {
            max-width: 100%;
            max-height: 400px;
            border-radius: 4px;
        }
        .info-section {
            margin: 10px 0;
        }
        .info-label {
            font-weight: bold;
            color: #7f8c8d;
            font-size: 0.9em;
            text-transform: uppercase;
            margin-bottom: 5px;
        }
        .info-content {
            background: white;
            padding: 10px;
            border-radius: 6px;
            border: 1px solid #e0e0e0;
            font-family: 'Monaco', 'Menlo', monospace;
            font-size: 0.85em;
            white-space: pre-wrap;
            word-wrap: break-word;
            max-height: 200px;
            overflow-y: auto;
        }
        .description-content {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.5;
        }
        .reward-badge {
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-weight: bold;
            font-size: 1.1em;
        }
        .reward-1 {
            background: #d4edda;
            color: #155724;
        }
        .reward-0 {
            background: #f8d7da;
            color: #721c24;
        }
        .error-box {
            background: #fff3cd;
            border: 1px solid #ffc107;
            color: #856404;
            padding: 15px;
            border-radius: 8px;
            margin: 10px 0;
        }
        .category-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 20px;
            border-radius: 10px;
            margin: 30px 0 20px 0;
            font-size: 1.3em;
            font-weight: bold;
        }
        .toc {
            background: white;
            padding: 20px;
            border-radius: 12px;
            margin-bottom: 30px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .toc h3 {
            margin-top: 0;
            color: #2c3e50;
        }
        .toc ul {
            columns: 2;
            -webkit-columns: 2;
            -moz-columns: 2;
            list-style: none;
            padding: 0;
        }
        .toc li {
            padding: 5px 0;
        }
        .toc a {
            color: #3498db;
            text-decoration: none;
        }
        .toc a:hover {
            text-decoration: underline;
        }
    </style>
</head>
<body>
    <h1>Environment Difficulty Comparison Report</h1>
    <p style="text-align: center; color: #7f8c8d;">
        Showing each environment at two different difficulty levels
    </p>

    <div class="toc">
        <h3>Table of Contents</h3>
        <ul>
""")

    # Generate TOC
    current_category = None
    for module_path, class_name, _, _ in environments:
        category = module_path.split(".")[2]  # e.g., "rlve", "gamerl"
        if category != current_category:
            current_category = category
        html_parts.append(
            f'            <li><a href="#{class_name}">{class_name}</a></li>\n'
        )

    html_parts.append("""        </ul>
    </div>
""")

    # Process each environment
    current_category = None

    for module_path, class_name, difficulties, extra_kwargs in environments:
        category = module_path.split(".")[2]

        # Add category header if changed
        if category != current_category:
            current_category = category
            category_display = {
                "rlve": "RLVE Environments",
                "gamerl": "GameRL Environments",
                "reasongym": "ReasoningGym Environments",
                "vgrp": "VGRP Environments",
            }.get(category, category.upper())
            html_parts.append(
                f'    <div class="category-header">{category_display}</div>\n'
            )

        html_parts.append(f'    <div class="env-section" id="{class_name}">\n')
        html_parts.append(f'        <div class="env-name">{class_name}</div>\n')
        html_parts.append('        <div class="difficulty-comparison">\n')

        for i, diff in enumerate(difficulties):
            diff_class = "low" if i == 0 else "high"
            html_parts.append('            <div class="difficulty-card">\n')
            html_parts.append(
                f'                <div class="difficulty-header {diff_class}">Difficulty {diff}</div>\n'
            )

            try:
                # Import and instantiate environment
                import importlib

                module = importlib.import_module(module_path)
                env_class = getattr(module, class_name)
                env = env_class(difficulty=diff, **extra_kwargs)

                # Reset to get observation
                obs_dict, info_dict = env.reset(seed=42)
                agent_id = next(iter(obs_dict.keys()))
                obs = obs_dict[agent_id]
                info = info_dict[agent_id]

                # Get description
                description = env.description

                # Get image
                img = obs.image
                if img is not None:
                    if isinstance(img, list):
                        img = img[0] if img else None
                    if img is not None:
                        img_b64 = image_to_base64(img)
                        html_parts.append(
                            '                <div class="image-container">\n'
                        )
                        html_parts.append(
                            f'                    <img src="data:image/png;base64,{img_b64}" alt="Environment render">\n'
                        )
                        html_parts.append("                </div>\n")

                # Description
                html_parts.append('                <div class="info-section">\n')
                html_parts.append(
                    '                    <div class="info-label">Description</div>\n'
                )
                html_parts.append(
                    f'                    <div class="info-content description-content">{description[:500]}{"..." if len(description) > 500 else ""}</div>\n'
                )
                html_parts.append("                </div>\n")

                # Oracle answer
                oracle_answer = info.get("oracle_answer", "N/A")
                if isinstance(oracle_answer, str) and len(oracle_answer) > 300:
                    oracle_answer = oracle_answer[:300] + "..."
                html_parts.append('                <div class="info-section">\n')
                html_parts.append(
                    '                    <div class="info-label">Oracle Answer</div>\n'
                )
                html_parts.append(
                    f'                    <div class="info-content">{oracle_answer}</div>\n'
                )
                html_parts.append("                </div>\n")

                # Test with oracle answer to get reward
                try:
                    oracle_full = info.get("oracle_answer", "")
                    if oracle_full:
                        _, rewards, _, _, _ = env.step({agent_id: oracle_full})
                        reward = rewards[agent_id]
                        reward_class = "reward-1" if reward > 0 else "reward-0"
                        html_parts.append(
                            '                <div class="info-section">\n'
                        )
                        html_parts.append(
                            '                    <div class="info-label">Reward (with oracle answer)</div>\n'
                        )
                        html_parts.append(
                            f'                    <span class="reward-badge {reward_class}">{reward}</span>\n'
                        )
                        html_parts.append("                </div>\n")
                except Exception as e:
                    html_parts.append(
                        f'                <div class="error-box">Could not compute reward: {str(e)[:100]}</div>\n'
                    )

            except Exception as e:
                error_msg = f"{type(e).__name__}: {str(e)}"
                tb = traceback.format_exc()
                html_parts.append(
                    f'                <div class="error-box">Error loading environment:<br>{error_msg}<br><pre style="font-size:0.8em">{tb[:500]}</pre></div>\n'
                )

            html_parts.append("            </div>\n")

        html_parts.append("        </div>\n")
        html_parts.append("    </div>\n")

        print(f"Processed: {class_name}")

    html_parts.append("""
    <footer style="text-align: center; color: #7f8c8d; margin-top: 40px; padding: 20px;">
        Generated by gym-v difficulty report generator
    </footer>
</body>
</html>
""")

    # Write report
    output_path = Path(__file__).parent / "difficulty_report.html"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("".join(html_parts))

    print(f"\nReport generated: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_report()
