#!/usr/bin/env python3
"""Test and visualize Minigrid environments with first-person view."""

import base64
import random
import webbrowser
from io import BytesIO
from pathlib import Path

import minigrid  # noqa: F401

from gym_v.envs.minigrid import (
    MinigridDoorKeyEnv,
    MinigridDynamicObstaclesEnv,
    MinigridEmptyEnv,
    MinigridFourRoomsEnv,
    MinigridLavaGapEnv,
    MinigridMultiRoomEnv,
    MinigridUnlockEnv,
)


def image_to_base64(img):
    """Convert PIL Image to base64 string."""
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


def test_environment(env_class, env_name, **kwargs):
    """Test an environment and collect observations."""
    print(f"Testing {env_name}...")
    import gymnasium as gym

    # Create first-person view environment (agent_pov=True, already default)
    env_fpv = env_class(**kwargs)

    # Get description
    description = env_fpv.description

    # Reset first-person view environment
    obs_dict_fpv, _ = env_fpv.reset(seed=42)
    agent_id = next(iter(obs_dict_fpv.keys()))
    initial_obs_fpv = obs_dict_fpv[agent_id]

    # Get the underlying minigrid environment ID and config
    # Create a parallel bird's-eye view environment
    minigrid_env_fpv = env_fpv._minigrid_env
    env_id = minigrid_env_fpv.spec.id

    # Create bird's-eye view environment (same config but agent_pov=False)
    env_bird = gym.make(
        env_id,
        render_mode="rgb_array",
        agent_pov=False,  # Key difference: full map view
        max_steps=env_fpv._max_episode_steps,
        tile_size=32,
    )

    # Reset bird's-eye environment with same seed
    env_bird.reset(seed=42)

    bird_eye_images = []
    # Get initial bird's-eye view
    bird_eye_images.append(env_bird.render())

    # Collect observations for several random actions
    observations = [
        {
            "action": "Initial State",
            "fpv_image": initial_obs_fpv.image,
            "text": initial_obs_fpv.text,
        }
    ]

    # Take 5 random actions
    valid_actions = ["left", "right", "forward"]
    random.seed(42)  # Reset seed for consistent actions
    actions_taken = []

    for i in range(5):
        action = random.choice(valid_actions)
        actions_taken.append(action)

        # Step both environments with same action
        obs_dict_fpv, rewards, terminated, truncated, info = env_fpv.step(
            {agent_id: action}
        )

        # Convert action string to integer for bird's-eye env
        action_map = {"left": 0, "right": 1, "forward": 2}
        env_bird.step(action_map.get(action, 0))

        # Get bird's-eye view after action
        bird_eye_images.append(env_bird.render())

        if terminated[agent_id] or truncated[agent_id]:
            observations.append(
                {
                    "action": f"Action {i+1}: {action} (Episode ended)",
                    "fpv_image": obs_dict_fpv[agent_id].image,
                    "text": obs_dict_fpv[agent_id].text,
                }
            )
            break

        observations.append(
            {
                "action": f"Action {i+1}: {action}",
                "fpv_image": obs_dict_fpv[agent_id].image,
                "text": obs_dict_fpv[agent_id].text,
            }
        )

    env_fpv.close()
    env_bird.close()

    # Add bird's-eye view images to observations
    from PIL import Image

    for i, obs in enumerate(observations):
        obs["bird_eye_image"] = Image.fromarray(bird_eye_images[i])

    return {
        "name": env_name,
        "description": description,
        "observations": observations,
    }


def generate_html(env_data_list):
    """Generate HTML report."""

    html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Minigrid First-Person View Test</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            min-height: 100vh;
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
        }

        h1 {
            text-align: center;
            color: white;
            margin-bottom: 1rem;
            font-size: 2.5rem;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }

        .subtitle {
            text-align: center;
            color: rgba(255,255,255,0.9);
            margin-bottom: 2rem;
            font-size: 1.1rem;
        }

        .env-card {
            background: white;
            border-radius: 12px;
            padding: 2rem;
            margin-bottom: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        .env-header {
            border-bottom: 3px solid #667eea;
            padding-bottom: 1rem;
            margin-bottom: 1.5rem;
        }

        .env-name {
            font-size: 1.8rem;
            color: #667eea;
            font-weight: bold;
        }

        .section-title {
            font-size: 1.3rem;
            color: #555;
            margin: 1.5rem 0 1rem 0;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .section-title::before {
            content: "▸";
            color: #667eea;
            font-size: 1.5rem;
        }

        .description-box {
            background: #f8f9fa;
            border-left: 4px solid #667eea;
            padding: 1.5rem;
            margin: 1rem 0;
            border-radius: 4px;
            font-family: 'Courier New', monospace;
            white-space: pre-wrap;
            color: #2d3748;
            line-height: 1.8;
        }

        .observations-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 1.5rem;
            margin: 1rem 0;
        }

        .observation-card {
            background: #f8f9fa;
            border-radius: 8px;
            padding: 1rem;
            border: 2px solid #e2e8f0;
            transition: transform 0.2s, box-shadow 0.2s;
        }

        .observation-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 8px 16px rgba(0,0,0,0.1);
            border-color: #667eea;
        }

        .action-label {
            font-weight: bold;
            color: #667eea;
            margin-bottom: 0.5rem;
            font-size: 1.1rem;
        }

        .view-comparison {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
            margin: 0.5rem 0;
        }

        .view-container {
            background: white;
            border-radius: 4px;
            padding: 0.75rem;
            border: 1px solid #cbd5e0;
        }

        .view-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #555;
            margin-bottom: 0.5rem;
            text-align: center;
        }

        .fpv-label {
            color: #667eea;
        }

        .bird-eye-label {
            color: #48bb78;
        }

        .obs-image {
            width: 100%;
            height: auto;
            border-radius: 4px;
            border: 1px solid #cbd5e0;
        }

        .obs-text {
            background: white;
            padding: 1rem;
            border-radius: 4px;
            font-family: 'Courier New', monospace;
            font-size: 0.9rem;
            color: #2d3748;
            white-space: pre-wrap;
            border: 1px solid #e2e8f0;
            margin-top: 0.5rem;
        }

        .badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            background: #667eea;
            color: white;
            border-radius: 12px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-left: 0.5rem;
        }

        .important-note {
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 1rem;
            margin: 1rem 0;
            border-radius: 4px;
        }

        .important-note strong {
            color: #856404;
        }

        @media (max-width: 1024px) {
            .observations-grid {
                grid-template-columns: 1fr;
            }

            .view-comparison {
                grid-template-columns: 1fr;
            }
        }

        @media (max-width: 768px) {
            body {
                padding: 1rem;
            }

            h1 {
                font-size: 1.8rem;
            }

            .subtitle {
                font-size: 0.95rem;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎮 Minigrid First-Person View Test</h1>
        <div class="subtitle">
            Testing 7 Minigrid environments with agent_pov=True and updated descriptions<br>
            Comparing First-Person View (what VLM sees) vs Bird's-Eye View (full map)
        </div>

        <div class="important-note">
            <strong>⚠️ Important:</strong> All environments now use <code>agent_pov=True</code>,
            which means the VLM only sees a 7x7 grid in front of the agent (first-person view).
            The descriptions have been updated to explain this partial observability to the VLM.
            <br><br>
            <strong>📊 Visualization:</strong> Each observation shows two views side-by-side:
            <ul style="margin-top: 0.5rem; margin-left: 1.5rem;">
                <li><strong style="color: #667eea;">First-Person View</strong>: What the VLM actually sees (7x7 grid)</li>
                <li><strong style="color: #48bb78;">Bird's-Eye View</strong>: Full environment map for comparison (not visible to VLM)</li>
            </ul>
        </div>
"""

    for env_data in env_data_list:
        html += f"""
        <div class="env-card">
            <div class="env-header">
                <div class="env-name">{env_data['name']}</div>
            </div>

            <div class="section-title">📋 Description (Given to VLM as system prompt)</div>
            <div class="description-box">{env_data['description']}</div>

            <div class="section-title">👁️ Observations (VLM View vs Full Map)</div>
            <div class="observations-grid">
"""

        for obs in env_data["observations"]:
            fpv_img_base64 = image_to_base64(obs["fpv_image"])
            bird_eye_img_base64 = image_to_base64(obs["bird_eye_image"])
            html += f"""
                <div class="observation-card">
                    <div class="action-label">{obs['action']}</div>
                    <div class="view-comparison">
                        <div class="view-container">
                            <div class="view-label fpv-label">🤖 First-Person View (VLM sees this)</div>
                            <img src="data:image/png;base64,{fpv_img_base64}" alt="First-Person View" class="obs-image">
                        </div>
                        <div class="view-container">
                            <div class="view-label bird-eye-label">🗺️ Bird's-Eye View (Full map)</div>
                            <img src="data:image/png;base64,{bird_eye_img_base64}" alt="Bird's-Eye View" class="obs-image">
                        </div>
                    </div>
                    <div class="obs-text">{obs['text']}</div>
                </div>
"""

        html += """
            </div>
        </div>
"""

    html += """
    </div>
</body>
</html>
"""

    return html


def main():
    """Main function."""
    print("Minigrid First-Person View Test")
    print("=" * 80)

    random.seed(42)

    # Test all environments
    env_configs = [
        (MinigridEmptyEnv, "Empty Environment", {}),
        (MinigridDoorKeyEnv, "DoorKey Environment", {}),
        (MinigridFourRoomsEnv, "FourRooms Environment", {}),
        (MinigridMultiRoomEnv, "MultiRoom Environment", {}),
        (MinigridLavaGapEnv, "LavaGap Environment", {}),
        (MinigridDynamicObstaclesEnv, "DynamicObstacles Environment", {}),
        (MinigridUnlockEnv, "Unlock Environment", {}),
    ]

    env_data_list = []
    for env_class, env_name, kwargs in env_configs:
        try:
            env_data = test_environment(env_class, env_name, **kwargs)
            env_data_list.append(env_data)
        except Exception as e:
            print(f"Error testing {env_name}: {e}")
            continue

    # Generate HTML
    print("\nGenerating HTML report...")
    html = generate_html(env_data_list)

    # Save HTML
    output_file = Path("minigrid_first_person_view_test.html")
    output_file.write_text(html)

    print(f"\n✅ Report generated: {output_file.absolute()}")

    # Open in browser
    webbrowser.open(output_file.absolute().as_uri())
    print("🌐 Opening in default browser...")


if __name__ == "__main__":
    main()
