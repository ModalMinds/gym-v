
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
import random

from gym_v.envs.envpool.adapter import EnvPoolAdapter
from gym_v import Observation

# Updated mapping for pixel-only environments
ENVPOOL_ENVS = {
    "EnvPool/Pong-v5": "pong",
    "EnvPool/Breakout-v5": "breakout",
    "EnvPool/ViZDoom-Basic-v1": "vizdoom_basic",
    "EnvPool/ProcGen-CoinRun-v0": "procgen_coinrun",
    "EnvPool/MiniGrid-Empty-8x8-v0": "minigrid_empty",
}

class TestEnvPoolEnv(unittest.TestCase):
    """Tests for EnvPool environments integration (pixel-only)."""

    def _get_output_dir(self, env_id: str) -> Path:
        env_name = env_id.split("/")[1].replace("-v5", "").replace("-v1", "").replace("-v0", "")
        # Normalize name for directory
        safe_name = "".join(c.lower() if c.isalnum() else "_" for c in env_name)
        return Path(__file__).resolve().parent / f"test_output_envpool_{safe_name}"

    def _setup_output_dir(self, output_dir: Path) -> None:
        if output_dir.exists():
            for p in output_dir.glob("*"):
                if p.is_file():
                    p.unlink()
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

    def _generate_mock_image(self, env_id: str, step: str) -> np.ndarray:
        """Generate a meaningful mock image based on environment ID."""
        
        # Determine shape and base characteristics
        if "Pong" in env_id or "Breakout" in env_id:
            shape = (1, 4, 84, 84) # (B, C, H, W)
            h, w = 84, 84
            is_atari = True
        elif "ViZDoom" in env_id:
            shape = (1, 3, 240, 320) # (B, C, H, W)
            h, w = 240, 320
            is_atari = False
        elif "ProcGen" in env_id:
            shape = (1, 3, 64, 64)
            h, w = 64, 64
            is_atari = False
        elif "MiniGrid" in env_id:
            shape = (1, 3, 84, 84)
            h, w = 84, 84
            is_atari = False
        else:
            shape = (1, 3, 64, 64)
            h, w = 64, 64
            is_atari = False

        # Create a PIL image to draw on
        img = Image.new("RGB", (w, h), color="black")
        draw = ImageDraw.Draw(img)

        # Draw environment-specific patterns
        if "Pong" in env_id:
            draw.rectangle([0, 0, w, h], fill="black")
            # Paddles
            draw.rectangle([5, 10, 10, 25], fill="white") # Left
            draw.rectangle([w-10, h-25, w-5, h-10], fill="white") # Right
            # Ball
            bx, by = (w//2, h//2) if step == "reset" else (w//2 + 10, h//2 - 5)
            draw.rectangle([bx-2, by-2, bx+2, by+2], fill="white")
            
        elif "Breakout" in env_id:
            # Bricks
            colors = ["red", "orange", "yellow", "green", "blue"]
            for i, color in enumerate(colors):
                draw.rectangle([0, 10 + i*5, w, 15 + i*5], fill=color)
            # Paddle
            draw.rectangle([w//2 - 10, h-10, w//2 + 10, h-5], fill="red")
            
        elif "ViZDoom" in env_id:
            # Floor/Ceiling
            draw.rectangle([0, 0, w, h//2], fill="dimgray") # Ceiling
            draw.rectangle([0, h//2, w, h], fill="brown")   # Floor
            # Monster
            mx = w//2 if step == "reset" else w//2 + 20
            draw.ellipse([mx-20, h//2-20, mx+20, h//2+20], fill="red", outline="black")
            
        elif "ProcGen" in env_id:
            # Sky/Ground
            draw.rectangle([0, 0, w, h], fill="skyblue")
            draw.rectangle([0, h-10, w, h], fill="green")
            # Coin
            cx = w//2 if step == "reset" else w//2 + 5
            draw.ellipse([cx-5, h-25, cx+5, h-15], fill="gold")
            
        elif "MiniGrid" in env_id:
            # Grid lines
            cell_size = w // 8
            for i in range(9):
                draw.line([i*cell_size, 0, i*cell_size, h], fill="gray")
                draw.line([0, i*cell_size, w, i*cell_size], fill="gray")
            # Agent (Triangle)
            ax, ay = (cell_size*4, cell_size*4)
            if step != "reset": ax += cell_size
            draw.polygon([(ax, ay-5), (ax-5, ay+5), (ax+5, ay+5)], fill="red")

        # Add text label
        try:
            draw.text((5, 5), f"{env_id.split('/')[-1]}", fill="white")
            draw.text((5, 15), f"{step}", fill="yellow")
        except Exception:
            pass # Font issues

        # Convert back to numpy array matching shape
        arr = np.array(img) # (H, W, 3)
        
        if is_atari: # Needs (1, 4, H, W) - grayscale stacked
            # Convert to grayscale
            gray = np.array(img.convert("L")) # (H, W)
            # Stack 4 times
            stacked = np.stack([gray] * 4, axis=0) # (4, H, W)
            return np.expand_dims(stacked, axis=0).astype(np.uint8) # (1, 4, H, W)
        else: # Needs (1, 3, H, W) - RGB
            # Transpose to (3, H, W)
            chw = np.transpose(arr, (2, 0, 1))
            return np.expand_dims(chw, axis=0).astype(np.uint8) # (1, 3, H, W)

    def _test_env(self, env_id: str, env_name: str) -> None:
        output_dir = self._get_output_dir(env_id)
        self._setup_output_dir(output_dir)

        test_seed = random.randint(0, 9999)
        print(f"\n[{env_id}] Using random seed: {test_seed}")

        # We mock envpool here because we don't have the C++ library installed
        # in this environment.
        with patch("gym_v.envs.envpool.adapter.envpool") as mock_envpool:
            # Setup mock env
            mock_env = MagicMock()
            mock_envpool.make.return_value = mock_env
            mock_env.spec = MagicMock()
            
            # Setup action space (Discrete for all these examples)
            mock_env.action_space = MagicMock()
            mock_env.action_space.n = 6 
            del mock_env.action_space.shape
            
            # Mock reset return with meaningful image
            reset_obs = self._generate_mock_image(env_id, "reset")
            step_obs = self._generate_mock_image(env_id, "step")
                
            mock_info = {"reward": np.array([0.0])}
            mock_env.reset.return_value = (reset_obs, mock_info)

            # Initialize adapter
            try:
                env = EnvPoolAdapter(task_id=env_id.split("/")[-1])
            except ImportError:
                print(f"Skipping {env_id}: EnvPool not installed")
                return

            # 1. Reset
            obs_dict, info_dict = env.reset(seed=test_seed)

            # Check structure
            self.assertIsInstance(obs_dict, dict)
            agent_id = "agent_0"
            self.assertIn(agent_id, obs_dict)
            obs = obs_dict[agent_id]

            # Verify image exists
            self.assertIsNotNone(obs.image, f"{env_id}: Observation should have an image")
            
            # Save observation image
            obs.image.save(output_dir / "0_reset.png")
            print(f"[{env_id}] Saved reset image to {output_dir / '0_reset.png'}")

            print("\n" + "=" * 80)
            print(f"[{env_id}] OBS.TEXT:\n")
            text = obs.text or "No text"
            print(text[:500])
            print("=" * 80 + "\n")

            # 2. Step
            # Mock step return
            mock_reward = np.array([1.0])
            mock_term = np.array([False])
            mock_trunc = np.array([False])
            mock_step_info = {}
            mock_env.step.return_value = (step_obs, mock_reward, mock_term, mock_trunc, mock_step_info)

            # Dummy action
            action = {agent_id: "0"}
            obs_dict, reward_dict, term_dict, trunc_dict, info_dict = env.step(action)

            # Verify step outputs
            self.assertIn(agent_id, obs_dict)
            obs_step = obs_dict[agent_id]
            self.assertIsNotNone(obs_step.image, f"{env_id}: Step observation should have an image")
            
            obs_step.image.save(output_dir / "1_step.png")
            print(f"[{env_id}] Saved step image to {output_dir / '1_step.png'}")

            self.assertEqual(reward_dict[agent_id], 1.0)
            self.assertFalse(term_dict[agent_id])

            # Verify envpool.step was called
            self.assertTrue(mock_env.step.called)
            
            # Print what we verified
            print(f"✅ {env_id}: Reset and Step verified.")
            
            env.close()

def _make_test_method(env_id: str, env_name: str):
    def test_method(self):
        self._test_env(env_id, env_name)
    
    test_method.__name__ = f"test_{env_name.lower()}"
    test_method.__doc__ = f"Test {env_id} environment."
    return test_method

for _env_id, _env_name in ENVPOOL_ENVS.items():
    _test_method = _make_test_method(_env_id, _env_name)
    setattr(TestEnvPoolEnv, _test_method.__name__, _test_method)

if __name__ == "__main__":
    unittest.main()
