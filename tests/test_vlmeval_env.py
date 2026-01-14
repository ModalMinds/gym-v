import os
import sys
import tempfile
import unittest

# Add parent directory to path to import gym_v
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from vlmeval.dataset import build_dataset
from vlmeval.smp import dump

from gym_v.envs.eval.vlmeval.vlmeval_env import VLMEvalEnv


class TestVLMEvalEnv(unittest.TestCase):
    def setUp(self):
        pass

    def test_consistency_with_native_vlmeval(self):
        # We use a real dataset (MMMU_DEV_VAL) to verify consistency
        dataset_name = "MMMU_DEV_VAL"

        # --- 1. Run via Gym-V ---
        print(f"Initializing Gym-V env with {dataset_name}...")
        env = VLMEvalEnv(dataset_name=dataset_name)
        obs_dict, info_dict = env.reset()

        # Generate dummy actions (e.g. all "A") to ensure deterministic results
        # We don't need real model predictions, just consistent inputs
        actions = {agent_id: "A" for agent_id in obs_dict}

        print("Running Gym-V step...")
        _, _, _, _, gym_info = env.step(actions)
        gym_metrics = gym_info["metrics"]

        # --- 2. Run via Native VLMEvalKit ---
        print("Running native VLMEvalKit evaluation...")

        # Map actions back to {index: prediction} format expected by VLMEvalKit
        native_preds = {}
        for agent_id, pred in actions.items():
            idx = int(agent_id.split("_")[1])
            native_preds[idx] = pred

        # Create temp file for native eval
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            tmp_file = tmp.name

        try:
            dump(native_preds, tmp_file)

            # Re-build dataset directly (although env.dataset is already built, we do it cleanly)
            ds = build_dataset(dataset_name)

            # Use same judge_kwargs as in env implementation
            judge_kwargs = {"model": "gym_v_agent"}
            native_metrics = ds.evaluate(tmp_file, **judge_kwargs)
        finally:
            if os.path.exists(tmp_file):
                os.remove(tmp_file)

        # --- 3. Assert Equality ---
        print(f"Gym Metrics: {gym_metrics}")
        print(f"Native Metrics: {native_metrics}")

        # Check if dictionaries are equal
        self.assertEqual(
            gym_metrics,
            native_metrics,
            "Gym-V evaluation result should match native VLMEvalKit result exactly",
        )

        # --- 4. Verify Prompt Consistency ---
        print("Verifying prompt consistency...")

        # We grab one sample to compare the prompt structure built by VLMEvalEnv vs native build_prompt
        sample_agent_id = list(obs_dict.keys())[0]
        sample_index = int(sample_agent_id.split("_")[1])

        # Get prompt from Gym-V observation
        gym_obs = obs_dict[sample_agent_id]
        gym_struct = gym_obs.metadata["struct"]

        # Get prompt from Native VLMEvalKit
        # We need to find the item with the same index in the native dataset
        # (Assuming dataset indexing is preserved and we can access by iloc or index matching)

        # Find item in native dataset
        # Native dataset.data is a pandas DataFrame
        native_data = ds.data
        native_item = native_data[native_data["index"] == sample_index].iloc[0]

        native_struct = ds.build_prompt(native_item)

        print(f"Gym Struct (first item): {gym_struct}")
        print(f"Native Struct (first item): {native_struct}")

        self.assertEqual(
            gym_struct,
            native_struct,
            "Prompt structure built by Gym-V should match native VLMEvalKit prompt exactly",
        )


if __name__ == "__main__":
    unittest.main()
