import pytest

import gym_v

# (dataset_name_or_id, is_mcq)
TEST_PARAMS = [
    # ("VLMEval/MMBench_DEV_EN-v0", True),
    ("TextVQA_VAL", False),
    # ("ChartQA_VAL", False),
    ("MathVista_MINI", False),
    ("MathVision_MINI", False),
    ("MMMU_DEV_VAL", True),
    ("MMStar", True),
]


@pytest.mark.parametrize("dataset_name, is_mcq", TEST_PARAMS)
def test_vlmeval_env_integration(dataset_name, is_mcq):
    # Always use gym-v's factory for consistency with other env tests.
    # VLMEval/Base-v0 is registered in gym_v.envs and forwards dataset_name to VLMEvalEnv.
    env = gym_v.make("VLMEval/Base-v0", dataset_name=dataset_name)

    obs, _ = env.reset()

    # Get ground truth for testing
    raw_env = env.unwrapped if hasattr(env, "unwrapped") else env
    item = raw_env._current_item
    gt = item.get("answer")

    # Prepare target answer (handle list for VQA)
    target = str(gt)
    if not is_mcq and isinstance(gt, str) and gt.startswith("["):
        try:
            parsed = eval(gt)
            if isinstance(parsed, list) and parsed:
                target = parsed[0]
        except Exception:
            pass

    print(f"\n[{dataset_name}] Q: {obs.text[:60]}... | GT: {target}")

    # Step with correct answer
    _, reward, terminated, _, info = env.step(target)

    print(f"[{dataset_name}] Reward: {reward}")

    assert terminated
    assert reward > 0.0
    if is_mcq:
        assert info["correct"]

    env.close()
