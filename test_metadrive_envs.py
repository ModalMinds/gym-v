import os
import sys

# Ensure we can import gym_v
sys.path.append(os.getcwd())


from gym_v.envs.metadrive.multigoal_intersection import (
    MetaDriveMultiGoalIntersectionEnv,
)
from gym_v.envs.metadrive.real_world_drive import MetaDriveRealWorldEnv
from gym_v.envs.metadrive.safe_drive import MetaDriveSafeEnv
from gym_v.envs.metadrive.simple_drive import MetaDriveSimpleEnv
from gym_v.envs.metadrive.varying_dynamics import MetaDriveVaryingDynamicsEnv


def test_env(env_class, name):
    print(f"Testing {name}...")
    try:
        env = env_class()
        obs_dict, info_dict = env.reset(seed=0)

        # Take a few steps
        for _ in range(5):
            action = {agent_id: "forward" for agent_id in obs_dict.keys()}
            obs_dict, _, _, _, _ = env.step(action)

        # Get the latest image
        agent_id = next(iter(obs_dict))
        img = obs_dict[agent_id].image

        if img:
            filename = f"screenshot_{name}.png"
            img.save(filename)
            print(f"Saved screenshot to {filename}")
        else:
            print(f"Warning: No image generated for {name}")

        env.close()
        print(f"{name} passed!")

    except Exception as e:
        print(f"{name} failed with error: {e}")
        import traceback

        traceback.print_exc()


def main():
    envs_to_test = [
        (MetaDriveSimpleEnv, "simple_drive"),
        (MetaDriveMultiGoalIntersectionEnv, "multigoal_intersection"),
        (MetaDriveSafeEnv, "safe_drive"),
        (MetaDriveVaryingDynamicsEnv, "varying_dynamics"),
        (MetaDriveRealWorldEnv, "real_world_drive"),
    ]

    for env_cls, name in envs_to_test:
        test_env(env_cls, name)


if __name__ == "__main__":
    main()
