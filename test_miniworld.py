"""Test script for MiniWorld integration."""

import sys
import gym_v


def test_miniworld_env(env_id: str, num_steps: int = 10):
    """Test a single MiniWorld environment."""
    print(f"\n{'='*60}")
    print(f"Testing {env_id}")
    print('='*60)

    try:
        # Create environment
        env = gym_v.make(env_id)
        print(f"✓ Environment created successfully")

        # Test reset
        obs_dict, info_dict = env.reset(seed=42)
        agent_id = next(iter(obs_dict.keys()))
        obs = obs_dict[agent_id]

        print(f"✓ Reset successful")
        print(f"  - Observation image shape: {obs.image.size if obs.image else None}")
        print(f"  - Observation text length: {len(obs.text) if obs.text else 0}")
        print(f"\nDescription:")
        print(env.description[:200] + "...")

        # Test steps
        for i in range(num_steps):
            available_actions = env.unwrapped.get_available_actions()
            action = available_actions[i % len(available_actions)]

            obs_dict, rewards, terminated, truncated, info = env.step({agent_id: action})

            if terminated[agent_id] or truncated[agent_id]:
                print(f"\n✓ Episode ended at step {i+1}")
                break

        env.close()
        print(f"✓ Test passed for {env_id}")
        return True

    except Exception as e:
        print(f"✗ Test failed for {env_id}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Test all MiniWorld environments."""
    envs = [
        "MiniWorld/Hallway-v0",
        "MiniWorld/Maze-v0",
        "MiniWorld/MazeS2-v0",
        "MiniWorld/MazeS3-v0",
        "MiniWorld/MazeS3Fast-v0",
        "MiniWorld/OneRoom-v0",
        "MiniWorld/OneRoomS6-v0",
        "MiniWorld/OneRoomS6Fast-v0",
        "MiniWorld/PickupObjects-v0",
        "MiniWorld/PutNext-v0",
        "MiniWorld/CollectHealth-v0",
        "MiniWorld/FourRooms-v0",
        "MiniWorld/ThreeRooms-v0",
        "MiniWorld/RoomObjects-v0",
        "MiniWorld/TMaze-v0",
        "MiniWorld/TMazeLeft-v0",
        "MiniWorld/TMazeRight-v0",
        "MiniWorld/YMaze-v0",
        "MiniWorld/YMazeLeft-v0",
        "MiniWorld/YMazeRight-v0",
        "MiniWorld/Sidewalk-v0",
        "MiniWorld/Sign-v0",
        "MiniWorld/WallGap-v0",
    ]

    results = {}
    for env_id in envs:
        results[env_id] = test_miniworld_env(env_id, num_steps=5)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    passed = sum(results.values())
    total = len(results)
    print(f"Passed: {passed}/{total}")

    if passed < total:
        print("\nFailed environments:")
        for env_id, success in results.items():
            if not success:
                print(f"  - {env_id}")
        sys.exit(1)
    else:
        print("\nAll tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()
