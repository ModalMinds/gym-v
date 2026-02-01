import gym_v

env = gym_v.make("TextArena/Wordle-v0")
obs_dict, info = env.reset()
obs = obs_dict["agent_0"]

print("=== Metadata Test ===")
print(f"Has metadata: {obs.metadata is not None}")
print(f"Has text_prompt: {'text_prompt' in obs.metadata}")
print(f"Has state_text: {'state_text' in obs.metadata}")
print(f"\n=== Text Prompt ===\n{obs.metadata.get('text_prompt', 'MISSING')[:200]}...")
print(f"\n=== State Text ===\n{obs.metadata.get('state_text', 'MISSING')}")

# Take a step
action_dict = {"agent_0": "[apple]"}
obs_dict, reward, terminated, truncated, info = env.step(action_dict)
obs = obs_dict["agent_0"]

print(f"\n=== After Step ===")
print(f"State text:\n{obs.metadata.get('state_text', 'MISSING')}")

env.close()
