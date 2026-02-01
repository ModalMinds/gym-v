"""Test that all TextArena environments include metadata."""

import pytest
import gym_v


TEXTARENA_ENVS = [
    "TextArena/Crosswords-v0",
    "TextArena/FifteenPuzzle-v0",
    "TextArena/FrozenLake-v0",
    "TextArena/Game2048-v0",
    "TextArena/LightsOut-v0",
    "TextArena/Minesweeper-v0",
    "TextArena/PegJump-v0",
    "TextArena/RushHour-v0",
    "TextArena/Sokoban-v0",
    "TextArena/Sudoku-v0",
    "TextArena/TowerOfHanoi-v0",
    "TextArena/Wordle-v0",
    "TextArena/WordSearch-v0",
]


@pytest.mark.parametrize("env_id", TEXTARENA_ENVS)
def test_metadata_in_reset(env_id):
    """Test that reset() includes text_prompt and state_text in metadata."""
    env = gym_v.make(env_id)
    obs_dict, _ = env.reset()
    obs = obs_dict["agent_0"]

    assert obs.metadata is not None, f"{env_id}: metadata is None"
    assert "text_prompt" in obs.metadata, f"{env_id}: missing text_prompt"
    assert "state_text" in obs.metadata, f"{env_id}: missing state_text"
    assert isinstance(obs.metadata["text_prompt"], str), f"{env_id}: text_prompt not string"
    assert isinstance(obs.metadata["state_text"], str), f"{env_id}: state_text not string"
    assert len(obs.metadata["text_prompt"]) > 0, f"{env_id}: text_prompt is empty"

    env.close()


@pytest.mark.parametrize("env_id", TEXTARENA_ENVS)
def test_metadata_in_step(env_id):
    """Test that step() includes metadata."""
    env = gym_v.make(env_id)
    env.reset()

    # Take a simple action (may be invalid, but should still return metadata)
    obs_dict, _, _, _, _ = env.step({"agent_0": "[test]"})
    obs = obs_dict["agent_0"]

    assert obs.metadata is not None, f"{env_id}: metadata is None after step"
    assert "text_prompt" in obs.metadata, f"{env_id}: missing text_prompt after step"
    assert "state_text" in obs.metadata, f"{env_id}: missing state_text after step"

    env.close()


def test_metadata_consistency():
    """Test that text_prompt remains consistent across steps."""
    env = gym_v.make("TextArena/Wordle-v0")
    obs_dict, _ = env.reset()
    prompt_initial = obs_dict["agent_0"].metadata["text_prompt"]

    obs_dict, _, _, _, _ = env.step({"agent_0": "[apple]"})
    prompt_after_step = obs_dict["agent_0"].metadata["text_prompt"]

    assert prompt_initial == prompt_after_step, "text_prompt should be consistent"

    env.close()
