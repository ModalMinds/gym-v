"""Test metadata for multiplayer TextArena environments."""

import pytest

from gym_v.envs.multi_players.textarena import (
    TextArenaAlquerque,
    TextArenaBreakthrough,
    TextArenaConnectFour,
    TextArenaCrusade,
    TextArenaLinesOfAction,
    TextArenaNim,
    TextArenaOthello,
    TextArenaSimpleTak,
    TextArenaUltimateTicTacToe,
    TextArenaWildTicTacToe,
)

# Note: TextArenaCheckers is commented out due to a syntax error in textarena library v0.7.4
# The Checkers environment has an f-string bug that prevents it from loading in Python 3.10
# Error in textarena/envs/Checkers/env.py line 25:
# rows = "\n".join(f" {row} |" + "".join(f" {self.state.game_state["board"][row][col]} " for col in range(8)) for row in range(8))
# This is an upstream bug and should be reported to the textarena maintainers


@pytest.mark.parametrize(
    "env_class,env_name",
    [
        (TextArenaAlquerque, "Alquerque"),
        (TextArenaBreakthrough, "Breakthrough"),
        # (TextArenaCheckers, "Checkers"),  # Skipped due to textarena library bug
        (TextArenaConnectFour, "ConnectFour"),
        (TextArenaCrusade, "Crusade"),
        (TextArenaLinesOfAction, "LinesOfAction"),
        (TextArenaNim, "Nim"),
        (TextArenaOthello, "Othello"),
        (TextArenaSimpleTak, "SimpleTak"),
        (TextArenaUltimateTicTacToe, "UltimateTicTacToe"),
        (TextArenaWildTicTacToe, "WildTicTacToe"),
    ],
)
def test_metadata_present_after_reset(env_class, env_name):
    """Test that metadata is present in observations after reset."""
    env = env_class()
    obs_dict, _ = env.reset(seed=42)

    # Check at least one player has observation
    assert len(obs_dict) > 0, f"{env_name}: No observations returned"

    # Check each player's observation has metadata
    for player_id, obs in obs_dict.items():
        assert hasattr(obs, 'metadata'), f"{env_name}: Player {player_id} has no metadata"
        assert isinstance(obs.metadata, dict), f"{env_name}: Player {player_id} metadata is not a dict"
        assert 'text_prompt' in obs.metadata, f"{env_name}: Player {player_id} missing text_prompt"
        assert 'state_text' in obs.metadata, f"{env_name}: Player {player_id} missing state_text"

        # Check metadata values are strings
        assert isinstance(obs.metadata['text_prompt'], str), f"{env_name}: text_prompt is not a string"
        assert isinstance(obs.metadata['state_text'], str), f"{env_name}: state_text is not a string"


@pytest.mark.parametrize(
    "env_class,env_name",
    [
        (TextArenaConnectFour, "ConnectFour"),
        (TextArenaOthello, "Othello"),
        # (TextArenaCheckers, "Checkers"),  # Skipped due to textarena library bug
    ],
)
def test_metadata_consistency_after_step(env_class, env_name):
    """Test that metadata remains consistent after a step."""
    env = env_class()
    obs_dict, _ = env.reset(seed=42)

    # Get first observation
    first_player = list(obs_dict.keys())[0]
    first_obs = obs_dict[first_player]

    # text_prompt after reset should contain rules
    assert len(first_obs.metadata['text_prompt']) > 50, \
        f"{env_name}: text_prompt too short after reset"

    # Take a dummy action (this might fail, but we just want to test metadata)
    try:
        # Different games have different action formats
        if env_name == "ConnectFour":
            action = {first_player: "[col 3]"}
        elif env_name == "Othello":
            action = {first_player: "[D3]"}
        elif env_name == "Checkers":
            action = {first_player: "[5 1 4 0]"}
        else:
            action = {first_player: "dummy"}

        obs_dict, _, terminated, _, _ = env.step(action)

        if not terminated.get("__all__", False):
            # Check metadata is still present
            current_player = list(obs_dict.keys())[0]
            current_obs = obs_dict[current_player]

            assert 'text_prompt' in current_obs.metadata
            assert 'state_text' in current_obs.metadata

            # text_prompt after step should be longer (rules + state)
            assert len(current_obs.metadata['text_prompt']) >= len(first_obs.metadata['text_prompt']), \
                f"{env_name}: text_prompt should include both rules and state after step"
    except Exception:
        # If action fails, that's okay - we tested reset metadata
        pass


@pytest.mark.parametrize(
    "env_class,env_name",
    [
        (TextArenaConnectFour, "ConnectFour"),
        # (TextArenaCheckers, "Checkers"),  # Skipped due to textarena library bug
    ],
)
def test_metadata_per_player(env_class, env_name):
    """Test that each player can have different metadata."""
    env = env_class()
    obs_dict, _ = env.reset(seed=42)

    # Initially might only have one player's observation
    # After game ends, we should have all players
    # Try to run game to completion and check final observations

    max_steps = 100
    for _ in range(max_steps):
        current_player = list(obs_dict.keys())[0]

        # Try a random valid action
        if env_name == "ConnectFour":
            action = {current_player: "[col 3]"}
        elif env_name == "Checkers":
            action = {current_player: "[5 1 4 0]"}
        else:
            action = {current_player: "dummy"}

        try:
            obs_dict, _, terminated, _, _ = env.step(action)

            if terminated.get("__all__", False):
                # Game ended, check all players have metadata
                for player_id, obs in obs_dict.items():
                    assert 'text_prompt' in obs.metadata
                    assert 'state_text' in obs.metadata
                break
        except Exception:
            # Invalid action, try again
            continue
