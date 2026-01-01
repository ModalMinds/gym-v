"""Context management for gym-v environments."""

from __future__ import annotations

import copy
from typing import Any

from gym_v.core import Env, Observation


class ContextManager:
    """Manages conversation history with dual-threshold pruning strategy (Turn-level).

    Strategy:
        Accumulate messages until total turns (messages) exceed `max_turns` (M).
        Then prune messages from the beginning (keeping system prompt)
        until total turns are below `target_turns` (N).

    Attributes:
        history: Current list of messages.
        max_turns: The upper threshold (M) to trigger pruning.
        target_turns: The target threshold (N) after pruning.
    """

    def __init__(
        self,
        max_turns: int = 20,
        target_turns: int = 10,
        system_prompt: str | None = None,
    ):
        """Initialize the ContextManager.

        Args:
            max_turns: M - Trigger pruning when message count exceeds this.
            target_turns: N - Prune until message count is below this.
            system_prompt: Optional system prompt to keep at the start.
        """
        if target_turns > max_turns:
            raise ValueError(
                f"target_turns ({target_turns}) must be less than or equal to max_turns ({max_turns})"
            )

        self.max_turns = max_turns
        self.target_turns = target_turns
        self.system_prompt = system_prompt
        self.history: list[dict[str, Any]] = []

        if system_prompt:
            self.history.append({"role": "system", "content": system_prompt})

    @classmethod
    def sliding_window(
        cls, window_size: int, system_prompt: str | None = None
    ) -> ContextManager:
        """Create a standard Sliding Window manager (Last N).

        Args:
            window_size: The maximum number of turns to keep.
            system_prompt: Optional system prompt (always preserved).
        """
        # max=N, target=N effectively means: if len > N, prune until len == N
        return cls(
            max_turns=window_size, target_turns=window_size, system_prompt=system_prompt
        )

    @classmethod
    def dual_threshold(
        cls, max_turns: int, target_turns: int, system_prompt: str | None = None
    ) -> ContextManager:
        """Create a Dual Threshold manager (Cache Friendly).

        Args:
            max_turns: M - Trigger pruning when count exceeds this.
            target_turns: N - Prune until count drops to this.
            system_prompt: Optional system prompt.
        """
        return cls(
            max_turns=max_turns, target_turns=target_turns, system_prompt=system_prompt
        )

    def add_message(self, role: str, content: Any):
        """Add a message to history and prune if necessary."""
        self.history.append({"role": role, "content": content})
        self._prune_if_needed()

    def get_history(self) -> list[dict[str, Any]]:
        """Return the current conversation history."""
        return self.history

    def clear(self):
        """Clear history, preserving system prompt if it exists."""
        self.history = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def _prune_if_needed(self):
        """Execute the pruning logic based on message counts."""
        # Note: We use > max_turns, so for sliding window (max=N, target=N),
        # adding one message makes len = N+1, which triggers pruning back to N.

        current_turns = len(self.history)

        # Only prune if we exceed the Max Threshold (M)
        if current_turns <= self.max_turns:
            return

        # Pruning Strategy:
        # 1. Keep System Prompt (if exists)
        # 2. Remove oldest messages until message count < Target Threshold (N)

        pruned_history = copy.deepcopy(self.history)

        # Determine the safe start index for deletion
        # If index 0 is system, we start deleting from index 1
        start_idx = 0
        if pruned_history and pruned_history[0].get("role") == "system":
            start_idx = 1

        # While we are above target turns (N) and have messages to remove
        while len(pruned_history) > self.target_turns:
            # Check if we have enough messages to remove
            if len(pruned_history) <= start_idx + 1:
                break

            # Remove the oldest non-system message
            pruned_history.pop(start_idx)

        self.history = pruned_history


class ContextWrapper(Env):
    """Wrapper that manages conversation history using ContextManager.

    It intercepts `reset` and `step` to update the context manager
    and injects the history into `observation.metadata`.
    """

    def __init__(
        self,
        env: Env,
        context_manager: ContextManager,
        include_image_in_history: bool = False,
    ):
        """
        Args:
            env: The environment to wrap.
            context_manager: An instance of ContextManager.
            include_image_in_history: Whether to include images in the history.
                                    Standard LLM context usually only keeps text history.
                                    Gym-v observations are multimodal.
        """
        super().__init__()
        self.env = env
        self.ctx_manager = context_manager
        self.include_image_in_history = include_image_in_history

        # Copy metadata from env
        if hasattr(env, "metadata"):
            self.metadata = env.metadata

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        # 1. Reset underlying environment
        obs, info = self.env.reset(seed=seed, options=options)

        # 2. Reset Context Manager
        self.ctx_manager.clear()

        # 3. Add initial observation to history
        self._add_obs_to_history(obs)

        # 4. Inject history into observation
        obs = self._inject_history(obs)

        return obs, info

    def step(
        self, action: str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        # 1. Record Agent's Action
        self.ctx_manager.add_message("assistant", action)

        # 2. Step environment
        obs, reward, terminated, truncated, info = self.env.step(action)

        # 3. Record new Observation (Environment response)
        self._add_obs_to_history(obs)

        # 4. Inject history into observation
        obs = self._inject_history(obs)

        return obs, reward, terminated, truncated, info

    def _add_obs_to_history(self, obs: Observation):
        """Extract content from observation and add to history."""
        # By default, we prioritize text context for history.
        # If include_image_in_history is False, we only store text.

        content: Any = obs.text or ""

        if self.include_image_in_history:
            # If we need to store images in history (e.g. for VLM interleaving),
            # we would structure this as a list of content parts.
            # This is a basic implementation placeholder.
            content = [
                {"type": "text", "text": obs.text or ""},
                # We typically don't store raw PIL images in context history
                # unless the ContextManager/Tokenizer specifically handles them.
                # Here we assume the user might want to access the image object
                # or a placeholder.
                {"type": "image", "image": obs.image},
            ]

        self.ctx_manager.add_message("user", content)

    def _inject_history(self, obs: Observation) -> Observation:
        """Inject current history into observation metadata."""
        # We assume Observation is a Pydantic model with a metadata dict
        obs.metadata["history"] = self.ctx_manager.get_history()
        return obs

    # Forward other methods to the underlying env
    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def __getattr__(self, name):
        return getattr(self.env, name)
