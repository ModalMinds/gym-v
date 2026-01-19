"""A generic single-turn environment backed by offline examples."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from PIL import Image

from gym_v import Env, Observation, get_logger
from gym_v.envs.offline.grader import GRADER_REGISTRY
from gym_v.envs.offline.sampler import IndexSampler
from gym_v.envs.offline.source import DATASOURCE_REGISTRY, DataSource, OfflineSample

logger = get_logger()


class OfflineSingleTurnEnv(Env):
    """Single-turn QA environment backed by offline data.

    Samples (image, text, answer) from an offline dataset.
    Each episode presents one sample; the agent responds and receives a graded reward.

    Args:
        datasource_type: Data source type (e.g., "jsonl")
        datasource_kwargs: Arguments for the data source constructor
        grader: Grading function name (default: "exact_match")
        description: Custom environment description
        shuffle: Whether to shuffle samples each epoch
        num_players: Number of players (default: 16)
    """

    def __init__(
        self,
        datasource_type: str,
        datasource_kwargs: dict[str, Any],
        grader: str = "exact_match",
        description: str | None = None,
        shuffle: bool = True,
        num_players: int = 16,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)

        self.num_players = num_players
        self._agent_ids = {f"agent_{i}" for i in range(num_players)}

        self._source: DataSource = self._build_source(
            datasource_type, datasource_kwargs
        )
        self._grader_name = grader
        self._grader = GRADER_REGISTRY.get(self._grader_name)
        if self._grader is None:
            raise ValueError(
                f"unknown grader={self._grader_name}, expected: {list(GRADER_REGISTRY)}"
            )

        self._description = description

        self._sampler = IndexSampler(len(self._source), shuffle=shuffle)
        # Each agent has its own sample
        self._current_samples: dict[str, OfflineSample] = {}
        self._current_indices: dict[str, int] = {}

        # Thread pool for parallel grading
        self._executor = ThreadPoolExecutor(max_workers=num_players)

    def _build_source(
        self, datasource_type: str, datasource_kwargs: dict[str, Any]
    ) -> DataSource:
        """Create a data source from type and kwargs."""
        source_cls = DATASOURCE_REGISTRY.get(datasource_type)
        if source_cls is None:
            raise ValueError(
                f"unknown datasource_type={datasource_type}, expected: {list(DATASOURCE_REGISTRY)}"
            )
        return source_cls(**datasource_kwargs)

    @property
    def description(self) -> str:
        if self._description:
            return self._description
        return (
            "Single-turn QA environment.\n"
            "Observe the image/text, respond with an answer.\n"
            f"Grader: {self._grader_name}"
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Observation], dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self._sampler.reset(seed)

        obs_dict = {}
        info_dict = {}

        for agent_id in self._agent_ids:
            idx = self._sampler()
            sample = self._source[idx]
            self._current_indices[agent_id] = idx
            self._current_samples[agent_id] = sample

            obs_dict[agent_id] = Observation(
                image=sample.image,
                text=sample.text,
                metadata=sample.metadata or {},
            )
            info_dict[agent_id] = {
                "index": idx,
                "oracle_answer": sample.answer,
                "grader": self._grader_name,
            }

        return obs_dict, info_dict

    def _grade_single(
        self, agent_id: str, action_str: str
    ) -> tuple[str, float, dict[str, Any], Observation]:
        """Grade a single agent's action. Used for parallel execution."""
        sample = self._current_samples[agent_id]
        reward, reward_extra_info = self._grader(action_str, sample.answer)

        obs = Observation(
            image=sample.image,
            text=sample.text,
            metadata=sample.metadata or {},
        )
        info = {
            "index": self._current_indices[agent_id],
            "oracle_answer": sample.answer,
            "grader": self._grader_name,
            **reward_extra_info,
        }
        return agent_id, reward, info, obs

    def inner_step(
        self, action: dict[str, str]
    ) -> tuple[
        dict[str, Observation],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, Any],
    ]:
        obs_dict = {}
        reward_dict = {}
        info_dict = {}

        # Submit all grading tasks to thread pool
        futures = [
            self._executor.submit(self._grade_single, agent_id, action[agent_id])
            for agent_id in self._agent_ids
        ]

        # Collect results
        for future in futures:
            agent_id, reward, info, obs = future.result()
            obs_dict[agent_id] = obs
            reward_dict[agent_id] = reward
            info_dict[agent_id] = info

        terminated = True
        truncated = False

        return (
            obs_dict,
            reward_dict,
            {
                **{agent_id: terminated for agent_id in self._agent_ids},
                "__all__": terminated,
            },
            {
                **{agent_id: truncated for agent_id in self._agent_ids},
                "__all__": truncated,
            },
            info_dict,
        )

    def render(self) -> Image.Image | list[Image.Image] | None:
        if not self._current_samples:
            raise RuntimeError("no current samples, call reset first")
        images = []
        for agent_id in sorted(self._agent_ids):
            sample = self._current_samples[agent_id]
            if sample.image is not None:
                images.append(sample.image)
        if not images:
            raise RuntimeError("current samples have no images")
        return images if len(images) > 1 else images[0]

    def close(self) -> None:
        """Clean up resources."""
        self._executor.shutdown(wait=False)
        super().close()
