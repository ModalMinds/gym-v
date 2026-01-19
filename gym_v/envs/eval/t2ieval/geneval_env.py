from __future__ import annotations

import asyncio
import base64
from collections import defaultdict
import io
import json
import os
import threading
from typing import Any

from PIL import Image
import requests
from requests.adapters import HTTPAdapter, Retry
from torch.utils.data import Dataset

from gym_v.core import Env, Observation
from gym_v.logger import get_logger
from gym_v.rewards.utils import to_pil_list

logger = get_logger()


class GenevalPromptDataset(Dataset):
    def __init__(
        self,
        dataset_root: str | None = None,
        split: str = "test",
        file_path: str | None = None,
    ):
        if file_path is None and dataset_root and dataset_root.endswith(".jsonl"):
            file_path = dataset_root
        if file_path is None:
            if not dataset_root:
                raise ValueError(
                    "dataset_root is required unless file_path is provided."
                )
            file_path = os.path.join(dataset_root, f"{split}_metadata.jsonl")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Geneval metadata not found: {file_path}")

        self.file_path = file_path
        with open(self.file_path, encoding="utf-8") as f:
            self.metadatas = [json.loads(line) for line in f]
        self.prompts = [item.get("prompt", "") for item in self.metadatas]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": self.metadatas[idx]}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas


def _decode_data_url(value: str) -> bytes:
    _, _, b64 = value.partition(",")
    return base64.b64decode(b64)


def _chunk_list(values: list[Any], chunk_size: int | None):
    if not chunk_size or chunk_size <= 0:
        yield values
        return
    for idx in range(0, len(values), chunk_size):
        yield values[idx : idx + chunk_size]


def _ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return [value]


def _merge_group_dicts(groups: list[dict[str, Any]]) -> dict[str, list[Any]]:
    merged: dict[str, list[Any]] = defaultdict(list)
    for group in groups:
        for key, value in group.items():
            if isinstance(value, list):
                merged[key].extend(value)
            else:
                merged[key].append(value)
    return dict(merged)


def _run_coroutine(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    return _run_coroutine_in_thread(coro)


def _run_coroutine_in_thread(coro):
    result: dict[str, Any] = {}
    error: list[BaseException] = []

    def _runner():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result["value"] = loop.run_until_complete(coro)
        except BaseException as exc:
            error.append(exc)
        finally:
            loop.close()

    thread = threading.Thread(target=_runner)
    thread.start()
    thread.join()
    if error:
        raise error[0]
    return result.get("value")


def _build_session(max_retries: int, backoff_factor: float) -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=[500],
        allowed_methods=False,
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _normalize_images(images: Any) -> list[Image.Image]:
    if isinstance(images, str) and images.startswith("data:"):
        images = _decode_data_url(images)
    elif isinstance(images, list | tuple):
        images = [
            _decode_data_url(item)
            if isinstance(item, str) and item.startswith("data:")
            else item
            for item in images
        ]
    return to_pil_list(images)


def _encode_jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def _encode_base64(image: Image.Image) -> str:
    return base64.b64encode(_encode_jpeg(image)).decode("utf-8")


def _openai_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _parse_openai_content(data: dict[str, Any]) -> str:
    choice0 = (data.get("choices") or [{}])[0]
    msg = choice0.get("message") or {}
    content: Any = msg.get("content")
    if content is None:
        content = msg.get("text") or choice0.get("text") or ""
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        content = "".join(parts)
    if not isinstance(content, str):
        content = "" if content is None else str(content)
    return content.strip()


def _extract_reward_payload(data: dict[str, Any], reward_name: str) -> Any:
    if not isinstance(data, dict):
        return {}
    payload = data.get(reward_name)
    return payload if isinstance(payload, dict | list) else data


def _append_reward_payload(
    payload: Any,
    all_scores: list[Any],
    all_rewards: list[Any],
    all_strict_rewards: list[Any],
    all_group_rewards: list[dict[str, Any]],
    all_group_strict_rewards: list[dict[str, Any]],
) -> None:
    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            all_scores.append(item.get("scores"))
            all_rewards.append(item.get("rewards"))
            all_strict_rewards.append(item.get("strict_rewards"))
            all_group_rewards.append(item.get("group_rewards") or {})
            all_group_strict_rewards.append(item.get("group_strict_rewards") or {})
        return
    if isinstance(payload, dict):
        all_scores.extend(_ensure_list(payload.get("scores")))
        all_rewards.extend(_ensure_list(payload.get("rewards")))
        all_strict_rewards.extend(_ensure_list(payload.get("strict_rewards")))
        all_group_rewards.append(payload.get("group_rewards") or {})
        all_group_strict_rewards.append(payload.get("group_strict_rewards") or {})


def _normalize_prompts(prompts: Any, expected: int) -> list[str]:
    if prompts is None:
        return ["" for _ in range(expected)]
    if isinstance(prompts, str):
        return [prompts] * expected
    if isinstance(prompts, list | tuple):
        if len(prompts) != expected:
            raise ValueError(f"Expected {expected} prompts, got {len(prompts)}.")
        return [str(p) for p in prompts]
    raise TypeError(f"Unsupported prompts type: {type(prompts)}")


def _post_openai_geneval_payload(
    *,
    session: requests.Session,
    server_url: str,
    images_b64: list[str],
    prompts: list[str],
    metadatas: list[Any],
    only_strict: bool,
    timeout_s: float,
) -> dict[str, Any]:
    messages = [
        {"image": image_b64, "prompt": prompt}
        for image_b64, prompt in zip(images_b64, prompts, strict=False)
    ]
    payload = {
        "model": "geneval",
        "messages": messages,
        "metadata": {"meta_datas": list(metadatas), "only_strict": only_strict},
    }
    response = session.post(
        _openai_url(server_url),
        json=payload,
        timeout=timeout_s,
    )
    try:
        data = response.json()
    except Exception as exc:
        raise RuntimeError(f"Failed to decode OpenAI response: {exc}") from exc
    if response.status_code >= 400:
        error = data.get("detail") if isinstance(data, dict) else response.text
        raise RuntimeError(f"OpenAI endpoint error: {error}")
    if isinstance(data, dict) and "error" in data:
        raise RuntimeError(f"OpenAI endpoint error: {data['error']}")
    content = _parse_openai_content(data)
    if not content:
        raise RuntimeError("OpenAI endpoint returned empty content.")
    try:
        return json.loads(content)
    except Exception as exc:
        raise RuntimeError(f"Failed to parse OpenAI content: {exc}") from exc


def _post_openai_geneval_payload_one_off(
    *,
    server_url: str,
    images_b64: list[str],
    prompts: list[str],
    metadatas: list[Any],
    only_strict: bool,
    timeout_s: float,
    max_retries: int,
    backoff_factor: float,
) -> dict[str, Any]:
    session = _build_session(max_retries=max_retries, backoff_factor=backoff_factor)
    try:
        return _post_openai_geneval_payload(
            session=session,
            server_url=server_url,
            images_b64=images_b64,
            prompts=prompts,
            metadatas=metadatas,
            only_strict=only_strict,
            timeout_s=timeout_s,
        )
    finally:
        session.close()


def _score_geneval_openai(
    images: Any,
    prompts: Any,
    metadatas: Any,
    *,
    server_url: str,
    batch_size: int | None,
    only_strict: bool,
    timeout_s: float,
    session: requests.Session | None = None,
    max_retries: int = 1000,
    backoff_factor: float = 1.0,
) -> tuple[
    list[float],
    list[float],
    list[float],
    dict[str, list[Any]],
    dict[str, list[Any]],
]:
    pil_images = _normalize_images(images)
    prompt_list = _normalize_prompts(prompts, len(pil_images))
    meta_list = _ensure_list(metadatas)
    if len(meta_list) != len(pil_images):
        raise ValueError(
            f"Expected {len(pil_images)} metadata entries, got {len(meta_list)}."
        )

    images_b64 = [_encode_base64(img) for img in pil_images]
    prompt_batches = list(_chunk_list(prompt_list, batch_size))

    owns_session = session is None
    if session is None:
        session = _build_session(
            max_retries=max_retries,
            backoff_factor=backoff_factor,
        )

    all_scores: list[float] = []
    all_rewards: list[float] = []
    all_strict_rewards: list[float] = []
    all_group_rewards: list[dict[str, Any]] = []
    all_group_strict_rewards: list[dict[str, Any]] = []

    try:
        for image_batch, prompt_batch, meta_batch in zip(
            _chunk_list(images_b64, batch_size),
            prompt_batches,
            _chunk_list(meta_list, batch_size),
            strict=False,
        ):
            data = _post_openai_geneval_payload(
                session=session,
                server_url=server_url,
                images_b64=image_batch,
                prompts=prompt_batch,
                metadatas=meta_batch,
                only_strict=only_strict,
                timeout_s=timeout_s,
            )
            payload = _extract_reward_payload(data, "geneval")
            _append_reward_payload(
                payload,
                all_scores,
                all_rewards,
                all_strict_rewards,
                all_group_rewards,
                all_group_strict_rewards,
            )
    finally:
        if owns_session:
            session.close()

    group_rewards = _merge_group_dicts(all_group_rewards)
    group_strict_rewards = _merge_group_dicts(all_group_strict_rewards)

    return (
        all_scores,
        all_rewards,
        all_strict_rewards,
        group_rewards,
        group_strict_rewards,
    )


def geneval_score(
    *,
    server_url: str = "http://127.0.0.1:18085",
    batch_size: int | None = None,
    only_strict: bool = True,
    timeout_s: float = 120.0,
    max_retries: int = 1000,
    backoff_factor: float = 1.0,
    session: requests.Session | None = None,
):
    sess = session or _build_session(
        max_retries=max_retries,
        backoff_factor=backoff_factor,
    )

    def _fn(images, prompts=None, metadatas=None, only_strict_override=None):
        if metadatas is None:
            raise ValueError("metadatas is required for GenEval scoring.")
        strict_value = (
            only_strict if only_strict_override is None else only_strict_override
        )
        return _score_geneval_openai(
            images,
            prompts,
            metadatas,
            server_url=server_url,
            batch_size=batch_size,
            only_strict=strict_value,
            timeout_s=timeout_s,
            session=sess,
        )

    return _fn


def geneval_score_async(
    *,
    server_url: str = "http://127.0.0.1:18085",
    batch_size: int | None = None,
    only_strict: bool = True,
    timeout_s: float = 120.0,
    max_retries: int = 1000,
    backoff_factor: float = 1.0,
):
    async def _fn(images, prompts=None, metadatas=None, only_strict_override=None):
        if metadatas is None:
            raise ValueError("metadatas is required for GenEval scoring.")
        strict_value = (
            only_strict if only_strict_override is None else only_strict_override
        )
        pil_images = _normalize_images(images)
        prompt_list = _normalize_prompts(prompts, len(pil_images))
        meta_list = _ensure_list(metadatas)
        if len(meta_list) != len(pil_images):
            raise ValueError(
                f"Expected {len(pil_images)} metadata entries, got {len(meta_list)}."
            )
        if not pil_images:
            return [], [], [], {}, {}

        images_b64 = [_encode_base64(img) for img in pil_images]
        prompt_batches = list(_chunk_list(prompt_list, batch_size))
        tasks = [
            asyncio.to_thread(
                _post_openai_geneval_payload_one_off,
                server_url=server_url,
                images_b64=image_batch,
                prompts=prompt_batch,
                metadatas=meta_batch,
                only_strict=strict_value,
                timeout_s=timeout_s,
                max_retries=max_retries,
                backoff_factor=backoff_factor,
            )
            for image_batch, prompt_batch, meta_batch in zip(
                _chunk_list(images_b64, batch_size),
                prompt_batches,
                _chunk_list(meta_list, batch_size),
                strict=False,
            )
        ]

        results = await asyncio.gather(*tasks)

        all_scores: list[float] = []
        all_rewards: list[float] = []
        all_strict_rewards: list[float] = []
        all_group_rewards: list[dict[str, Any]] = []
        all_group_strict_rewards: list[dict[str, Any]] = []

        for data in results:
            payload = _extract_reward_payload(data, "geneval")
            _append_reward_payload(
                payload,
                all_scores,
                all_rewards,
                all_strict_rewards,
                all_group_rewards,
                all_group_strict_rewards,
            )

        group_rewards = _merge_group_dicts(all_group_rewards)
        group_strict_rewards = _merge_group_dicts(all_group_strict_rewards)
        return (
            all_scores,
            all_rewards,
            all_strict_rewards,
            group_rewards,
            group_strict_rewards,
        )

    return _fn


class GenevalEnv(Env):
    """
    T2I eval environment for GenEval.

    reset(): returns prompts + metadata for all items (or a subset via options).
    step(): expects images as actions, queries the GenEval reward server, returns rewards.
    """

    def __init__(
        self,
        dataset_root: str | None = None,
        dataset_path: str | None = None,
        split: str = "test",
        server_url: str | None = None,
        batch_size: int | None = None,
        only_strict: bool = True,
        timeout_s: float = 120.0,
        max_retries: int = 1000,
        backoff_factor: float = 1.0,
        **kwargs: Any,
    ):
        super().__init__(max_episode_steps=1)

        if dataset_root is None and dataset_path is None:
            dataset_root = os.environ.get("GENEVAL_DATASET_ROOT")

        self.dataset = GenevalPromptDataset(
            dataset_root=dataset_root, split=split, file_path=dataset_path
        )
        self.prompts = self.dataset.prompts
        self.metadatas = self.dataset.metadatas
        self.indices = list(range(len(self.prompts)))

        self._agent_ids = {f"agent_{i}" for i in self.indices}
        self._agent_id_to_index = {f"agent_{i}": i for i in self.indices}
        self._active_indices = self.indices

        self.batch_size = batch_size
        self.only_strict = only_strict
        self.timeout_s = timeout_s

        if server_url is None:
            server_url = (
                os.environ.get("GENEVAL_REWARD_URL")
                or os.environ.get("GENEVAL_SERVER_URL")
                or "http://127.0.0.1:18085"
            )
        self.server_url = server_url

        self._score_async_fn = geneval_score_async(
            server_url=self.server_url,
            batch_size=self.batch_size,
            only_strict=self.only_strict,
            timeout_s=self.timeout_s,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
        )

        self._last_images: dict[str, Image.Image] = {}
        self._last_metrics: dict[str, Any] = {}

    @property
    def description(self) -> str:
        return f"GenEval T2I eval env with {len(self.prompts)} prompts."

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)

        indices = self.indices
        if options:
            if "indices" in options:
                indices = list(options["indices"])
            elif "max_samples" in options:
                max_samples = int(options["max_samples"])
                indices = indices[:max_samples]
            if options.get("shuffle"):
                indices = list(indices)
                self.np_random.shuffle(indices)

        self._active_indices = indices
        self._agent_ids = {f"agent_{i}" for i in indices}
        self._agent_id_to_index = {f"agent_{i}": i for i in indices}

        obs_dict = {}
        info_dict = {}
        for idx in indices:
            agent_id = f"agent_{idx}"
            prompt = self.prompts[idx]
            metadata = self.metadatas[idx]
            obs_dict[agent_id] = Observation(image=None, text=prompt, metadata=metadata)
            info_dict[agent_id] = {
                "index": idx,
                "prompt": prompt,
                "metadata": metadata,
            }

        return obs_dict, info_dict

    def step(self, action_dict):
        if not action_dict:
            raise ValueError("action_dict is empty; expected generated images.")

        unknown = set(action_dict) - set(self._agent_id_to_index)
        if unknown:
            raise ValueError(f"Unknown agent ids in action_dict: {sorted(unknown)}")

        missing = set(self._agent_id_to_index) - set(action_dict)
        if missing:
            logger.warning("Missing actions for %d prompts.", len(missing))

        ordered_agents = sorted(
            action_dict.keys(), key=lambda aid: self._agent_id_to_index[aid]
        )

        images = []
        prompts = []
        metadatas = []
        self._last_images = {}

        for agent_id in ordered_agents:
            action = action_dict[agent_id]
            pil_image = self._action_to_pil(action)
            self._last_images[agent_id] = pil_image
            images.append(pil_image)
            idx = self._agent_id_to_index[agent_id]
            prompts.append(self.prompts[idx])
            metadatas.append(self.metadatas[idx])

        scores, rewards, strict_rewards, group_rewards, group_strict_rewards = (
            _run_coroutine(
                self._score_async_fn(images, prompts=prompts, metadatas=metadatas)
            )
        )
        self._last_metrics = {
            "scores": scores,
            "rewards": rewards,
            "strict_rewards": strict_rewards,
            "group_rewards": group_rewards,
            "group_strict_rewards": group_strict_rewards,
        }

        reward_dict = {}
        info_dict = {}
        for idx, agent_id in enumerate(ordered_agents):
            score = scores[idx] if idx < len(scores) else None
            reward = rewards[idx] if idx < len(rewards) else None
            strict_reward = strict_rewards[idx] if idx < len(strict_rewards) else None
            reward_value = strict_reward if strict_reward is not None else reward
            if reward_value is None:
                reward_value = 0.0
            reward_dict[agent_id] = float(reward_value)
            info_dict[agent_id] = {
                "index": self._agent_id_to_index[agent_id],
                "score": score,
                "reward": reward,
                "strict_reward": strict_reward,
            }

        terminated = {agent_id: True for agent_id in ordered_agents}
        truncated = {agent_id: False for agent_id in ordered_agents}
        terminated["__all__"] = True
        truncated["__all__"] = False
        info_dict["__all__"] = {
            "group_rewards": group_rewards,
            "group_strict_rewards": group_strict_rewards,
        }

        return {}, reward_dict, terminated, truncated, info_dict

    def render(self) -> Image.Image | list[Image.Image] | None:
        if not self._last_images:
            return None
        images = list(self._last_images.values())
        if len(images) == 1:
            return images[0]
        return images

    def close(self):
        return None

    def _action_to_pil(self, action: Any) -> Image.Image:
        if isinstance(action, dict):
            if "image" in action:
                action = action["image"]
            elif "images" in action:
                action = action["images"]

        if isinstance(action, list | tuple) and len(action) == 1:
            action = action[0]

        if isinstance(action, str) and action.startswith("data:"):
            action = _decode_data_url(action)

        images = to_pil_list(action)
        if len(images) != 1:
            raise ValueError(f"Expected single image per prompt, got {len(images)}.")
        return images[0].convert("RGB")
