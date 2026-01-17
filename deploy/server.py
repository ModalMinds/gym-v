from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
import json
import os
import time
from typing import Any
from urllib.parse import urlparse
import urllib.request
import uuid

from fastapi import FastAPI, HTTPException
import numpy as np
from PIL import Image
from ray import serve
import torch

from gym_v.rewards import multi_score


@dataclass
class _ChatRequest:
    index: int
    model: str
    images: list[Any]
    prompts: list[str]
    metadata: Any


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list | tuple):
        return list(value)
    return [value]


def _decode_base64(value: str) -> bytes:
    if value.startswith("data:"):
        _, _, value = value.partition(",")
    return base64.b64decode(value)


def _looks_like_base64(value: str) -> bool:
    stripped = value.strip()
    if len(stripped) < 16 or len(stripped) % 4 != 0:
        return False
    for ch in stripped:
        if ch.isalnum() or ch in "+/=":
            continue
        return False
    return True


def _is_image_header(data: bytes) -> bool:
    if data.startswith(b"\xff\xd8\xff"):
        return True
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return True
    if data.startswith(b"RIFF") and b"WEBP" in data[8:16]:
        return True
    return False


def _maybe_decode_base64(value: str) -> bytes | None:
    if value.startswith("data:"):
        return _decode_base64(value)
    if not _looks_like_base64(value):
        return None
    try:
        decoded = base64.b64decode(value, validate=True)
    except Exception:
        return None
    return decoded if _is_image_header(decoded) else None


def _is_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"}


def _fetch_url(url: str, *, timeout_s: float = 10.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return resp.read()


def _read_file(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def _normalize_image_value(value: Any, input_format: str | None) -> Any:
    if not isinstance(value, str):
        return value
    if input_format == "base64":
        return _decode_base64(value)

    decoded = _maybe_decode_base64(value)
    if decoded is not None:
        return decoded

    if _is_url(value):
        return _fetch_url(value)

    path = os.path.expanduser(value)
    if os.path.isfile(path):
        return _read_file(path)

    raise ValueError(f"Unsupported image string: {value}")


def _explode_batch(images: Any) -> list[Any]:
    if isinstance(images, list | tuple):
        return list(images)
    if isinstance(images, bytes | bytearray | memoryview | str | Image.Image):
        return [images]
    if torch.is_tensor(images):
        if images.dim() <= 3:
            return [images]
        return [images[i] for i in range(images.shape[0])]
    if isinstance(images, np.ndarray):
        if images.ndim <= 3:
            return [images]
        return [images[i] for i in range(images.shape[0])]
    raise TypeError(f"Unsupported images type: {type(images)}")


def _normalize_images(images: Any, input_format: str | None) -> list[Any]:
    if isinstance(images, list | tuple):
        normalized = [_normalize_image_value(item, input_format) for item in images]
        return _explode_batch(normalized)
    return _explode_batch(_normalize_image_value(images, input_format))


def _bytes_to_pil(data: bytes) -> Image.Image | None:
    try:
        with Image.open(BytesIO(data)) as img:
            return img.copy()
    except Exception:
        return None


def _normalize_metadata(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normalize_metadata(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_normalize_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_metadata(item) for item in value)
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, bytes | bytearray | memoryview):
        image = _bytes_to_pil(bytes(value))
        return image if image is not None else value
    if isinstance(value, str):
        if value.startswith("data:"):
            decoded = _decode_base64(value)
            image = _bytes_to_pil(decoded)
            return image if image is not None else value
        decoded = _maybe_decode_base64(value)
        if decoded is not None:
            image = _bytes_to_pil(decoded)
            return image if image is not None else value
        path = os.path.expanduser(value)
        if os.path.isfile(path):
            data = _read_file(path)
            image = _bytes_to_pil(data)
            return image if image is not None else value
        return value
    return value


def _merge_metadata(requests: list[_ChatRequest]) -> dict[str, Any] | None:
    items = [req.metadata for req in requests if isinstance(req.metadata, dict)]
    if not items:
        return None
    if len(items) == 1:
        return items[0]

    def _clone(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: _clone(val) for key, val in value.items()}
        if isinstance(value, list):
            return [_clone(item) for item in value]
        if isinstance(value, tuple):
            return [_clone(item) for item in value]
        return value

    merged: dict[str, Any] = {}
    for item in items:
        for key, value in item.items():
            if isinstance(value, list | tuple | dict):
                merged.setdefault(key, []).append(_clone(value))
            elif key not in merged:
                merged[key] = value

    return merged


def _to_float_list(values: Any) -> list[float]:
    if torch.is_tensor(values):
        values = values.detach().cpu().tolist()
    elif isinstance(values, np.ndarray):
        values = values.tolist()
    elif isinstance(values, tuple):
        values = list(values)
    if isinstance(values, list):
        return [float(v) if v is not None else None for v in values]
    return [float(values)]


def _slice_scores(scores: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    sliced: dict[str, Any] = {}
    for key, values in scores.items():
        if isinstance(values, dict):
            nested: dict[str, list[float]] = {}
            for sub_key, sub_vals in values.items():
                if torch.is_tensor(sub_vals) or isinstance(sub_vals, np.ndarray):
                    chunk = sub_vals[start:end]
                else:
                    chunk = (
                        sub_vals[start:end] if isinstance(sub_vals, list) else sub_vals
                    )
                nested[sub_key] = _to_float_list(chunk)
            sliced[key] = nested
            continue
        if torch.is_tensor(values) or isinstance(values, np.ndarray):
            chunk = values[start:end]
        else:
            chunk = values[start:end] if isinstance(values, list) else values
        sliced[key] = _to_float_list(chunk)
    return sliced


def _extract_openai_content(content: Any) -> tuple[list[Any], list[str]] | None:
    if not isinstance(content, list):
        return None

    images: list[Any] = []
    texts: list[str] = []

    for item in content:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type in {"text", "input_text"}:
            text = item.get("text")
            if text is None:
                continue
            texts.append(str(text))
            continue
        if item_type in {"image_url", "input_image"}:
            image_value = item.get("image_url", item.get("image"))
            if isinstance(image_value, dict):
                image_value = image_value.get("url") or image_value.get("image_url")
            if image_value is None:
                raise ValueError("image_url item is missing url.")
            images.append(image_value)

    if not images:
        return None
    prompt = " ".join(texts).strip()
    prompts = [prompt for _ in images]
    return images, prompts


def _extract_message_items(messages: Any) -> tuple[list[Any], list[str]]:
    if not isinstance(messages, list):
        raise TypeError(f"messages must be a list, got {type(messages)}")

    images: list[Any] = []
    prompts: list[str] = []

    for message in messages:
        if not isinstance(message, dict):
            continue
        if "content" in message:
            extracted = _extract_openai_content(message.get("content"))
            if extracted is not None:
                content_images, content_prompts = extracted
                images.extend(content_images)
                prompts.extend(content_prompts)
                continue
        if "image" not in message and "images" not in message:
            continue

        image_value = message.get("images", message.get("image"))
        if image_value is None:
            raise ValueError("message is missing image")

        prompt = message.get("prompt")
        if prompt is None:
            prompt = message.get("text")
        if prompt is None and isinstance(message.get("content"), str):
            prompt = message.get("content")
        prompt_text = "" if prompt is None else str(prompt)

        for image in _as_list(image_value):
            images.append(image)
            prompts.append(prompt_text)

    return images, prompts


def _openai_response(model: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"reward-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(payload)},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def build_reward_service(
    *,
    max_batch_size: int = 32,
    batch_wait_timeout_s: float = 0.01,
    max_ongoing_requests: int = 5120,
):
    app = FastAPI()

    @serve.deployment(max_ongoing_requests=max_ongoing_requests)
    @serve.ingress(app)
    class RewardService:
        def __init__(self, score_dict: dict[str, Any], device: str = "cuda"):
            self.scorer = multi_score(device, score_dict)

        @app.post("/v1/chat/completions")
        async def chat(self, payload: dict[str, Any]):
            result = await self.chat_batch(payload)
            if isinstance(result, dict) and "error" in result:
                raise HTTPException(status_code=400, detail=result["error"])
            return result

        @serve.batch(
            max_batch_size=max_batch_size, batch_wait_timeout_s=batch_wait_timeout_s
        )
        async def chat_batch(self, requests: list[dict[str, Any]]):
            outputs: list[dict[str, Any]] = [{} for _ in requests]
            normalized: list[_ChatRequest] = []

            for idx, payload in enumerate(requests):
                try:
                    if not isinstance(payload, dict):
                        raise TypeError(
                            f"Request payload must be dict, got {type(payload)}."
                        )
                    messages = payload.get("messages")
                    images_raw, prompts = _extract_message_items(messages)
                    if not images_raw:
                        raise ValueError("No images found in messages.")

                    input_format = payload.get("input_format")
                    images = _normalize_images(images_raw, input_format)
                    if len(prompts) != len(images):
                        if len(prompts) == 1 and len(images) > 1:
                            prompts = prompts * len(images)
                        else:
                            raise ValueError(
                                f"Expected {len(images)} prompts, got {len(prompts)}."
                            )

                    metadata = payload.get("metadata")
                    if metadata is not None:
                        metadata = _normalize_metadata(metadata)

                    model = str(payload.get("model", "reward"))
                    normalized.append(
                        _ChatRequest(
                            index=idx,
                            model=model,
                            images=images,
                            prompts=prompts,
                            metadata=metadata,
                        )
                    )
                except Exception as exc:
                    outputs[idx] = {"error": str(exc)}

            if not normalized:
                return outputs

            try:
                flat_images: list[Any] = []
                flat_prompts: list[str] = []
                offsets: list[tuple[int, int, int, str]] = []
                cursor = 0
                for req in normalized:
                    count = len(req.images)
                    flat_images.extend(req.images)
                    flat_prompts.extend(req.prompts)
                    offsets.append((req.index, cursor, cursor + count, req.model))
                    cursor += count

                merged_metadata = _merge_metadata(normalized)
                scores, _ = self.scorer(
                    flat_images,
                    prompts=flat_prompts,
                    metadata=merged_metadata,
                )

                for index, start, end, model in offsets:
                    payload = _slice_scores(scores, start, end)
                    outputs[index] = _openai_response(model, payload)
            except Exception as exc:
                for req in normalized:
                    outputs[req.index] = {"error": str(exc)}

            return outputs

    return RewardService
