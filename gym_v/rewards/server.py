from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException
import numpy as np
import torch
from PIL import Image
from ray import serve

from flow_grpo.rewards import multi_score


@dataclass
class _NormalizedRequest:
    index: int
    images: list[Any]
    prompts: list[str]
    metadata_raw: Any
    metadata_list: list[Any] | None
    ref_images: list[Any] | None
    only_strict: bool
    mergeable: bool


def _decode_base64(value: str) -> bytes:
    if value.startswith("data:"):
        _, _, value = value.partition(",")
    return base64.b64decode(value)


def _explode_batch(images: Any) -> list[Any]:
    if isinstance(images, (list, tuple)):
        return list(images)
    if isinstance(images, (bytes, bytearray, memoryview, str, Image.Image)):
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
    if input_format == "base64":
        if isinstance(images, (list, tuple)):
            images = [_decode_base64(item) if isinstance(item, str) else item for item in images]
        elif isinstance(images, str):
            images = _decode_base64(images)
    return _explode_batch(images)


def _normalize_prompts(prompts: Any, expected: int) -> list[str]:
    if prompts is None:
        return [""] * expected
    if isinstance(prompts, str):
        return [prompts] * expected
    if isinstance(prompts, (list, tuple)):
        if len(prompts) != expected:
            raise ValueError(f"Expected {expected} prompts, got {len(prompts)}.")
        return [str(p) for p in prompts]
    raise TypeError(f"Unsupported prompts type: {type(prompts)}")


def _normalize_metadata(metadata: Any, expected: int) -> tuple[list[Any] | None, bool]:
    if metadata is None:
        return None, True
    if isinstance(metadata, dict) and "meta_datas" in metadata:
        meta_list = list(metadata["meta_datas"])
        if len(meta_list) != expected:
            raise ValueError(f"Expected {expected} metadata entries, got {len(meta_list)}.")
        return meta_list, True
    if isinstance(metadata, (list, tuple)):
        meta_list = list(metadata)
        if len(meta_list) != expected:
            raise ValueError(f"Expected {expected} metadata entries, got {len(meta_list)}.")
        return meta_list, True
    return metadata, False


def _normalize_ref_images(ref_images: Any, input_format: str | None, expected: int) -> list[Any] | None:
    if ref_images is None:
        return None
    normalized = _normalize_images(ref_images, input_format)
    if len(normalized) != expected:
        raise ValueError(f"Expected {expected} ref_images, got {len(normalized)}.")
    return normalized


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


def _slice_scores(scores: dict[str, Any], start: int, end: int) -> dict[str, list[float]]:
    sliced: dict[str, list[float]] = {}
    for key, values in scores.items():
        if torch.is_tensor(values) or isinstance(values, np.ndarray):
            chunk = values[start:end]
        else:
            chunk = values[start:end] if isinstance(values, list) else values
        sliced[key] = _to_float_list(chunk)
    return sliced


def build_reward_service(*, max_batch_size: int = 32, batch_wait_timeout_s: float = 0.01):
    app = FastAPI()

    @serve.deployment
    @serve.ingress(app)
    class RewardService:
        def __init__(self, score_dict: dict[str, Any], device: str = "cuda"):
            self.scorer = multi_score(device, score_dict)
            self.needs_ref_images = "image_similarity" in score_dict

        @app.post("/score")
        async def score_route(self, payload: dict[str, Any]):
            result = await self.score(payload)
            if isinstance(result, dict) and "error" in result:
                raise HTTPException(status_code=400, detail=result["error"])
            return result

        @serve.batch(max_batch_size=max_batch_size, batch_wait_timeout_s=batch_wait_timeout_s)
        async def score(self, requests: list[dict[str, Any]]):
            outputs: list[dict[str, Any]] = [{} for _ in requests]
            normalized: list[_NormalizedRequest] = []

            for idx, payload in enumerate(requests):
                try:
                    if not isinstance(payload, dict):
                        raise TypeError(f"Request payload must be dict, got {type(payload)}.")
                    input_format = payload.get("input_format")
                    images = _normalize_images(payload.get("images"), input_format)
                    prompts = _normalize_prompts(payload.get("prompts"), len(images))
                    metadata_raw = payload.get("metadata")
                    metadata_list, mergeable = _normalize_metadata(metadata_raw, len(images))
                    ref_images = _normalize_ref_images(payload.get("ref_images"), input_format, len(images))
                    only_strict = bool(payload.get("only_strict", True))

                    if self.needs_ref_images and ref_images is None:
                        raise ValueError("ref_images is required for image_similarity reward.")

                    normalized.append(
                        _NormalizedRequest(
                            index=idx,
                            images=images,
                            prompts=prompts,
                            metadata_raw=metadata_raw,
                            metadata_list=metadata_list if mergeable else None,
                            ref_images=ref_images,
                            only_strict=only_strict,
                            mergeable=mergeable,
                        )
                    )
                except Exception as exc:
                    outputs[idx] = {"error": str(exc)}

            mergeable = [req for req in normalized if req.mergeable]
            non_mergeable = [req for req in normalized if not req.mergeable]

            groups: dict[bool, list[_NormalizedRequest]] = {}
            for req in mergeable:
                groups.setdefault(req.only_strict, []).append(req)

            for only_strict, group in groups.items():
                try:
                    flat_images: list[Any] = []
                    flat_prompts: list[str] = []
                    flat_meta: list[Any] = []
                    flat_refs: list[Any] | None = [] if self.needs_ref_images else None
                    meta_used = False
                    offsets: list[tuple[int, int]] = []
                    cursor = 0

                    for req in group:
                        count = len(req.images)
                        flat_images.extend(req.images)
                        flat_prompts.extend(req.prompts)
                        offsets.append((cursor, cursor + count))
                        cursor += count

                        if req.metadata_list is None:
                            flat_meta.extend([None] * count)
                        else:
                            meta_used = True
                            flat_meta.extend(req.metadata_list)

                        if self.needs_ref_images and flat_refs is not None:
                            if req.ref_images is None:
                                raise ValueError("ref_images is required for image_similarity reward.")
                            flat_refs.extend(req.ref_images)

                    metadata_payload = flat_meta if meta_used else None
                    scores, _ = self.scorer(
                        flat_images,
                        prompts=flat_prompts,
                        metadata=metadata_payload,
                        ref_images=flat_refs,
                        only_strict=only_strict,
                    )
                    for req, (start, end) in zip(group, offsets):
                        outputs[req.index] = _slice_scores(scores, start, end)
                except Exception as exc:
                    for req in group:
                        outputs[req.index] = {"error": str(exc)}

            for req in non_mergeable:
                try:
                    scores, _ = self.scorer(
                        req.images,
                        prompts=req.prompts,
                        metadata=req.metadata_raw,
                        ref_images=req.ref_images,
                        only_strict=req.only_strict,
                    )
                    outputs[req.index] = _slice_scores(scores, 0, len(req.images))
                except Exception as exc:
                    outputs[req.index] = {"error": str(exc)}

            return outputs

    return RewardService
