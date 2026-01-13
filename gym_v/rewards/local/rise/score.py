import base64
import io
import importlib.util
import os
from pathlib import Path
from typing import Iterable, List

from flow_grpo.rewards.local.async_utils import (
    build_async_client,
    gather_with_concurrency,
    retry_with_backoff,
    run_async,
)

def _resolve_rise_root(root: str | None) -> Path:
    if root:
        return Path(root)
    env_root = os.getenv("FLOW_GRPO_RISE_ROOT")
    if env_root:
        return Path(env_root)
    return Path("/Users/ljq/Desktop/GR_Bench/Bagel/eval/gen/rise")


def _load_rise_utils(rise_root: Path):
    utils_path = rise_root / "utils.py"
    if not utils_path.exists():
        raise FileNotFoundError(f"rise utils.py not found under {rise_root}")
    spec = importlib.util.spec_from_file_location("rise_utils", utils_path)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError("Failed to load rise utils module.")
    spec.loader.exec_module(module)
    return module


def _image_to_data_url(image, fmt: str = "JPEG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{encoded}"


def _extract_scores(text: str) -> List[int] | None:
    import re

    matches = re.findall(r"\*?\*?Final Score\*?\*?:?\s*([\d*\s,\n]*)", text, re.IGNORECASE)
    numbers: List[int] = []
    if matches:
        for match in matches:
            extracted = re.findall(r"\d+", match.replace("\n", " "))
            if extracted:
                numbers.extend(map(int, extracted))
                break
        if numbers:
            return numbers
    matches = re.findall(r"\*?\*?Final Scores\*?\*?:?\s*([\d*\s,\n]*)", text, re.IGNORECASE)
    numbers = []
    if matches:
        for match in matches:
            extracted = re.findall(r"\d+", match.replace("\n", " "))
            if extracted:
                numbers.extend(map(int, extracted))
                break
        return numbers
    return None


def _calculate_score(category: str, consistency: float, reasoning: float, quality: float | None, consistency_free: bool) -> float:
    if category in ["temporal_reasoning", "causal_reasoning", "spatial_reasoning"]:
        if consistency_free:
            score = 0.2 * (quality or 0.0) + 0.8 * reasoning
        else:
            score = 0.3 * consistency + 0.5 * reasoning + 0.2 * (quality or 0.0)
    elif category == "logical_reasoning":
        score = 0.3 * consistency + 0.7 * reasoning
    else:
        score = 0.0
    if reasoning == 1:
        score = score * 0.5
        score = 1 if score < 1 else score
    return score


def _map_binary_score(value: int | None) -> float:
    if value is None:
        return 0.0
    return 4 * min(value, 1) + 1


def _get_meta(meta: dict, keys: Iterable[str], default=None):
    for key in keys:
        if key in meta:
            return meta[key]
    return default


class RiseScorer:
    def __init__(
        self,
        rise_root: str | None = None,
        model: str = "gpt-4.1-2025-04-14",
        azure_endpoint: str | None = None,
        api_version: str | None = "2024-03-01-preview",
        api_key: str | None = None,
        base_url: str | None = None,
        image_size: int = 768,
        max_concurrency: int | None = None,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        backoff_jitter: float = 0.2,
    ) -> None:
        self.utils = _load_rise_utils(_resolve_rise_root(rise_root))
        self.model = model
        self.client = build_async_client(
            azure_endpoint=azure_endpoint,
            api_version=api_version,
            api_key=api_key,
            base_url=base_url,
        )
        self.image_size = image_size
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.backoff_jitter = backoff_jitter

    async def _chat(self, prompt: str, images: List, max_tokens: int = 4096) -> str:
        content = [{"type": "text", "text": prompt}]
        for image in images:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": _image_to_data_url(image),
                        "detail": "high",
                    },
                }
            )
        async def _call():
            response = await self.client.chat.completions.create(
                model=self.model,
                stream=False,
                messages=[{"role": "user", "content": content}],
                max_tokens=max_tokens,
                temperature=0,
            )
            return response.choices[0].message.content.strip()

        return await retry_with_backoff(
            _call,
            attempts=self.max_retries,
            base_delay=self.backoff_base,
            max_delay=self.backoff_max,
            jitter=self.backoff_jitter,
        )

    async def evaluate_sample(self, image, prompt: str, meta: dict) -> tuple[float, dict]:
        category = meta.get("category")
        if not category:
            raise ValueError("rise reward requires metadata['category'] per sample.")

        instruction = meta.get("instruction", prompt)
        reference_text = _get_meta(meta, ["reference", "reference_txt"])
        source_image = _get_meta(meta, ["source_image", "input_image", "origin_image", "ref_image"])
        reference_image = _get_meta(meta, ["reference_image", "reference_img"])
        reasoning_image = _get_meta(meta, ["reasoning_image", "reasoning_img"])
        use_input_for_reasoning = bool(meta.get("use_input_for_reasoning") or reasoning_image is not None)
        consistency_free = bool(meta.get("consistency_free"))

        consistency_text = None
        reasoning_text = None
        quality_text = None

        if not consistency_free:
            if source_image is None:
                raise ValueError("rise reward requires source_image for consistency evaluation.")

        if category in ["temporal_reasoning", "causal_reasoning"]:
            if not consistency_free:
                prompt_cons = self.utils.prompt_consist.format(instruct=instruction)
                consistency_text = await self._chat(prompt_cons, [source_image, image])
            prompt_rea = self.utils.prompt_reasoning_w_input if use_input_for_reasoning else self.utils.prompt_reasoning
            prompt_rea = prompt_rea.format(instruct=instruction, reference=reference_text or "")
            rea_images = [source_image, image] if use_input_for_reasoning else [image]
            reasoning_text = await self._chat(prompt_rea, rea_images)
            quality_text = await self._chat(self.utils.prompt_generation, [image])

        elif category == "spatial_reasoning":
            if not consistency_free:
                prompt_cons = self.utils.prompt_spatial_cons.format(instruct=instruction)
                consistency_text = await self._chat(prompt_cons, [source_image, image])
            if reference_image is not None:
                prompt_rea = self.utils.prompt_spatial_ref_img.format(instruct=instruction)
                reasoning_text = await self._chat(prompt_rea, [reference_image, image])
            else:
                prompt_rea = self.utils.prompt_spatial_ref_w_input if use_input_for_reasoning else self.utils.prompt_spatial_ref
                prompt_rea = prompt_rea.format(instruct=instruction, reference=reference_text or "")
                rea_images = [source_image, image] if use_input_for_reasoning else [image]
                reasoning_text = await self._chat(prompt_rea, rea_images)
            quality_text = await self._chat(self.utils.prompt_spatial_qual, [image])

        elif category == "logical_reasoning":
            if not consistency_free:
                if source_image is None:
                    raise ValueError("rise reward requires source_image for logical consistency evaluation.")
                if reference_text is not None:
                    prompt_cons = self.utils.prompt_logical_cons_ans.format(instruct=instruction, reference=reference_text)
                else:
                    prompt_cons = self.utils.prompt_logical_cons.format(instruct=instruction)
                consistency_text = await self._chat(prompt_cons, [source_image, image])
            if reference_text is not None:
                prompt_rea = self.utils.prompt_logical_txt.format(reference=reference_text)
                reasoning_text = await self._chat(prompt_rea, [image])
            else:
                if reference_image is None:
                    raise ValueError("rise reward requires reference_image or reference text for logical reasoning.")
                prompt_rea = self.utils.prompt_logical_img_wo_q if meta.get("reasoning_wo_ins") else self.utils.prompt_logical_img
                prompt_rea = prompt_rea.format(instruct=instruction)
                reasoning_text = await self._chat(prompt_rea, [reference_image, image])
        else:
            raise ValueError(f"Unknown rise category '{category}'.")

        consistency_score = _extract_scores(consistency_text) if consistency_text else None
        reasoning_score = _extract_scores(reasoning_text) if reasoning_text else None
        quality_score = _extract_scores(quality_text) if quality_text else None

        cons_value = consistency_score[0] if consistency_score else None
        rea_value = reasoning_score[0] if reasoning_score else None
        qua_value = quality_score[0] if quality_score else None

        if category == "logical_reasoning":
            cons_value = _map_binary_score(cons_value)
            rea_value = _map_binary_score(rea_value)

        final_score = _calculate_score(
            category=category,
            consistency=cons_value or 0.0,
            reasoning=rea_value or 0.0,
            quality=qua_value,
            consistency_free=consistency_free,
        )
        extra = {
            "rise_category": category,
            "rise_consistency": cons_value,
            "rise_reasoning": rea_value,
            "rise_quality": qua_value,
            "rise_raw_consistency": consistency_text,
            "rise_raw_reasoning": reasoning_text,
            "rise_raw_quality": quality_text,
        }
        return final_score, extra

    async def _evaluate_batch(
        self,
        images: Iterable,
        prompts: Iterable[str],
        meta_list: Iterable[dict],
    ) -> tuple[List[float], List[dict]]:
        tasks = [self.evaluate_sample(image, prompt, meta) for image, prompt, meta in zip(images, prompts, meta_list)]
        # Evaluate samples concurrently; each sample still runs its own prompt chain in order.
        results = await gather_with_concurrency(self.max_concurrency, tasks)
        scores = [score for score, _ in results]
        extras = [extra for _, extra in results]
        return scores, extras

    def __call__(
        self,
        images: Iterable,
        prompts: Iterable[str],
        meta_list: Iterable[dict],
    ) -> tuple[List[float], List[dict]]:
        # Sync wrapper for async batch evaluation.
        return run_async(self._evaluate_batch(images, prompts, meta_list))
