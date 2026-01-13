import base64
import io
import json
from typing import Iterable, List, Mapping

from flow_grpo.rewards.local.async_utils import (
    build_async_client,
    gather_with_concurrency,
    retry_with_backoff,
    run_async,
)


def _image_to_data_url(image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{encoded}"


def _extract_scores_and_average(entry: str) -> float | None:
    lines = entry.splitlines()
    scores: List[int] = []
    for line in lines:
        parts = line.strip().split(": ")
        if len(parts) == 2 and parts[1].isdigit():
            scores.append(int(parts[1]))
    if scores:
        return round(sum(scores) / len(scores), 2)
    return None


def _load_prompts(path: str) -> Mapping[str, str]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class ImgEditScorer:
    def __init__(
        self,
        prompts: Mapping[str, str] | None = None,
        prompts_path: str | None = None,
        model: str = "gpt-4o-2024-11-20",
        azure_endpoint: str | None = None,
        api_version: str | None = "2024-03-01-preview",
        api_key: str | None = None,
        base_url: str | None = None,
        max_concurrency: int | None = None,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        backoff_jitter: float = 0.2,
    ) -> None:
        if prompts is None and prompts_path is None:
            raise ValueError("imgedit scorer requires prompts mapping or prompts_path.")
        if prompts is None:
            prompts = _load_prompts(prompts_path)
        self.prompts = prompts
        self.model = model
        self.client = build_async_client(
            azure_endpoint=azure_endpoint,
            api_version=api_version,
            api_key=api_key,
            base_url=base_url,
        )
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.backoff_jitter = backoff_jitter

    def _build_prompt(self, edit_prompt: str, edit_type: str) -> str:
        if edit_type not in self.prompts:
            raise ValueError(f"Unknown edit_type '{edit_type}' for imgedit scorer.")
        return self.prompts[edit_type].replace("<edit_prompt>", edit_prompt)

    async def _score_one(self, src, edited, prompt: str, edit_type: str) -> tuple[float, str]:
        full_prompt = self._build_prompt(prompt, edit_type)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": full_prompt},
                    {"type": "image_url", "image_url": {"url": _image_to_data_url(src)}},
                    {"type": "image_url", "image_url": {"url": _image_to_data_url(edited)}},
                ],
            }
        ]

        async def _call():
            response = await self.client.chat.completions.create(
                model=self.model,
                stream=False,
                messages=messages,
            )
            return response.choices[0].message.content if hasattr(response, "choices") else str(response)

        content = await retry_with_backoff(
            _call,
            attempts=self.max_retries,
            base_delay=self.backoff_base,
            max_delay=self.backoff_max,
            jitter=self.backoff_jitter,
        )
        avg = _extract_scores_and_average(content)
        score = 0.0 if avg is None else float(avg)
        return score, content

    async def _evaluate_batch(
        self,
        source_images: Iterable,
        edited_images: Iterable,
        edit_prompts: Iterable[str],
        edit_types: Iterable[str],
    ) -> tuple[List[float], List[str]]:
        tasks = [
            self._score_one(src, edited, prompt, edit_type)
            for src, edited, prompt, edit_type in zip(source_images, edited_images, edit_prompts, edit_types)
        ]
        # Run edits concurrently (optionally capped).
        results = await gather_with_concurrency(self.max_concurrency, tasks)
        scores = [score for score, _ in results]
        outputs = [output for _, output in results]
        return scores, outputs

    def __call__(
        self,
        source_images: Iterable,
        edited_images: Iterable,
        edit_prompts: Iterable[str],
        edit_types: Iterable[str],
    ) -> tuple[List[float], List[str]]:
        # Keep a sync entrypoint for existing callers.
        return run_async(self._evaluate_batch(source_images, edited_images, edit_prompts, edit_types))
