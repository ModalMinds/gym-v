from flow_grpo.rewards.local.async_utils import (
    build_async_client,
    gather_with_concurrency,
    retry_with_backoff,
    run_async,
)


class UnifiedRewardScorer:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:17140/v1",
        api_key: str = "flowgrpo",
        model: str = "UnifiedReward-7b-v1.5",
        max_concurrency: int | None = None,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        backoff_jitter: float = 0.2,
    ) -> None:
        import base64
        import re
        from io import BytesIO

        self._base64 = base64
        self._re = re
        self._BytesIO = BytesIO
        self._client = build_async_client(
            azure_endpoint=None,
            api_version=None,
            api_key=api_key,
            base_url=base_url,
        )
        self._model = model
        self._max_concurrency = max_concurrency
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._backoff_jitter = backoff_jitter

    def _pil_image_to_base64(self, image) -> str:
        buffered = self._BytesIO()
        image.save(buffered, format="PNG")
        encoded = self._base64.b64encode(buffered.getvalue()).decode("utf-8")
        return f"data:image;base64,{encoded}"

    def _extract_scores(self, text_outputs: list[str]) -> list[float]:
        scores: list[float] = []
        pattern = r"Final Score:\s*([1-5](?:\.\d+)?)"
        for text in text_outputs:
            match = self._re.search(pattern, text)
            if match:
                try:
                    scores.append(float(match.group(1)))
                except ValueError:
                    scores.append(0.0)
            else:
                scores.append(0.0)
        return scores

    async def _evaluate_image(self, prompt: str, image) -> str:
        question = (
            "<image>\n"
            "You are given a text caption and a generated image based on that caption. "
            "Your task is to evaluate this image based on two key criteria:\n"
            "1. Alignment with the Caption: Assess how well this image aligns with the provided caption. "
            "Consider the accuracy of depicted objects, their relationships, and attributes as described in the caption.\n"
            "2. Overall Image Quality: Examine the visual quality of this image, including clarity, detail preservation, "
            "color accuracy, and overall aesthetic appeal.\n"
            "Based on the above criteria, assign a score from 1 to 5 after 'Final Score:'.\n"
            f"Your task is provided as follows:\nText Caption: [{prompt}]"
        )
        images_base64 = self._pil_image_to_base64(image)
        async def _call():
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": images_base64}},
                            {"type": "text", "text": question},
                        ],
                    },
                ],
                temperature=0,
            )
            return response.choices[0].message.content

        return await retry_with_backoff(
            _call,
            attempts=self._max_retries,
            base_delay=self._backoff_base,
            max_delay=self._backoff_max,
            jitter=self._backoff_jitter,
        )

    async def _evaluate_batch(self, images, prompts: list[str]) -> list[str]:
        tasks = [self._evaluate_image(prompt, img) for prompt, img in zip(prompts, images)]
        # Run image scoring concurrently (optionally capped).
        return await gather_with_concurrency(self._max_concurrency, tasks)

    def __call__(self, images, prompts: list[str]) -> list[float]:
        # Bridge async batch scoring back to sync callers.
        text_outputs = run_async(self._evaluate_batch(images, prompts))
        raw_scores = self._extract_scores(text_outputs)
        return [sc / 5.0 for sc in raw_scores]
