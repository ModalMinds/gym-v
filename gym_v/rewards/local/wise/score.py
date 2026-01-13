import base64
import io
import re
from typing import Iterable, List, Tuple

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


def _extract_scores(evaluation_text: str) -> dict:
    score_pattern = r"\*{0,2}(Consistency|Realism|Aesthetic Quality)\*{0,2}\s*:?\s*(\d)"
    matches = re.findall(score_pattern, evaluation_text, re.IGNORECASE)

    scores = {
        "consistency": 0.0,
        "realism": 0.0,
        "aesthetic_quality": 0.0,
    }
    for key, value in matches:
        key = key.lower().replace(" ", "_")
        if key in scores:
            scores[key] = float(value)
    return scores


def _build_messages(prompt: str, explanation: str, image_data_url: str) -> list:
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a professional Vincennes image quality audit expert, please evaluate the image quality strictly according to the protocol.",
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Please evaluate strictly and return ONLY the three scores as requested.\n\n"
                        "# Text-to-Image Quality Evaluation Protocol\n\n"
                        "## System Instruction\n"
                        "You are an AI quality auditor for text-to-image generation. Apply these rules with ABSOLUTE RUTHLESSNESS. Only images meeting the HIGHEST standards should receive top scores.\n\n"
                        "**Input Parameters**  \n"
                        "- PROMPT: [User's original prompt to]  \n"
                        "- EXPLANATION: [Further explanation of the original prompt] \n"
                        "---\n\n"
                        "## Scoring Criteria\n\n"
                        "**Consistency (0-2):**  How accurately and completely the image reflects the PROMPT.\n"
                        "* **0 (Rejected):**  Fails to capture key elements of the prompt, or contradicts the prompt.\n"
                        "* **1 (Conditional):** Partially captures the prompt. Some elements are present, but not all, or not accurately.  Noticeable deviations from the prompt's intent.\n"
                        "* **2 (Exemplary):**  Perfectly and completely aligns with the PROMPT.  Every single element and nuance of the prompt is flawlessly represented in the image. The image is an ideal, unambiguous visual realization of the given prompt.\n\n"
                        "**Realism (0-2):**  How realistically the image is rendered.\n"
                        "* **0 (Rejected):**  Physically implausible and clearly artificial. Breaks fundamental laws of physics or visual realism.\n"
                        "* **1 (Conditional):** Contains minor inconsistencies or unrealistic elements.  While somewhat believable, noticeable flaws detract from realism.\n"
                        "* **2 (Exemplary):**  Achieves photorealistic quality, indistinguishable from a real photograph.  Flawless adherence to physical laws, accurate material representation, and coherent spatial relationships. No visual cues betraying AI generation.\n\n"
                        "**Aesthetic Quality (0-2):**  The overall artistic appeal and visual quality of the image.\n"
                        "* **0 (Rejected):**  Poor aesthetic composition, visually unappealing, and lacks artistic merit.\n"
                        "* **1 (Conditional):**  Demonstrates basic visual appeal, acceptable composition, and color harmony, but lacks distinction or artistic flair.\n"
                        "* **2 (Exemplary):**  Possesses exceptional aesthetic quality, comparable to a masterpiece.  Strikingly beautiful, with perfect composition, a harmonious color palette, and a captivating artistic style. Demonstrates a high degree of artistic vision and execution.\n\n"
                        "---\n\n"
                        "## Output Format\n\n"
                        "**Do not include any other text, explanations, or labels.** You must return only three lines of text, each containing a metric and the corresponding score, for example:\n\n"
                        "**Example Output:**\n"
                        "Consistency: 2\n"
                        "Realism: 1\n"
                        "Aesthetic Quality: 0\n\n"
                        "---\n\n"
                        "**IMPORTANT Enforcement:**\n\n"
                        "Be EXTREMELY strict in your evaluation. A score of '2' should be exceedingly rare and reserved only for images that truly excel and meet the highest possible standards in each metric. If there is any doubt, downgrade the score.\n\n"
                        "For **Consistency**, a score of '2' requires complete and flawless adherence to every aspect of the prompt, leaving no room for misinterpretation or omission.\n\n"
                        "For **Realism**, a score of '2' means the image is virtually indistinguishable from a real photograph in terms of detail, lighting, physics, and material properties.\n\n"
                        "For **Aesthetic Quality**, a score of '2' demands exceptional artistic merit, not just pleasant visuals.\n\n"
                        "--- \n"
                        "Here are the Prompt and EXPLANATION for this evaluation:\n"
                        f"PROMPT: \"{prompt}\"\n"
                        f"EXPLANATION: \"{explanation}\"\n"
                        "Please strictly adhere to the scoring criteria and follow the template format when providing your results."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data_url,
                    },
                },
            ],
        },
    ]


class WiseScorer:
    def __init__(
        self,
        model: str = "gpt-4o-2024-11-20",
        azure_endpoint: str | None = None,
        api_version: str | None = "2024-03-01-preview",
        api_key: str | None = None,
        base_url: str | None = None,
        weights: Tuple[float, float, float] = (0.7, 0.2, 0.1),
        max_concurrency: int | None = None,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        backoff_jitter: float = 0.2,
    ) -> None:
        self.model = model
        self.client = build_async_client(
            azure_endpoint=azure_endpoint,
            api_version=api_version,
            api_key=api_key,
            base_url=base_url,
        )
        self.weights = weights
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.backoff_jitter = backoff_jitter

    async def _score_one(self, image, prompt: str, explanation: str) -> tuple[float, dict, str]:
        image_url = _image_to_data_url(image)
        messages = _build_messages(prompt, explanation, image_url)

        async def _call():
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,
                max_tokens=2000,
                n=1,
            )
            return response.choices[0].message.content.strip()

        output_text = await retry_with_backoff(
            _call,
            attempts=self.max_retries,
            base_delay=self.backoff_base,
            max_delay=self.backoff_max,
            jitter=self.backoff_jitter,
        )
        score_dict = _extract_scores(output_text)
        total = (
            self.weights[0] * score_dict["consistency"]
            + self.weights[1] * score_dict["realism"]
            + self.weights[2] * score_dict["aesthetic_quality"]
        )
        return total, score_dict, output_text

    async def _evaluate_batch(
        self,
        images: Iterable,
        prompts: Iterable[str],
        explanations: Iterable[str],
    ) -> tuple[List[float], List[dict], List[str]]:
        tasks = [self._score_one(image, prompt, explanation) for image, prompt, explanation in zip(images, prompts, explanations)]
        # Run scorer calls concurrently (optionally capped).
        results = await gather_with_concurrency(self.max_concurrency, tasks)
        scores = [score for score, _, _ in results]
        components = [component for _, component, _ in results]
        outputs = [output for _, _, output in results]
        return scores, components, outputs

    def __call__(
        self,
        images: Iterable,
        prompts: Iterable[str],
        explanations: Iterable[str],
    ) -> tuple[List[float], List[dict], List[str]]:
        # Sync entrypoint for async scoring.
        return run_async(self._evaluate_batch(images, prompts, explanations))
