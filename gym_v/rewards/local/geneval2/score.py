import base64
import io
import math
from typing import Iterable, List, Sequence

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def _pil_to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _numeric_string(number: str) -> str:
    mapping = {
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
    }
    return mapping.get(number, "other")


def _geometric_mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    if any(v <= 0 for v in values):
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


class Geneval2Scorer:
    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-VL-8B-Instruct",
        device: str | torch.device = "cuda",
        torch_dtype: torch.dtype | str = "auto",
        device_map: str | None = None,
    ) -> None:
        if device_map is None:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name_or_path,
                torch_dtype=torch_dtype,
            ).to(device)
        else:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name_or_path,
                torch_dtype=torch_dtype,
                device_map=device_map,
            )
        self.model.eval()
        self.model.requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(model_name_or_path)

    def _send_message_with_image(
        self,
        prompt: str,
        image: Image.Image,
        answer_list: Iterable[str] | None = None,
    ) -> tuple[str, float | None]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": _pil_to_data_url(image)},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )
        scores = outputs.scores[0]
        probs = torch.nn.functional.softmax(scores, dim=-1)

        lm_prob = None
        if answer_list:
            lm_prob = 0.0
            for answer in answer_list:
                ans_token_id = self.processor.tokenizer.encode(answer)[0]
                lm_prob += probs[0, ans_token_id].item()
        argmax_token = self.processor.batch_decode([torch.argmax(probs)])[0]
        return argmax_token, lm_prob

    def vqa_score(self, prompt: str, image: Image.Image) -> float:
        message_prompt = f'Does this image show "{prompt}"? Answer the question with Yes or No.'
        _, ans_prob = self._send_message_with_image(
            message_prompt,
            image,
            answer_list=["Yes", "yes", " yes", " Yes"],
        )
        return 0.0 if ans_prob is None else ans_prob

    def tifa(self, vqa_list: Sequence[Sequence[str]], image: Image.Image) -> tuple[float, List[float]]:
        score = 0
        score_list: List[float] = []
        for question, answer in vqa_list:
            if question.startswith("How many"):
                answer_list = [
                    answer,
                    answer.capitalize(),
                    f" {answer}",
                    f" {answer.capitalize()}",
                    _numeric_string(answer),
                    f" {_numeric_string(answer)}",
                ]
            else:
                answer_list = ["Yes", "yes", " yes", " Yes"]
            pred, _ = self._send_message_with_image(
                f"{question} Answer in one word.",
                image,
                answer_list=answer_list,
            )
            if pred.lower() in [a.lower() for a in answer_list]:
                score += 1
                score_list.append(1.0)
            else:
                score_list.append(0.0)
        score = score / len(vqa_list) if vqa_list else 0.0
        return score, score_list

    def soft_tifa(self, vqa_list: Sequence[Sequence[str]], image: Image.Image) -> tuple[float, List[float]]:
        score = 0.0
        score_list: List[float] = []
        for question, answer in vqa_list:
            if question.startswith("How many"):
                answer_list = [
                    answer,
                    answer.capitalize(),
                    f" {answer}",
                    f" {answer.capitalize()}",
                    _numeric_string(answer),
                    f" {_numeric_string(answer)}",
                ]
            else:
                answer_list = ["Yes", "yes", " yes", " Yes"]
            _, ans_prob = self._send_message_with_image(
                f"{question} Answer in one word.",
                image,
                answer_list=answer_list,
            )
            value = 0.0 if ans_prob is None else float(ans_prob)
            score += value
            score_list.append(value)
        score = score / len(vqa_list) if vqa_list else 0.0
        return score, score_list

    def evaluate(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        meta_list: Sequence[dict | None],
        method: str,
    ) -> tuple[List[float], List[List[float]]]:
        scores: List[float] = []
        score_lists: List[List[float]] = []
        for image, prompt, meta in zip(images, prompts, meta_list):
            meta = meta or {}
            meta_method = meta.get("method", method)
            vqa_list = meta.get("vqa_list")
            if meta_method == "vqascore":
                score = self.vqa_score(prompt, image)
                scores.append(score)
                score_lists.append([score])
                continue
            if not vqa_list:
                score = self.vqa_score(prompt, image)
                scores.append(score)
                score_lists.append([score])
                continue
            if meta_method == "tifa":
                score, score_list = self.tifa(vqa_list, image)
            else:
                score, score_list = self.soft_tifa(vqa_list, image)
                if meta_method == "soft_tifa_gm":
                    score = _geometric_mean(score_list)
            scores.append(score)
            score_lists.append(score_list)
        return scores, score_lists
