"""VLMEvalKit environment wrapper for gym-v."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

# Direct imports from VLMEvalKit
# This assumes vlmeval is installed and available in the environment
from vlmeval.dataset import build_dataset
from vlmeval.dataset.utils import build_judge
from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item
from vlmeval.dataset.utils.vqa_eval import process_line
from vlmeval.smp import listinstr, load_env

from gym_v import Env, Observation, get_logger

logger = get_logger()

# Optional imports for specific datasets - keeping these as safe imports only if the files might not exist
# in older versions of VLMEvalKit, but assuming standard installation they should be there.
try:
    from vlmeval.dataset.utils.mathvista import (
        MathVista_auxeval,
        post_check as mathvista_post_check,
    )
except ImportError:
    MathVista_auxeval = None
    mathvista_post_check = None

try:
    from vlmeval.dataset.utils.mathv import (
        MATH_V_auxeval,
        post_check as mathv_post_check,
    )
except ImportError:
    MATH_V_auxeval = None
    mathv_post_check = None

# Initialize VLMEvalKit environment variables
load_env()


class VLMEvalEnv(Env):
    """Environment backed by VLMEvalKit datasets.

    This environment allows using any dataset supported by VLMEvalKit as a gym environment.
    It supports various evaluation metrics including MCQ extraction and VQA scoring.

    Args:
        dataset_name: Name of the dataset in VLMEvalKit (e.g., 'MMBench_DEV_EN', 'TextVQA_VAL')
        judge_model: Name of the judge model (e.g., 'gpt-4o') or config dict for evaluation (if needed).
                     If None, will use 'exact_matching' or default heuristics.
        reward_correct: Reward for correct answer (or max score).
        reward_incorrect: Reward for incorrect answer (or min score).
        image_mode: 'pil' (default) returns PIL Image, 'path' returns path string
    """

    def __init__(
        self,
        dataset_name: str,
        judge_model: str | dict | None = None,
        reward_correct: float = 1.0,
        reward_incorrect: float = 0.0,
        image_mode: str = "pil",
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dataset_name = dataset_name
        self.dataset = build_dataset(dataset_name)

        self._reward_correct = reward_correct
        self._reward_incorrect = reward_incorrect
        self._image_mode = image_mode

        # Initialize Judge Model if provided
        self.judge_model = None
        if judge_model:
            if isinstance(judge_model, str):
                if judge_model != "exact_matching":
                    self.judge_model = build_judge(model=judge_model)
            elif isinstance(judge_model, dict):
                self.judge_model = build_judge(**judge_model)

        if self.judge_model:
            logger.info(f"Initialized Judge Model: {self.judge_model}")

        self._current_idx = 0
        self._indices = list(range(len(self.dataset)))
        self._current_item = None

        logger.info(
            f"Initialized VLMEvalEnv with dataset: {dataset_name} ({len(self.dataset)} samples)"
        )
        logger.info(f"Dataset Type: {self.dataset.TYPE}")

    @property
    def description(self) -> str:
        return f"VLMEvalKit dataset: {self.dataset_name}\nTask: Answer the question based on the image."

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)

        # Shuffle indices if seed provided or first run
        if seed is not None:
            self.np_random.shuffle(self._indices)
            self._current_idx = 0

        # Get next sample
        idx = self._indices[self._current_idx % len(self._indices)]
        self._current_idx += 1

        item = self.dataset[idx]
        self._current_item = item

        # Load image
        img_paths = self.dataset.dump_image(item)
        if isinstance(img_paths, list):
            img_path = img_paths[0]  # Take first image for now
        else:
            img_path = img_paths

        if self._image_mode == "pil":
            image = Image.open(img_path).convert("RGB")
        else:
            image = img_path

        # Construct text prompt using official method
        try:
            prompt_parts = self.dataset.build_prompt(item)
            text_parts = [p["value"] for p in prompt_parts if p["type"] == "text"]
            text = "\n".join(text_parts)
        except Exception:
            # Fallback
            question = item.get("question", "")
            text = str(question)
            # Add options for MCQ if available
            options_text = []
            for opt in ["A", "B", "C", "D", "E"]:
                if opt in item and str(item[opt]) != "nan":
                    options_text.append(f"{opt}. {item[opt]}")
            if options_text:
                text += "\n" + "\n".join(options_text)

        obs = Observation(
            image=image,
            text=text,
            metadata={
                "index": idx,
                "dataset": self.dataset_name,
                "type": self.dataset.TYPE,
            },
        )

        return obs, {}

    def inner_step(
        self, action: str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self._current_item is None:
            raise RuntimeError("Call reset() before step()")

        # Construct a dictionary item similar to what VLMEvalKit expects during eval
        # It needs 'prediction' and 'answer' at minimum
        eval_item = self._current_item.copy()
        eval_item["prediction"] = action

        # --- Evaluation Logic Dispatch ---
        is_correct = False
        score = 0.0
        details = {}

        dataset_type = self.dataset.TYPE

        # Handle specialized VQA datasets that need custom judge logic
        # 1. MathVista
        if listinstr(["MathVista"], self.dataset_name) and MathVista_auxeval:
            if self.judge_model:
                aux_res = MathVista_auxeval(self.judge_model, eval_item)
                eval_item["res"] = aux_res["res"]
                eval_item["log"] = aux_res["log"]
            else:
                eval_item["res"] = action
                eval_item["log"] = "No judge model provided, using raw action."

            is_correct = mathvista_post_check(eval_item)
            score = self._reward_correct if is_correct else self._reward_incorrect
            details = {
                "method": "MathVista_auxeval",
                "res": eval_item.get("res"),
                "log": eval_item.get("log"),
            }

        # 2. MathVision (Math-V)
        elif listinstr(["MathVision"], self.dataset_name) and MATH_V_auxeval:
            if self.judge_model:
                aux_res = MATH_V_auxeval(self.judge_model, eval_item)
                eval_item["res"] = aux_res["res"]
                eval_item["log"] = aux_res["log"]
            else:
                eval_item["res"] = action
                eval_item["log"] = "No judge model provided"

            is_correct = mathv_post_check(eval_item)
            score = self._reward_correct if is_correct else self._reward_incorrect
            details = {"method": "MATH_V_auxeval", "res": eval_item.get("res")}

        # 3. Standard MCQ
        elif dataset_type == "MCQ":
            # Use extract_answer_from_item which handles Judge and Rule-based extraction
            res = extract_answer_from_item(
                self.judge_model, eval_item, dataset_name=self.dataset_name
            )
            pred_opt = res["opt"]
            gt_opt = eval_item.get("answer")

            # Simple comparison for MCQ
            if gt_opt and str(gt_opt) != "nan":
                is_correct = str(pred_opt).upper() == str(gt_opt).upper()

            score = self._reward_correct if is_correct else self._reward_incorrect
            details = {
                "extracted_option": pred_opt,
                "ground_truth": gt_opt,
                "log": res.get("log", ""),
            }

        # 4. Standard VQA
        elif dataset_type == "VQA":
            # Use process_line from VQA eval
            # Determine method based on dataset name (mimicking ImageVQADataset.evaluate_heuristic)
            method = "vqa_score"
            if listinstr(["TextVQA"], self.dataset_name):
                method = "vqa_score"
            elif listinstr(["ChartQA"], self.dataset_name):
                method = "relaxed_accuracy"
            elif listinstr(["OCRVQA", "GQA"], self.dataset_name):
                method = "accuracy"
            elif listinstr(["DocVQA", "InfoVQA"], self.dataset_name):
                method = "anls"

            res = process_line(eval_item, method=method)

            # Calculate final score from matches (usually a list of matches against multiple GTs)
            matches = res.get("match", [])
            if not matches:
                step_score = 0.0
            else:
                # Logic from hit_calculate in vqa_eval.py
                if listinstr(["TextVQA"], self.dataset_name):
                    step_score = np.mean(matches)
                elif listinstr(["DocVQA", "InfoVQA"], self.dataset_name):
                    anls_threshold = 0.5
                    val = 1 - np.min(matches)
                    step_score = 0.0 if val < anls_threshold else val
                elif listinstr(["ChartQA", "OCRVQA"], self.dataset_name):
                    step_score = np.max(matches)
                else:
                    step_score = np.mean(matches)

            score = step_score * self._reward_correct
            is_correct = step_score > 0.0
            details = {
                "method": method,
                "raw_score": step_score,
                "eval_gt": res.get("gt"),
                "eval_pred": res.get("pred"),
            }

        else:
            # Fallback for other types (e.g. Caption) or if unknown
            # Default to exact string match of stripped content
            gt = str(eval_item.get("answer", "")).strip()
            pred = action.strip()
            is_correct = gt.lower() == pred.lower()
            score = self._reward_correct if is_correct else self._reward_incorrect
            details = {"method": "fallback_exact_match"}

        info = {
            "correct": is_correct,
            "prediction": action,
            "ground_truth": self._current_item.get("answer"),
            "details": details,
        }

        # Single turn environment
        terminated = True
        truncated = False

        return self._last_obs(), float(score), terminated, truncated, info

    def _last_obs(self):
        return Observation(image=Image.new("RGB", (1, 1)), text="Terminated")

    def render(self) -> Image.Image:
        if self._current_item:
            img_paths = self.dataset.dump_image(self._current_item)
            p = img_paths[0] if isinstance(img_paths, list) else img_paths
            return Image.open(p).convert("RGB")
        return Image.new("RGB", (256, 256))
