#!/usr/bin/env python3
"""Evaluate environments with DIFFICULTY_PRESETS using a VLM via OpenRouter API."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from threading import Lock
import time
import traceback

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image
import requests

import gym_v
from gym_v.envs.registration import load_env_creator, registry

# ── Known broken (env_id, difficulty) pairs ──────────────────────────────────
KNOWN_BROKEN: set[tuple[str, int | str]] = set()

# Rate limiter
_rate_lock = Lock()
_last_call_times: list[float] = []
MAX_REQUESTS_PER_SECOND = 5


def _rate_limit():
    """Simple sliding-window rate limiter: max MAX_REQUESTS_PER_SECOND req/s."""
    with _rate_lock:
        now = time.time()
        # Remove timestamps older than 1 second
        while _last_call_times and _last_call_times[0] < now - 1.0:
            _last_call_times.pop(0)
        if len(_last_call_times) >= MAX_REQUESTS_PER_SECOND:
            sleep_time = 1.0 - (now - _last_call_times[0])
            if sleep_time > 0:
                time.sleep(sleep_time)
        _last_call_times.append(time.time())


def call_openrouter(
    image: Image.Image | list[Image.Image],
    text: str,
    api_key: str,
    model: str = "qwen/qwen-2.5-vl-7b-instruct",
    max_retries: int = 3,
) -> str:
    """Send image + text to OpenRouter and return the model's answer."""
    # Handle list of images: use the first one
    if isinstance(image, list):
        if len(image) == 0:
            raise ValueError("Empty image list")
        image = image[0]

    buf = BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                    {
                        "type": "text",
                        "text": text
                        + "\n\nPlease provide ONLY the answer, nothing else.",
                    },
                ],
            }
        ],
        "max_tokens": 512,
    }

    last_exc = None
    for attempt in range(max_retries):
        _rate_limit()
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            last_exc = e
            wait = 2**attempt
            print(f"    [retry {attempt + 1}/{max_retries}] {e}, waiting {wait}s")
            time.sleep(wait)

    raise RuntimeError(f"API call failed after {max_retries} retries: {last_exc}")


def get_envs_with_presets() -> list[tuple[str, dict[int, dict]]]:
    """Return [(env_id, DIFFICULTY_PRESETS)] for all registered envs that have presets."""
    results = []
    for env_id, spec in sorted(registry.items()):
        if spec.entry_point is None:
            continue
        try:
            cls = (
                spec.entry_point
                if callable(spec.entry_point)
                else load_env_creator(spec.entry_point)
            )
            if hasattr(cls, "DIFFICULTY_PRESETS") and cls.DIFFICULTY_PRESETS:
                results.append((env_id, cls.DIFFICULTY_PRESETS))
        except Exception:
            pass
    return results


def get_text_prompt(obs, info, agent_id: str, env) -> str:
    """Extract text prompt from observation, falling back to metadata or description."""
    ob = obs[agent_id]
    # Priority: ob.text > metadata['text_prompt'] > env.description
    if ob.text:
        return ob.text
    if ob.metadata and "text_prompt" in ob.metadata:
        return ob.metadata["text_prompt"]
    try:
        return env.unwrapped.description
    except Exception:
        return "What is the answer to this visual puzzle? Look at the image carefully."


def get_image(obs, agent_id: str) -> Image.Image | list[Image.Image]:
    """Extract image from observation."""
    return obs[agent_id].image


def get_oracle_answer(info, agent_id: str) -> str:
    """Extract oracle answer from info dict."""
    agent_info = info.get(agent_id, {})
    if isinstance(agent_info, dict):
        return str(agent_info.get("oracle_answer", ""))
    return ""


def evaluate_single(
    env_id: str,
    difficulty: int | None,
    seed: int,
    attempt: int,
    api_key: str,
    model: str,
) -> dict:
    """Run one evaluation: reset env, query model, step, record result."""
    result = {
        "seed": seed,
        "attempt": attempt,
        "reward": 0.0,
        "model_answer": "",
        "oracle_answer": "",
        "error": None,
    }

    try:
        kwargs = {"disable_env_checker": True}
        if difficulty is not None:
            kwargs["difficulty"] = difficulty
        env = gym_v.make(env_id, **kwargs)

        obs, info = env.reset(seed=seed + attempt * 1000)
        agent_id = list(obs.keys())[0]

        image = get_image(obs, agent_id)
        text = get_text_prompt(obs, info, agent_id, env)
        oracle = get_oracle_answer(info, agent_id)
        result["oracle_answer"] = oracle

        model_answer = call_openrouter(image, text, api_key, model=model)
        result["model_answer"] = model_answer

        step_result = env.step({agent_id: model_answer})
        reward = step_result[1].get(agent_id, 0.0)
        result["reward"] = float(reward)

        env.close()
    except Exception as e:
        result["error"] = str(e)
        traceback.print_exc()

    return result


def run_evaluation(args):
    """Main evaluation loop."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        print("ERROR: Set OPENROUTER_API_KEY environment variable")
        sys.exit(1)

    model = args.model
    seeds = list(range(args.seeds))
    attempts = list(range(args.attempts))

    # Discover envs
    all_envs = get_envs_with_presets()
    if args.env_filter:
        all_envs = [(eid, p) for eid, p in all_envs if args.env_filter in eid]
    if args.max_envs and args.max_envs > 0:
        all_envs = all_envs[: args.max_envs]

    print(f"Model: {model}")
    print(f"Envs: {len(all_envs)}, Seeds: {len(seeds)}, Attempts: {len(attempts)}")
    print(f"Max workers: {args.max_workers}")
    print()

    results: dict[str, dict[str, list[dict]]] = {}
    total_evals = 0
    total_correct = 0

    for env_idx, (env_id, presets) in enumerate(all_envs):
        print(f"[{env_idx + 1}/{len(all_envs)}] {env_id}")
        difficulty_levels: list[int | None] = [None] + sorted(presets.keys())
        results[env_id] = {}

        for diff in difficulty_levels:
            diff_key = f"difficulty_{diff}" if diff is not None else "default"

            # Skip known broken
            if (env_id, diff if diff is not None else "default") in KNOWN_BROKEN:
                print(f"  {diff_key}: SKIPPED (known broken)")
                continue

            results[env_id][diff_key] = []
            tasks = []

            for seed in seeds:
                for attempt in attempts:
                    tasks.append((seed, attempt))

            eval_results = []
            with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                futures = {}
                for seed, attempt in tasks:
                    f = executor.submit(
                        evaluate_single,
                        env_id,
                        diff,
                        seed,
                        attempt,
                        api_key,
                        model,
                    )
                    futures[f] = (seed, attempt)

                for future in as_completed(futures):
                    seed, attempt = futures[future]
                    try:
                        r = future.result()
                        eval_results.append(r)
                    except Exception as e:
                        eval_results.append(
                            {
                                "seed": seed,
                                "attempt": attempt,
                                "reward": 0.0,
                                "model_answer": "",
                                "oracle_answer": "",
                                "error": str(e),
                            }
                        )

            results[env_id][diff_key] = sorted(
                eval_results, key=lambda x: (x["seed"], x["attempt"])
            )

            correct = sum(1 for r in eval_results if r["reward"] > 0)
            total = len(eval_results)
            total_evals += total
            total_correct += correct
            acc = correct / total * 100 if total > 0 else 0
            print(f"  {diff_key}: {correct}/{total} = {acc:.1f}%")

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.json"

    output = {
        "meta": {
            "model": model,
            "timestamp": datetime.now().isoformat(),
            "seeds": args.seeds,
            "attempts": args.attempts,
            "max_envs": args.max_envs,
            "total_evals": total_evals,
            "total_correct": total_correct,
        },
        "results": results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_path}")
    print(
        f"Total: {total_correct}/{total_evals} = {total_correct / total_evals * 100:.1f}%"
        if total_evals > 0
        else "No evaluations run"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate gym-v envs with VLM via OpenRouter"
    )
    parser.add_argument(
        "--model", default="qwen/qwen-2.5-vl-7b-instruct", help="OpenRouter model ID"
    )
    parser.add_argument(
        "--max-envs", type=int, default=3, help="Max number of envs to evaluate (0=all)"
    )
    parser.add_argument("--seeds", type=int, default=3, help="Number of seeds (0..N-1)")
    parser.add_argument(
        "--attempts", type=int, default=2, help="Number of attempts per seed"
    )
    parser.add_argument(
        "--env-filter",
        type=str,
        default=None,
        help="Filter env_id by pattern (substring match)",
    )
    parser.add_argument(
        "--max-workers", type=int, default=3, help="Max parallel API workers"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/difficulty_eval",
        help="Output directory",
    )
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
