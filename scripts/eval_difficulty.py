#!/usr/bin/env python3
"""Evaluate environments with DIFFICULTY_PRESETS using a VLM via Azure or OpenRouter API."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
import socket
import sys
from threading import Lock
import time
import traceback

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image

import gym_v
from gym_v.envs.registration import load_env_creator, registry

# ── DNS patch for Clash fake-ip ──────────────────────────────────────────────
_orig_getaddrinfo = socket.getaddrinfo
AZURE_HOST = "linjl-ma65uv6u-eastus2.cognitiveservices.azure.com"
AZURE_REAL_IP = "20.62.58.5"


def _patched_getaddrinfo(host, port, *args, **kwargs):
    if host == AZURE_HOST:
        host = AZURE_REAL_IP
    return _orig_getaddrinfo(host, port, *args, **kwargs)


socket.getaddrinfo = _patched_getaddrinfo

# ── Azure Config ─────────────────────────────────────────────────────────────
AZURE_ENDPOINT = "https://linjl-ma65uv6u-eastus2.cognitiveservices.azure.com/"
AZURE_API_VERSION = "2025-03-01-preview"
AZURE_API_KEY = "BKMOdkGVJDlOYGcbdWFVj1irbBnBYftqZ3QeN8QvWuauy2ByU9o0JQQJ99BEACHYHv6XJ3w3AAAAACOGsGfg"
AZURE_DEPLOYMENT = "gpt-5.2"

# ── Rate limiter ─────────────────────────────────────────────────────────────
_rate_lock = Lock()
_last_call_times: list[float] = []
MAX_REQUESTS_PER_SECOND = 3


def _rate_limit():
    """Simple sliding-window rate limiter."""
    with _rate_lock:
        now = time.time()
        while _last_call_times and _last_call_times[0] < now - 1.0:
            _last_call_times.pop(0)
        if len(_last_call_times) >= MAX_REQUESTS_PER_SECOND:
            sleep_time = 1.0 - (now - _last_call_times[0])
            if sleep_time > 0:
                time.sleep(sleep_time)
        _last_call_times.append(time.time())


def encode_image(image: Image.Image) -> str:
    """Encode PIL Image to base64 PNG string."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def call_azure(
    image: Image.Image | list[Image.Image],
    text: str,
    max_retries: int = 3,
) -> str:
    """Send image + text to Azure GPT-5.2 and return the model's answer."""
    import httpx
    from openai import AzureOpenAI

    http_client = httpx.Client(
        trust_env=False, timeout=httpx.Timeout(60.0, connect=15.0)
    )
    client = AzureOpenAI(
        azure_endpoint=AZURE_ENDPOINT,
        api_key=AZURE_API_KEY,
        api_version=AZURE_API_VERSION,
        http_client=http_client,
    )

    # Handle list of images
    if isinstance(image, list):
        images = image if image else []
    else:
        images = [image] if image else []

    user_content = []
    for img in images:
        b64 = encode_image(img)
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            }
        )

    prompt = (
        text + "\n\nFirst think and then provide your answer in <answer>...</answer>."
    )
    user_content.append({"type": "text", "text": prompt})

    messages = [
        {
            "role": "system",
            "content": "You are an agent interacting with a vision-language environment.",
        },
        {"role": "user", "content": user_content},
    ]

    last_exc = None
    for attempt in range(max_retries):
        _rate_limit()
        try:
            response = client.chat.completions.create(
                model=AZURE_DEPLOYMENT,
                messages=messages,
            )
            raw = response.choices[0].message.content.strip()
            # Extract answer from <answer>...</answer> tags
            m = re.search(r"<answer>(.*?)</answer>", raw, re.DOTALL)
            return m.group(1).strip() if m else raw
        except Exception as e:
            last_exc = e
            wait = 3 * (2**attempt)
            print(
                f"    [retry {attempt + 1}/{max_retries}] {e}, waiting {wait}s",
                flush=True,
            )
            time.sleep(wait)

    raise RuntimeError(f"API call failed after {max_retries} retries: {last_exc}")


def call_openrouter(
    image: Image.Image | list[Image.Image],
    text: str,
    api_key: str,
    model: str = "qwen/qwen-2.5-vl-7b-instruct",
    max_retries: int = 3,
) -> str:
    """Send image + text to OpenRouter and return the model's answer."""
    import requests

    if isinstance(image, list):
        img = image[0] if image else None
    else:
        img = image
    if img is None:
        return ""

    b64 = encode_image(img)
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
                timeout=120,
            )
            resp.raise_for_status()
            time.sleep(5.0)
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            last_exc = e
            wait = 15 * (2**attempt)
            print(
                f"    [retry {attempt + 1}/{max_retries}] {e}, waiting {wait}s",
                flush=True,
            )
            time.sleep(wait)

    raise RuntimeError(f"API call failed after {max_retries} retries: {last_exc}")


# ── Env discovery ────────────────────────────────────────────────────────────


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
        except Exception:
            continue
        if hasattr(cls, "DIFFICULTY_PRESETS") and cls.DIFFICULTY_PRESETS:
            results.append((env_id, cls.DIFFICULTY_PRESETS))
    return results


def get_text_prompt(obs, info, agent_id: str, env) -> str:
    """Extract text prompt from observation."""
    ob = obs[agent_id]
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


# ── Evaluation ───────────────────────────────────────────────────────────────


def evaluate_single(
    env_id: str,
    difficulty: int | None,
    seed: int,
    attempt: int,
    backend: str,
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

        if backend == "azure":
            model_answer = call_azure(image, text)
        else:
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
    backend = args.backend
    api_key = ""
    model = args.model

    if backend == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            print("ERROR: Set OPENROUTER_API_KEY environment variable")
            sys.exit(1)
    elif backend == "azure":
        model = AZURE_DEPLOYMENT

    # Use a fixed RNG to generate reproducible but well-spread seeds
    seed_rng = random.Random(2026)
    seeds = sorted(seed_rng.sample(range(1, 100000), args.seeds))
    attempts = list(range(args.attempts))

    # Discover envs
    all_envs = get_envs_with_presets()
    if args.env_filter:
        filters = [f.strip() for f in args.env_filter.split(",")]
        all_envs = [(eid, p) for eid, p in all_envs if any(f in eid for f in filters)]
    if args.skip_envs:
        skip_set = set(args.skip_envs.split(","))
        all_envs = [(eid, p) for eid, p in all_envs if eid not in skip_set]
    if args.max_envs and args.max_envs > 0:
        all_envs = all_envs[: args.max_envs]

    # Resume: load existing results and skip completed envs
    results: dict[str, dict[str, list[dict]]] = {}
    total_evals = 0
    output_path = Path(args.output_dir) / "results.json"
    if args.resume and output_path.exists():
        with open(output_path) as f:
            prev = json.load(f)
        results = prev.get("results", {})
        done_ids = set(results.keys())
        skipped = sum(1 for eid, _ in all_envs if eid in done_ids)
        all_envs = [(eid, p) for eid, p in all_envs if eid not in done_ids]
        for diffs in results.values():
            for recs in diffs.values():
                total_evals += len(recs)
        print(
            f"Resumed: skipping {skipped} completed envs, {total_evals} existing evals",
            flush=True,
        )

    print(f"Backend: {backend}, Model: {model}", flush=True)
    print(
        f"Envs: {len(all_envs)}, Seeds: {len(seeds)}, Attempts: {len(attempts)}",
        flush=True,
    )
    print(f"Max workers: {args.max_workers}", flush=True)
    print(flush=True)

    total_evals = 0
    total_correct = 0

    for env_idx, (env_id, presets) in enumerate(all_envs):
        print(f"[{env_idx + 1}/{len(all_envs)}] {env_id}", flush=True)
        difficulty_levels: list[int] = sorted(presets.keys())
        results[env_id] = {}

        for diff in difficulty_levels:
            diff_key = f"difficulty_{diff}"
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
                        backend,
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

            total = len(eval_results)
            avg_reward = sum(r["reward"] for r in eval_results) / total if total else 0
            total_evals += total
            total_correct += sum(r["reward"] for r in eval_results)
            print(f"  {diff_key}: avg_reward={avg_reward:.3f} (n={total})", flush=True)

        # Save intermediate results after each env
        _save_results(args, results, total_evals, total_correct, model)

    print(
        f"\nTotal: {total_correct}/{total_evals} = {total_correct / total_evals * 100:.1f}%"
        if total_evals > 0
        else "No evaluations run",
        flush=True,
    )


def _save_results(args, results, total_evals, total_correct, model):
    """Save results to JSON file."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.json"

    output = {
        "meta": {
            "model": model,
            "backend": args.backend,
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

    print(f"  [saved intermediate results to {output_path}]", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate gym-v envs with VLM via Azure or OpenRouter"
    )
    parser.add_argument(
        "--backend",
        choices=["azure", "openrouter"],
        default="azure",
        help="API backend to use (default: azure)",
    )
    parser.add_argument(
        "--model",
        default="qwen/qwen-2.5-vl-7b-instruct",
        help="Model ID (for openrouter backend)",
    )
    parser.add_argument(
        "--max-envs",
        type=int,
        default=3,
        help="Max number of envs to evaluate (0=all)",
    )
    parser.add_argument(
        "--seeds", type=int, default=16, help="Number of seeds (0..N-1)"
    )
    parser.add_argument(
        "--attempts", type=int, default=3, help="Number of attempts per seed"
    )
    parser.add_argument(
        "--env-filter",
        type=str,
        default=None,
        help="Filter env_id by pattern (substring match)",
    )
    parser.add_argument(
        "--max-workers", type=int, default=1, help="Max parallel API workers"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/difficulty_eval",
        help="Output directory",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing results, skipping completed envs",
    )
    parser.add_argument(
        "--skip-envs",
        type=str,
        default=None,
        help="Comma-separated env IDs to skip",
    )
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
