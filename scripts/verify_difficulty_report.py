"""Batch difficulty verification across all registered environments."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import hashlib
import json
from multiprocessing import Process, Queue
import os
import time
from typing import Any

import gym_v
from gym_v.envs.registration import registry


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def _hash_text(text: str | None) -> str | None:
    if text is None:
        return None
    return _hash_bytes(text.encode("utf-8", errors="replace"))


def _hash_image(image: Any) -> str | None:
    if image is None:
        return None
    if isinstance(image, list):
        parts: list[str] = []
        for frame in image:
            parts.append(_hash_bytes(frame.tobytes()))
        return _hash_bytes("".join(parts).encode("utf-8"))
    return _hash_bytes(image.tobytes())


def _run_single(env_id: str, difficulty: int, seed: int) -> dict[str, Any]:
    env = gym_v.make(env_id, difficulty=difficulty)
    obs, _info = env.reset(seed=seed)
    agent_id = next(iter(obs.keys()))
    observation = obs[agent_id]
    result = {
        "image_hash": _hash_image(observation.image),
        "text_hash": _hash_text(observation.text),
        "image_size": getattr(observation.image, "size", None),
    }
    env.close()
    return result


def _worker(env_id: str, low: int, high: int, seed: int, q: Queue) -> None:
    start = time.time()
    try:
        low_res = _run_single(env_id, low, seed)
        high_res = _run_single(env_id, high, seed)
        q.put(
            {
                "env_id": env_id,
                "ok": True,
                "low": low_res,
                "high": high_res,
                "elapsed_s": time.time() - start,
            }
        )
    except Exception as exc:  # noqa: BLE001
        q.put(
            {
                "env_id": env_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": time.time() - start,
            }
        )


def _iter_env_ids() -> list[str]:
    return sorted(registry.keys())


def _chunk(items: list[str], batch_size: int, batch_index: int) -> Iterable[str]:
    start = batch_index * batch_size
    end = start + batch_size
    return items[start:end]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify difficulty effect across all environments."
    )
    parser.add_argument("--low", type=int, default=0, help="Low difficulty")
    parser.add_argument("--high", type=int, default=8, help="High difficulty")
    parser.add_argument("--seed", type=int, default=0, help="Reset seed")
    parser.add_argument("--timeout-s", type=int, default=25, help="Per-env timeout")
    parser.add_argument("--batch-size", type=int, default=50, help="Batch size")
    parser.add_argument("--batch-index", type=int, default=0, help="Batch index")
    parser.add_argument(
        "--out",
        default="difficulty_report.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument(
        "--single-turn",
        action="store_true",
        help="Only evaluate single-turn envs (tests/test_single_turn_envs.py)",
    )
    parser.add_argument(
        "--exclude-textarena",
        action="store_true",
        help="Exclude env ids containing TextArena",
    )
    parser.add_argument(
        "--no-subprocess",
        action="store_true",
        help="Run all environments in-process (no per-env timeout).",
    )
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    force_inprocess = {
        "GameRL/Klondike-QA-v0",
        "RLVE/GridLocalMinimumCounting-v0",
    }

    if args.single_turn:
        from tests.test_single_turn_envs import ALL_ENVS  # noqa: WPS433

        env_ids = sorted(ALL_ENVS.keys())
    else:
        env_ids = _iter_env_ids()

    if args.exclude_textarena:
        env_ids = [env_id for env_id in env_ids if "TextArena" not in env_id]
    env_ids = list(_chunk(env_ids, args.batch_size, args.batch_index))

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for env_id in env_ids:
            if env_id not in registry:
                record = {
                    "env_id": env_id,
                    "ok": False,
                    "error": "NotRegistered",
                }
                f.write(json.dumps(record, ensure_ascii=True) + "\n")
                continue
            if args.no_subprocess or env_id in force_inprocess:
                try:
                    low_res = _run_single(env_id, args.low, args.seed)
                    high_res = _run_single(env_id, args.high, args.seed)
                    record = {
                        "env_id": env_id,
                        "ok": True,
                        "low": low_res,
                        "high": high_res,
                        "image_changed": low_res.get("image_hash")
                        != high_res.get("image_hash"),
                        "text_changed": low_res.get("text_hash")
                        != high_res.get("text_hash"),
                        "size_changed": low_res.get("image_size")
                        != high_res.get("image_size"),
                    }
                except Exception as exc:  # noqa: BLE001
                    record = {
                        "env_id": env_id,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                f.write(json.dumps(record, ensure_ascii=True) + "\n")
                continue
            q: Queue = Queue()
            p = Process(
                target=_worker, args=(env_id, args.low, args.high, args.seed, q)
            )
            p.start()
            p.join(args.timeout_s)
            if p.is_alive():
                p.terminate()
                p.join(2)
                record = {
                    "env_id": env_id,
                    "ok": False,
                    "error": "Timeout",
                }
            else:
                record = (
                    q.get()
                    if not q.empty()
                    else {
                        "env_id": env_id,
                        "ok": False,
                        "error": "No result",
                    }
                )

            if record.get("ok"):
                low = record["low"]
                high = record["high"]
                record["image_changed"] = low.get("image_hash") != high.get(
                    "image_hash"
                )
                record["text_changed"] = low.get("text_hash") != high.get("text_hash")
                record["size_changed"] = low.get("image_size") != high.get("image_size")

            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    print(f"Wrote {len(env_ids)} records to {out_path}")


if __name__ == "__main__":
    main()
