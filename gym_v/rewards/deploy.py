from __future__ import annotations

import argparse
import ast
import json
import threading
from typing import Any

import ray
from ray import serve

from flow_grpo.rewards.server import build_reward_service


def _parse_mapping(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        data = ast.literal_eval(text)
        if not isinstance(data, dict):
            raise ValueError("Reward config must be a dict.")
        return data


def _load_score_dict(score_json: str | None, score_path: str | None) -> dict[str, Any]:
    if score_json and score_path:
        raise ValueError("Use only one of --score-json or --score-path.")
    if score_path:
        with open(score_path, "r", encoding="utf-8") as handle:
            return _parse_mapping(handle.read())
    if score_json:
        return _parse_mapping(score_json)
    raise ValueError("Provide --score-json or --score-path.")


def _default_device() -> str:
    try:
        import torch
    except Exception:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Flow-GRPO reward server with Ray Serve.")
    parser.add_argument("--score-json", help="Reward spec as JSON or Python dict string.")
    parser.add_argument("--score-path", help="Path to reward spec JSON or Python dict file.")
    parser.add_argument("--device", default=None, help="Reward device, e.g. cuda or cpu.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--route-prefix", default="/")
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--batch-wait-s", type=float, default=0.01)
    parser.add_argument("--num-replicas", type=int, default=1)
    parser.add_argument("--num-gpus", type=float, default=None)
    parser.add_argument("--num-cpus", type=float, default=None)
    parser.add_argument("--ray-address", default=None, help="Ray address, e.g. auto or ray://<ip>:10001.")
    parser.add_argument("--name", default="flow_grpo_reward")
    args = parser.parse_args()

    score_dict = _load_score_dict(args.score_json, args.score_path)
    device = args.device or _default_device()

    num_gpus = args.num_gpus
    if num_gpus is None:
        num_gpus = 1.0 if "cuda" in device else 0.0

    if args.ray_address:
        ray.init(address=args.ray_address)
    else:
        ray.init()

    serve.start(http_options={"host": args.host, "port": args.port})

    RewardService = build_reward_service(
        max_batch_size=args.max_batch_size,
        batch_wait_timeout_s=args.batch_wait_s,
    )
    ray_actor_options = {"num_gpus": num_gpus}
    if args.num_cpus is not None:
        ray_actor_options["num_cpus"] = args.num_cpus

    app = RewardService.options(
        num_replicas=args.num_replicas,
        ray_actor_options=ray_actor_options,
    ).bind(score_dict=score_dict, device=device)

    serve.run(app, name=args.name, route_prefix=args.route_prefix)
    threading.Event().wait()


if __name__ == "__main__":
    main()
