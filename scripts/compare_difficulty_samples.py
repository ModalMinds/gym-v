"""Compare difficulty effects by sampling env resets and saving outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import gym_v


def parse_difficulties(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample environments at different difficulties and save outputs."
    )
    parser.add_argument(
        "--env-id", required=True, help="Environment id, e.g. RLVEAdditionTable-v0"
    )
    parser.add_argument("--difficulties", default="0,5,8", help="Comma-separated list")
    parser.add_argument("--samples", type=int, default=3, help="Samples per difficulty")
    parser.add_argument(
        "--out-dir", default="difficulty_samples", help="Output directory"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    difficulties = parse_difficulties(args.difficulties)

    for difficulty in difficulties:
        for idx in range(args.samples):
            env = gym_v.make(args.env_id, difficulty=difficulty)
            obs, _info = env.reset()
            agent_id = next(iter(obs.keys()))
            observation = obs[agent_id]

            base = out_dir / f"{args.env_id.replace('/', '_')}_d{difficulty}_s{idx}"
            if observation.image is not None:
                observation.image.save(f"{base}.png")
            if observation.text is not None:
                (base.with_suffix(".txt")).write_text(
                    observation.text, encoding="utf-8"
                )
            env.close()


if __name__ == "__main__":
    main()
