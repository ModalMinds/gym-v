#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
from pathlib import Path

import gym_v
import gym_v.envs  # noqa: F401


def _env(name: str) -> str | None:
    v = os.getenv(name)
    return v if v else None


def main():
    parser = argparse.ArgumentParser(description="WebShop env smoke demo (gym-v).")
    parser.add_argument(
        "--items-file",
        default=_env("WEBSHOP_ITEMS_FILE"),
        help="Path to items_shuffle_*.json (or set WEBSHOP_ITEMS_FILE).",
    )
    parser.add_argument(
        "--attrs-file",
        default=_env("WEBSHOP_ATTRS_FILE"),
        help="Path to items_ins_v2_*.json (or set WEBSHOP_ATTRS_FILE).",
    )
    parser.add_argument(
        "--human-attrs-file",
        default=_env("WEBSHOP_HUMAN_ATTRS_FILE"),
        help="Optional path to items_human_ins.json (or set WEBSHOP_HUMAN_ATTRS_FILE).",
    )
    parser.add_argument(
        "--out",
        default="webshop_demo_reset.png",
        help="Where to save the rendered reset screenshot.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Reset seed.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2,
        help="How many random actions to execute (0 means only reset).",
    )
    parser.add_argument(
        "--text-mode",
        choices=["instruction", "page_text", "none"],
        default="instruction",
        help="Observation.text mode.",
    )
    args = parser.parse_args()

    if not args.items_file or not args.attrs_file:
        raise SystemExit(
            "Missing dataset paths. Provide --items-file/--attrs-file or set "
            "WEBSHOP_ITEMS_FILE/WEBSHOP_ATTRS_FILE.\n"
            "You also need Playwright installed: `pip install -e .[webshop]` and "
            "`playwright install chromium`."
        )

    env = gym_v.make(
        "WebShop/WebShop-v0",
        items_file=args.items_file,
        attrs_file=args.attrs_file,
        human_attrs_file=args.human_attrs_file,
        text_mode=args.text_mode,
    )

    obs, info = env.reset(seed=args.seed)
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    obs.image.save(out_path)
    out_prefix = out_path.with_suffix("")

    print("=== reset ===")
    print("saved:", str(out_path))
    print("text:", obs.text)
    print("available_actions:", obs.metadata.get("available_actions"))

    # A tiny interaction loop (sample from clickables + a single search).
    for i in range(args.max_steps):
        available = obs.metadata.get("available_actions") or {}
        clickables = available.get("clickables") or []
        has_search_bar = bool(available.get("has_search_bar"))

        # If we are on the search page (only "search" is clickable), use search[...] action.
        if has_search_bar and clickables == ["search"]:
            action = "search[shoes]"
        else:
            # Prefer clicking a product ASIN (e.g. b09...) to reach item page.
            asins = [a for a in clickables if a.startswith("b0") and len(a) >= 10]
            if asins:
                action = f"click[{asins[0]}]"
            else:
                non_search = [a for a in clickables if a != "search"]
                action = f"click[{non_search[0]}]" if non_search else "search[shoes]"

        obs, reward, terminated, truncated, step_info = env.step(action)
        step_img_path = Path(f"{out_prefix}_step{i}.png")
        obs.image.save(step_img_path)
        print(f"=== step {i} ===")
        print("action:", action)
        print("reward:", reward, "terminated:", terminated, "truncated:", truncated)
        print("info:", step_info)
        print("available_actions:", obs.metadata.get("available_actions"))
        print("saved:", str(step_img_path))
        if terminated or truncated:
            break

    env.close()


if __name__ == "__main__":
    main()
