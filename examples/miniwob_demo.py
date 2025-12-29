#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import gym_v
import gym_v.envs  # noqa: F401


def build_model_prompt(env, obs) -> str:
    """Simple prompt for agents: instruction + extracted fields + action DSL."""
    md = obs.metadata or {}
    fields = md.get("fields") or ()
    # dom_elements can be very large; keep prompt compact
    dom = md.get("dom_elements") or ()
    dom_preview = []
    for el in list(dom)[:25]:
        try:
            dom_preview.append(
                {
                    "ref": el.get("ref"),
                    "tag": el.get("tag"),
                    "text": (el.get("text") or "")[:60],
                    "value": (el.get("value") or "")[:60],
                }
            )
        except Exception:
            continue

    lines = [
        env.description.strip(),
        "",
        "### Observation",
        (obs.text or "").strip(),
        "",
        f"### Fields (parsed): {fields}",
        "",
        "### DOM preview (first 25 elements)",
        str(dom_preview),
        "",
        "### Action DSL",
        "- none",
        "- click_ref[<ref>]",
        "- click_xy[x,y]   (normalized if in [0,1])",
        "- type[<text>]",
        "- press[<key>]",
    ]
    return "\n".join(lines).strip() + "\n"


def _find_ref_by_tag_contains(obs, needle: str) -> int | None:
    dom = (obs.metadata or {}).get("dom_elements") or ()
    for el in dom:
        try:
            tag = str(el.get("tag", ""))
            if needle.lower() in tag.lower():
                return int(el["ref"])
        except Exception:
            continue
    return None


def _find_ref_by_text(obs, text: str) -> int | None:
    dom = (obs.metadata or {}).get("dom_elements") or ()
    for el in dom:
        try:
            t = str(el.get("text", ""))
            if t.strip().lower() == text.strip().lower():
                return int(el["ref"])
        except Exception:
            continue
    return None


def _pick_type_text(obs) -> str:
    fields = (obs.metadata or {}).get("fields") or ()
    if fields:
        try:
            return str(fields[0][1])
        except Exception:
            pass
    return "hello"


def _pick_click_ref_action(obs) -> str:
    """Best-effort: find a DOM element matching the first extracted field value."""
    md = obs.metadata or {}
    fields = md.get("fields") or ()
    dom = md.get("dom_elements") or ()

    target = None
    if fields and isinstance(fields, list | tuple) and len(fields) > 0:
        try:
            target = fields[0][1]
        except Exception:
            target = None

    if not target:
        return "click_xy[0.5,0.5]"

    target = str(target)
    for el in dom:
        try:
            if str(el.get("text", "")) == target:
                return f"click_ref[{int(el['ref'])}]"
        except Exception:
            continue

    return "click_xy[0.5,0.5]"


def hack_model_action(subdomain: str, obs, step_idx: int) -> str:
    """Heuristic 'model' for demo purposes."""
    # Multi-step script for enter-text: click input -> type -> click submit.
    if "enter" in subdomain and "text" in subdomain:
        if step_idx == 0:
            input_ref = _find_ref_by_tag_contains(
                obs, "input_text"
            ) or _find_ref_by_tag_contains(obs, "input")
            return (
                f"click_ref[{input_ref}]"
                if input_ref is not None
                else "click_xy[0.5,0.6]"
            )
        if step_idx == 1:
            return f"type[{_pick_type_text(obs)}]"
        submit_ref = _find_ref_by_text(obs, "submit")
        return (
            f"click_ref[{submit_ref}]"
            if submit_ref is not None
            else "click_xy[0.5,0.9]"
        )

    # Default: click by ref if possible, otherwise center click.
    return _pick_click_ref_action(obs)


def main():
    parser = argparse.ArgumentParser(description="MiniWoB++ wrapper demo (gym-v).")
    parser.add_argument(
        "--subdomain",
        default="click-test-2",
        help="MiniWoB++ task subdomain (e.g. click-test-2, enter-text).",
    )
    parser.add_argument(
        "--out",
        default="miniwob_demo.png",
        help="Output PNG path (step images will be suffixed).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1)
    args = parser.parse_args()

    env = gym_v.make("MiniWoB/MiniWoB-v0", subdomain=args.subdomain)

    obs, info = env.reset(seed=args.seed)
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_prefix = out_path.with_suffix("")

    print("=== reset ===")
    obs0_path = Path(f"{out_prefix}_obs0.png")
    obs.image.save(obs0_path)
    prompt0 = build_model_prompt(env, obs)
    print("obs_image:", str(obs0_path))
    print("model_prompt:\n" + prompt0)

    for i in range(args.max_steps):
        action = hack_model_action(args.subdomain, obs, i)
        print(f"=== step {i} ===")
        print("model_action:", action)
        obs, reward, terminated, truncated, info = env.step(action)
        obs_path = Path(f"{out_prefix}_obs{i+1}.png")
        obs.image.save(obs_path)
        prompt = build_model_prompt(env, obs)
        print("reward:", reward, "terminated:", terminated, "truncated:", truncated)
        print("obs_image:", str(obs_path))
        print("model_prompt:\n" + prompt)
        print("info:", info)
        if terminated or truncated:
            break

    env.close()


if __name__ == "__main__":
    main()
