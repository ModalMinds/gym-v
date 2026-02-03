#!/usr/bin/env python3
"""Quick difficulty comparison report with timeout per environment."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import dataclass, field
import html
import io
import signal

from PIL import Image


class TimeoutError(Exception):
    pass


@contextmanager
def timeout(seconds: int):
    """Context manager for timeout."""

    def handler(signum, frame):
        raise TimeoutError(f"Timeout after {seconds}s")

    old_handler = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


@dataclass
class EnvResult:
    name: str
    domain: str
    d_low: int
    d_high: int
    params_low: dict = field(default_factory=dict)
    params_high: dict = field(default_factory=dict)
    img_low: str = ""
    img_high: str = ""
    desc_low: str = ""  # description at low difficulty
    desc_high: str = ""  # description at high difficulty
    answer_low: str = ""  # oracle answer at low difficulty
    answer_high: str = ""  # oracle answer at high difficulty
    controller: str = "None"
    explanation: str = ""
    error: str = ""
    changed: bool = False


def img_to_b64(img: Image.Image, max_size: int = 400) -> str:
    if max(img.size) > max_size:
        ratio = max_size / max(img.size)
        img = img.resize(
            (int(img.size[0] * ratio), int(img.size[1] * ratio)),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def truncate_text(text: str, max_len: int = 500) -> str:
    """Truncate text and add ellipsis if too long."""
    if len(text) > max_len:
        return text[:max_len] + "..."
    return text


def test_env(
    cls, name: str, domain: str, d_low: int, d_high: int, timeout_sec: int = 10
) -> EnvResult:
    result = EnvResult(name=name, domain=domain, d_low=d_low, d_high=d_high)

    try:
        with timeout(timeout_sec):
            # Low difficulty
            env0 = cls(difficulty=d_low)
            obs0, info0 = env0.reset(seed=42)

            ctrl = getattr(env0, "_parameter_controller", None)
            if ctrl:
                result.controller = ctrl.__class__.__name__
                result.params_low = dict(ctrl.get_parameters())
                result.explanation = (
                    f"{result.controller}: {', '.join(result.params_low.keys())}"
                )

            if isinstance(obs0, dict):
                obs0 = next(iter(obs0.values()))
                info0 = next(iter(info0.values())) if info0 else {}
            if hasattr(obs0, "image") and obs0.image:
                result.img_low = img_to_b64(obs0.image)

            # Get description
            if hasattr(env0, "description"):
                result.desc_low = env0.description
            elif hasattr(obs0, "text") and obs0.text:
                result.desc_low = obs0.text

            # Get oracle answer
            if isinstance(info0, dict) and "oracle_answer" in info0:
                result.answer_low = str(info0["oracle_answer"])

            # High difficulty
            env1 = cls(difficulty=d_high)
            obs1, info1 = env1.reset(seed=42)

            ctrl1 = getattr(env1, "_parameter_controller", None)
            if ctrl1:
                result.params_high = dict(ctrl1.get_parameters())

            if isinstance(obs1, dict):
                obs1 = next(iter(obs1.values()))
                info1 = next(iter(info1.values())) if info1 else {}
            if hasattr(obs1, "image") and obs1.image:
                result.img_high = img_to_b64(obs1.image)

            # Get description
            if hasattr(env1, "description"):
                result.desc_high = env1.description
            elif hasattr(obs1, "text") and obs1.text:
                result.desc_high = obs1.text

            # Get oracle answer
            if isinstance(info1, dict) and "oracle_answer" in info1:
                result.answer_high = str(info1["oracle_answer"])

            result.changed = result.params_low != result.params_high

    except TimeoutError as e:
        result.error = str(e)
    except Exception as e:
        result.error = f"{type(e).__name__}: {str(e)[:100]}"

    return result


def get_envs(domain: str) -> list[tuple[str, type]]:
    envs = []
    if domain == "gamerl":
        from gym_v.envs import gamerl

        for name in sorted(dir(gamerl)):
            if name.startswith("GameRL") and name.endswith("Env"):
                cls = getattr(gamerl, name)
                if isinstance(cls, type):
                    envs.append((name, cls))
    elif domain == "rlve":
        from gym_v.envs import rlve

        for name in sorted(dir(rlve)):
            if name.startswith("RLVE") and name.endswith("Env"):
                cls = getattr(rlve, name)
                if isinstance(cls, type):
                    envs.append((name, cls))
    elif domain == "vgrp":
        from gym_v.envs import vgrp

        for name in sorted(dir(vgrp)):
            if name.startswith("VGRP") and name.endswith("Env"):
                cls = getattr(vgrp, name)
                if isinstance(cls, type):
                    envs.append((name, cls))
    elif domain == "sphinx":
        from gym_v.envs import sphinx

        for name in sorted(dir(sphinx)):
            if name.startswith("Sphinx") and name.endswith("Env"):
                cls = getattr(sphinx, name)
                if isinstance(cls, type):
                    envs.append((name, cls))
    elif domain == "perception":
        from gym_v.envs import perception

        for name in sorted(dir(perception)):
            if name.startswith("Perception") and name.endswith("Env"):
                cls = getattr(perception, name)
                if isinstance(cls, type):
                    envs.append((name, cls))
    return envs


def gen_html(results: list[EnvResult], domain: str) -> str:
    working = sum(1 for r in results if r.changed and not r.error)
    errors = sum(1 for r in results if r.error)

    html_content = f"""<!DOCTYPE html>
<html><head>
<meta charset="UTF-8">
<title>{domain} Difficulty Report</title>
<style>
body {{ font-family: -apple-system, sans-serif; background: #f5f5f5; padding: 20px; }}
.header {{ background: linear-gradient(135deg, #1e40af, #3b82f6); color: white; padding: 30px; border-radius: 12px; margin-bottom: 20px; text-align: center; }}
.stats {{ display: flex; gap: 20px; margin-bottom: 20px; }}
.stat {{ background: white; padding: 20px; border-radius: 8px; flex: 1; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.stat .num {{ font-size: 2rem; font-weight: bold; }}
.stat.ok .num {{ color: #16a34a; }}
.stat.warn .num {{ color: #ca8a04; }}
.stat.err .num {{ color: #dc2626; }}
.card {{ background: white; border-radius: 12px; margin-bottom: 20px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.card.ok {{ border-left: 4px solid #16a34a; }}
.card.warn {{ border-left: 4px solid #ca8a04; }}
.card.err {{ border-left: 4px solid #dc2626; }}
.card-header {{ background: #f8f9fa; padding: 15px 20px; border-bottom: 1px solid #eee; }}
.card-header h3 {{ margin: 0 0 5px 0; font-size: 1.1rem; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; margin-left: 10px; }}
.badge.ok {{ background: #dcfce7; color: #16a34a; }}
.badge.warn {{ background: #fef3c7; color: #ca8a04; }}
.explain {{ padding: 10px 20px; background: #f0f9ff; color: #0369a1; font-size: 0.9rem; }}
.compare {{ display: grid; grid-template-columns: 1fr 1fr; }}
.panel {{ padding: 15px; border-right: 1px solid #eee; }}
.panel:last-child {{ border-right: none; }}
.panel h4 {{ text-align: center; margin: 0 0 10px 0; }}
.panel h4 span {{ background: #2563eb; color: white; padding: 3px 12px; border-radius: 12px; }}
.panel img {{ width: 100%; border-radius: 8px; border: 1px solid #ddd; margin-bottom: 10px; }}
.panel .no-img {{ height: 150px; background: #f5f5f5; display: flex; align-items: center; justify-content: center; color: #999; border-radius: 8px; margin-bottom: 10px; }}
.params {{ font-size: 0.85rem; margin-bottom: 15px; }}
.params table {{ width: 100%; border-collapse: collapse; }}
.params td {{ padding: 5px 8px; border-bottom: 1px solid #eee; }}
.params td:first-child {{ color: #666; font-weight: 500; }}
.params td:last-child {{ text-align: right; font-family: monospace; }}
.description {{ background: #f8f9fa; padding: 12px; border-radius: 8px; margin-bottom: 10px; font-size: 0.85rem; line-height: 1.5; max-height: 200px; overflow-y: auto; white-space: pre-wrap; word-wrap: break-word; }}
.description-label {{ font-weight: 600; color: #374151; margin-bottom: 5px; font-size: 0.8rem; }}
.answer {{ background: #ecfdf5; padding: 10px 12px; border-radius: 8px; margin-bottom: 10px; }}
.answer-label {{ font-weight: 600; color: #065f46; font-size: 0.8rem; }}
.answer-value {{ font-family: monospace; color: #047857; font-size: 0.9rem; margin-top: 3px; }}
.diff {{ background: #fefce8; padding: 15px 20px; }}
.diff h5 {{ margin: 0 0 10px 0; color: #ca8a04; font-size: 0.85rem; }}
.diff-row {{ display: flex; align-items: center; gap: 10px; padding: 5px 0; font-size: 0.85rem; }}
.diff-row .name {{ font-weight: 500; min-width: 100px; }}
.diff-row .change {{ background: #16a34a; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; }}
.error {{ background: #fef2f2; color: #dc2626; padding: 15px 20px; }}
.no-change {{ background: #fefce8; color: #ca8a04; padding: 15px 20px; text-align: center; }}
.section-title {{ font-weight: 600; color: #374151; font-size: 0.8rem; margin: 10px 0 5px 0; padding-top: 10px; border-top: 1px solid #eee; }}
.section-title:first-child {{ border-top: none; padding-top: 0; }}
</style>
</head><body>
<div class="header">
<h1>{domain.upper()} Difficulty Comparison</h1>
<p>Comparing difficulty 0 vs difficulty 5 with descriptions and oracle answers</p>
</div>
<div class="stats">
<div class="stat"><div class="num">{len(results)}</div><div>Total</div></div>
<div class="stat ok"><div class="num">{working}</div><div>Working</div></div>
<div class="stat warn"><div class="num">{len(results) - working - errors}</div><div>No Change</div></div>
<div class="stat err"><div class="num">{errors}</div><div>Errors</div></div>
</div>
"""

    for r in results:
        if r.error:
            cls = "err"
            badge = "Error"
        elif r.changed:
            cls = "ok"
            badge = "Working"
        else:
            cls = "warn"
            badge = "No Change"

        html_content += f"""<div class="card {cls}">
<div class="card-header">
<h3>{r.name}<span class="badge {cls}">{badge}</span></h3>
<div style="color:#666;font-size:0.85rem">Controller: {r.controller}</div>
</div>
"""
        if r.explanation:
            html_content += f'<div class="explain">{html.escape(r.explanation)}</div>\n'

        if r.error:
            html_content += f'<div class="error">{html.escape(r.error)}</div>\n'
        else:
            html_content += '<div class="compare">\n'

            # Low difficulty panel
            html_content += (
                f'<div class="panel"><h4><span>Difficulty {r.d_low}</span></h4>\n'
            )
            if r.img_low:
                html_content += f'<img src="data:image/png;base64,{r.img_low}">\n'
            else:
                html_content += '<div class="no-img">No image</div>\n'

            # Parameters
            html_content += '<div class="section-title">Parameters</div>\n'
            html_content += '<div class="params"><table>\n'
            for k, v in sorted(r.params_low.items()):
                html_content += f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>\n"
            html_content += "</table></div>\n"

            # Oracle Answer
            if r.answer_low:
                html_content += '<div class="answer">\n'
                html_content += '<div class="answer-label">Oracle Answer</div>\n'
                html_content += f'<div class="answer-value">{html.escape(truncate_text(r.answer_low, 200))}</div>\n'
                html_content += "</div>\n"

            # Description
            if r.desc_low:
                html_content += '<div class="section-title">Description</div>\n'
                html_content += f'<div class="description">{html.escape(truncate_text(r.desc_low, 800))}</div>\n'

            html_content += "</div>\n"

            # High difficulty panel
            html_content += (
                f'<div class="panel"><h4><span>Difficulty {r.d_high}</span></h4>\n'
            )
            if r.img_high:
                html_content += f'<img src="data:image/png;base64,{r.img_high}">\n'
            else:
                html_content += '<div class="no-img">No image</div>\n'

            # Parameters
            html_content += '<div class="section-title">Parameters</div>\n'
            html_content += '<div class="params"><table>\n'
            for k, v in sorted(r.params_high.items()):
                html_content += f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>\n"
            html_content += "</table></div>\n"

            # Oracle Answer
            if r.answer_high:
                html_content += '<div class="answer">\n'
                html_content += '<div class="answer-label">Oracle Answer</div>\n'
                html_content += f'<div class="answer-value">{html.escape(truncate_text(r.answer_high, 200))}</div>\n'
                html_content += "</div>\n"

            # Description
            if r.desc_high:
                html_content += '<div class="section-title">Description</div>\n'
                html_content += f'<div class="description">{html.escape(truncate_text(r.desc_high, 800))}</div>\n'

            html_content += "</div>\n"

            html_content += "</div>\n"

            # Diff section
            diffs = []
            for k in set(r.params_low) | set(r.params_high):
                v0, v1 = r.params_low.get(k), r.params_high.get(k)
                if v0 != v1:
                    if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
                        ch = f"+{v1-v0}" if v1 > v0 else str(v1 - v0)
                    else:
                        ch = "changed"
                    diffs.append((k, v0, v1, ch))

            if diffs:
                html_content += '<div class="diff"><h5>Parameter Changes</h5>\n'
                for k, v0, v1, ch in diffs:
                    html_content += f'<div class="diff-row"><span class="name">{html.escape(str(k))}</span><span>{html.escape(str(v0))}</span><span>\u2192</span><span>{html.escape(str(v1))}</span><span class="change">{html.escape(str(ch))}</span></div>\n'
                html_content += "</div>\n"
            elif not r.changed:
                html_content += '<div class="no-change">Parameters unchanged between difficulty levels</div>\n'

        html_content += "</div>\n"

    html_content += "</body></html>"
    return html_content


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--domain",
        "-d",
        required=True,
        choices=["gamerl", "rlve", "vgrp", "sphinx", "perception"],
    )
    parser.add_argument("--output", "-o", default=None)
    parser.add_argument("--timeout", "-t", type=int, default=15)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"docs/difficulty_{args.domain}.html"

    print(f"Loading {args.domain} environments...")
    envs = get_envs(args.domain)
    print(f"Found {len(envs)} environments")

    results = []
    for i, (name, cls) in enumerate(envs):
        print(f"  [{i+1}/{len(envs)}] {name}...", end=" ", flush=True)
        r = test_env(cls, name, args.domain, 0, 5, args.timeout)
        if r.error:
            print(f"ERROR: {r.error[:40]}")
        elif r.changed:
            print("OK (changed)")
        else:
            print("OK (no change)")
        results.append(r)

    print(f"\nGenerating {args.output}...")
    from pathlib import Path

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        f.write(gen_html(results, args.domain))

    working = sum(1 for r in results if r.changed and not r.error)
    print(f"\nDone! {working}/{len(results)} environments have working difficulty")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
