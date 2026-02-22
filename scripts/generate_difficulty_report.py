#!/usr/bin/env python3
"""Generate HTML reports from difficulty evaluation results."""

from __future__ import annotations

import base64
import html
from io import BytesIO
import json
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image

import gym_v
from gym_v.envs.registration import load_env_creator, registry


def image_to_base64(img: Image.Image | list[Image.Image] | None) -> str | None:
    """Convert PIL Image to base64 data URI."""
    if img is None:
        return None
    if isinstance(img, list):
        if not img:
            return None
        img = img[0]
    buf = BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def get_preset_for_env(env_id: str) -> dict[int, dict] | None:
    """Get DIFFICULTY_PRESETS for an env_id."""
    spec = registry.get(env_id)
    if spec is None or spec.entry_point is None:
        return None
    try:
        cls = (
            spec.entry_point
            if callable(spec.entry_point)
            else load_env_creator(spec.entry_point)
        )
        if hasattr(cls, "DIFFICULTY_PRESETS"):
            return cls.DIFFICULTY_PRESETS
    except Exception:
        pass
    return None


def collect_sample_images(
    env_id: str, difficulty_levels: list[int | None], num_seeds: int = 3
) -> dict[str, list[str]]:
    """Collect sample images for each difficulty level, returns {diff_key: [base64_data_uri, ...]}."""
    images: dict[str, list[str]] = {}
    for diff in difficulty_levels:
        diff_key = f"difficulty_{diff}" if diff is not None else "default"
        imgs = []
        for seed in range(num_seeds):
            try:
                kwargs = {"disable_env_checker": True}
                if diff is not None:
                    kwargs["difficulty"] = diff
                env = gym_v.make(env_id, **kwargs)
                obs, _ = env.reset(seed=seed)
                agent_id = list(obs.keys())[0]
                img = obs[agent_id].image
                b64 = image_to_base64(img)
                if b64:
                    imgs.append(b64)
                env.close()
            except Exception:
                pass
        images[diff_key] = imgs
    return images


def compute_accuracy(records: list[dict]) -> float:
    """Compute accuracy from a list of eval records."""
    if not records:
        return 0.0
    correct = sum(1 for r in records if r.get("reward", 0) > 0)
    return correct / len(records) * 100


def svg_bar_chart(data: dict[str, float], width: int = 600, height: int = 300) -> str:
    """Generate an inline SVG bar chart. data = {label: value (0-100)}."""
    if not data:
        return "<p>No data</p>"

    n = len(data)
    bar_width = max(20, min(60, (width - 80) // n))
    chart_width = 80 + n * (bar_width + 10)
    chart_height = height

    bars = []
    labels_list = list(data.keys())
    values_list = list(data.values())
    max_val = 100  # percentage

    for i, (label, val) in enumerate(zip(labels_list, values_list, strict=False)):
        x = 60 + i * (bar_width + 10)
        bar_h = val / max_val * (chart_height - 60) if max_val > 0 else 0
        y = chart_height - 30 - bar_h

        # Color gradient: green(high) -> red(low)
        r = int(min(255, (100 - val) * 2.55))
        g = int(min(255, val * 2.55))
        color = f"rgb({r},{g},80)"

        bars.append(
            f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_h}" fill="{color}" />'
        )
        bars.append(
            f'<text x="{x + bar_width // 2}" y="{y - 5}" text-anchor="middle" font-size="11">{val:.0f}%</text>'
        )
        # Label (shortened)
        short_label = label.replace("difficulty_", "d").replace("default", "def")
        bars.append(
            f'<text x="{x + bar_width // 2}" y="{chart_height - 10}" text-anchor="middle" font-size="10">{html.escape(short_label)}</text>'
        )

    # Y-axis labels
    y_labels = []
    for pct in [0, 25, 50, 75, 100]:
        y = chart_height - 30 - pct / 100 * (chart_height - 60)
        y_labels.append(
            f'<text x="50" y="{y + 4}" text-anchor="end" font-size="10">{pct}%</text>'
        )
        y_labels.append(
            f'<line x1="55" y1="{y}" x2="{chart_width}" y2="{y}" stroke="#ddd" stroke-dasharray="3" />'
        )

    return f"""<svg width="{chart_width}" height="{chart_height}" xmlns="http://www.w3.org/2000/svg">
  <rect width="{chart_width}" height="{chart_height}" fill="white" />
  {"".join(y_labels)}
  {"".join(bars)}
</svg>"""


def generate_env_page(
    env_id: str,
    env_results: dict[str, list[dict]],
    presets: dict[int, dict] | None,
    output_dir: Path,
) -> str:
    """Generate a detail page for one environment. Returns the filename."""
    safe_name = env_id.replace("/", "_").replace("-", "_")
    filename = f"{safe_name}.html"

    # Compute accuracy per difficulty level
    accuracies = {}
    for diff_key, records in env_results.items():
        accuracies[diff_key] = compute_accuracy(records)

    # Collect sample images
    difficulty_levels: list[int | None] = [None]
    if presets:
        difficulty_levels += sorted(presets.keys())
    sample_images = collect_sample_images(env_id, difficulty_levels, num_seeds=3)

    # Build parameters table
    params_html = ""
    if presets:
        all_params = set()
        for p in presets.values():
            all_params.update(p.keys())
        all_params = sorted(all_params)

        rows = []
        for level in sorted(presets.keys()):
            cells = "".join(
                f"<td>{html.escape(str(presets[level].get(p, '-')))}</td>"
                for p in all_params
            )
            rows.append(f"<tr><td><b>{level}</b></td>{cells}</tr>")

        headers = "".join(f"<th>{html.escape(p)}</th>" for p in all_params)
        params_html = f"""
        <h2>Difficulty Parameters</h2>
        <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;">
          <tr><th>Level</th>{headers}</tr>
          {"".join(rows)}
        </table>
        """

    # Build sample images section
    images_html_parts = []
    for diff_key in ["default"] + [
        f"difficulty_{i}" for i in sorted(presets.keys()) if presets
    ]:
        imgs = sample_images.get(diff_key, [])
        if not imgs:
            continue
        img_tags = " ".join(
            f'<img src="{src}" style="max-width:200px;max-height:200px;margin:4px;border:1px solid #ccc;" />'
            for src in imgs[:3]
        )
        images_html_parts.append(f"<h3>{html.escape(diff_key)}</h3>{img_tags}")
    images_html = (
        "<h2>Sample Images</h2>" + "".join(images_html_parts)
        if images_html_parts
        else ""
    )

    # Build accuracy chart
    chart_html = "<h2>Accuracy by Difficulty</h2>" + svg_bar_chart(accuracies)

    # Build answer samples table
    answer_rows = []
    for diff_key, records in env_results.items():
        for r in records[:3]:  # Show first 3 samples
            model_ans = html.escape(str(r.get("model_answer", ""))[:80])
            oracle_ans = html.escape(str(r.get("oracle_answer", ""))[:80])
            reward = r.get("reward", 0)
            color = "#d4edda" if reward > 0 else "#f8d7da"
            answer_rows.append(
                f'<tr style="background:{color}"><td>{html.escape(diff_key)}</td>'
                f"<td>{r.get('seed', '')}</td>"
                f"<td>{model_ans}</td><td>{oracle_ans}</td>"
                f"<td>{reward:.2f}</td></tr>"
            )
    answers_html = (
        f"""
    <h2>Sample Answers</h2>
    <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;width:100%;">
      <tr><th>Difficulty</th><th>Seed</th><th>Model Answer</th><th>Oracle Answer</th><th>Reward</th></tr>
      {"".join(answer_rows)}
    </table>
    """
        if answer_rows
        else ""
    )

    page_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{html.escape(env_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 20px; max-width: 1200px; }}
  h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
  h2 {{ color: #555; margin-top: 30px; }}
  table {{ margin: 10px 0; font-size: 14px; }}
  th {{ background: #f5f5f5; }}
  a {{ color: #1a73e8; }}
</style>
</head>
<body>
<a href="index.html">&larr; Back to Index</a>
<h1>{html.escape(env_id)}</h1>
{chart_html}
{params_html}
{images_html}
{answers_html}
</body>
</html>"""

    (output_dir / filename).write_text(page_html)
    return filename


def generate_index_page(
    env_summaries: list[dict],
    meta: dict,
    output_dir: Path,
):
    """Generate the index page listing all environments."""
    # Group by namespace
    grouped: dict[str, list[dict]] = {}
    for s in env_summaries:
        ns = s["env_id"].split("/")[0] if "/" in s["env_id"] else "Other"
        grouped.setdefault(ns, []).append(s)

    table_rows = []
    for ns in sorted(grouped.keys()):
        table_rows.append(
            f'<tr><td colspan="6" style="background:#e8e8e8;font-weight:bold;font-size:15px;">{html.escape(ns)}</td></tr>'
        )
        for s in sorted(grouped[ns], key=lambda x: x["env_id"]):
            trend = s.get("trend", "-")
            trend_color = (
                "#4CAF50" if trend == "↓" else "#f44336" if trend == "↑" else "#999"
            )
            link = (
                f'<a href="{html.escape(s["filename"])}">{html.escape(s["env_id"])}</a>'
            )
            table_rows.append(
                f"<tr>"
                f"<td>{link}</td>"
                f"<td>{s['num_levels']}</td>"
                f"<td>{s['default_acc']:.1f}%</td>"
                f"<td>{s['hardest_acc']:.1f}%</td>"
                f'<td style="color:{trend_color};font-size:18px;">{trend}</td>'
                f"<td>{s['total_evals']}</td>"
                f"</tr>"
            )

    index_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Difficulty Evaluation Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 20px; max-width: 1200px; }}
  h1 {{ color: #333; }}
  .meta {{ color: #666; font-size: 13px; margin-bottom: 20px; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
  th {{ background: #f5f5f5; position: sticky; top: 0; }}
  tr:hover td {{ background: #f0f8ff; }}
  a {{ color: #1a73e8; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<h1>Difficulty Evaluation Report</h1>
<div class="meta">
  Model: {html.escape(str(meta.get("model", "N/A")))} |
  Generated: {html.escape(str(meta.get("timestamp", "N/A")))} |
  Seeds: {meta.get("seeds", "N/A")} |
  Attempts: {meta.get("attempts", "N/A")} |
  Total evals: {meta.get("total_evals", "N/A")} |
  Overall accuracy: {meta.get("total_correct", 0)}/{meta.get("total_evals", 0)}
</div>
<table>
  <tr>
    <th>Environment</th>
    <th>Levels</th>
    <th>Default Acc</th>
    <th>Hardest Acc</th>
    <th>Trend</th>
    <th>Evals</th>
  </tr>
  {"".join(table_rows)}
</table>
</body>
</html>"""

    (output_dir / "index.html").write_text(index_html)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate HTML report from eval results"
    )
    parser.add_argument(
        "--input",
        default="reports/difficulty_eval/results.json",
        help="Path to results.json",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/difficulty_eval",
        help="Output directory for HTML files",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"ERROR: {input_path} not found. Run eval_difficulty.py first.")
        sys.exit(1)

    with open(input_path) as f:
        data = json.load(f)

    meta = data.get("meta", {})
    results = data.get("results", {})

    print(f"Loaded {len(results)} environments from {input_path}")

    env_summaries = []
    for env_id, env_results in sorted(results.items()):
        presets = get_preset_for_env(env_id)

        # Generate detail page
        filename = generate_env_page(env_id, env_results, presets, output_dir)

        # Compute summary stats
        default_acc = compute_accuracy(env_results.get("default", []))
        # Find hardest level (highest number)
        diff_keys = [k for k in env_results if k.startswith("difficulty_")]
        if diff_keys:
            hardest_key = sorted(diff_keys, key=lambda k: int(k.split("_")[1]))[-1]
            hardest_acc = compute_accuracy(env_results.get(hardest_key, []))
        else:
            hardest_acc = default_acc

        # Determine trend: does accuracy decrease with difficulty?
        # Compare default vs hardest
        if diff_keys:
            if hardest_acc < default_acc - 5:
                trend = "↓"  # accuracy decreases (good - difficulty works)
            elif hardest_acc > default_acc + 5:
                trend = "↑"  # accuracy increases (unexpected)
            else:
                trend = "-"
        else:
            trend = "-"

        total_evals = sum(len(r) for r in env_results.values())

        env_summaries.append(
            {
                "env_id": env_id,
                "filename": filename,
                "num_levels": len(diff_keys) + 1,  # include default
                "default_acc": default_acc,
                "hardest_acc": hardest_acc,
                "trend": trend,
                "total_evals": total_evals,
            }
        )

        print(
            f"  {env_id}: default={default_acc:.1f}%, hardest={hardest_acc:.1f}%, trend={trend}"
        )

    generate_index_page(env_summaries, meta, output_dir)
    print(f"\nReport generated at {output_dir}/index.html")


if __name__ == "__main__":
    main()
