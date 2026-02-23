#!/usr/bin/env python3
"""Merge per-category eval results into a single results.json."""

from datetime import datetime
import json
from pathlib import Path
import sys


def merge(base_dir: str, output_path: str):
    base = Path(base_dir)
    merged_results = {}
    total_evals = 0
    total_correct = 0.0
    meta = {}

    for sub in sorted(base.iterdir()):
        rfile = sub / "results.json"
        if not rfile.exists():
            continue
        with open(rfile) as f:
            data = json.load(f)
        meta = data.get("meta", meta)
        for env_id, diffs in data.get("results", {}).items():
            merged_results[env_id] = diffs
            for _diff_key, records in diffs.items():
                total_evals += len(records)
                total_correct += sum(r.get("reward", 0) for r in records)

    output = {
        "meta": {
            **meta,
            "timestamp": datetime.now().isoformat(),
            "total_evals": total_evals,
            "total_correct": total_correct,
        },
        "results": dict(sorted(merged_results.items())),
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Merged {len(merged_results)} envs, {total_evals} evals -> {out}")


if __name__ == "__main__":
    base_dir = sys.argv[1] if len(sys.argv) > 1 else "reports/difficulty_eval_3level"
    output_path = sys.argv[2] if len(sys.argv) > 2 else f"{base_dir}/results.json"
    merge(base_dir, output_path)
