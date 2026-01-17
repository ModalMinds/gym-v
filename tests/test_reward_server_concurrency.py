from __future__ import annotations

import base64
from io import BytesIO
import json
import multiprocessing as mp
import os
import statistics
import time
from typing import Any
import unittest
import urllib.request

from PIL import Image


def _black_png_base64(size: int = 32) -> str:
    image = Image.new("RGB", (size, size), color=(0, 0, 0))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


_PNG_BASE64 = _black_png_base64()
_METADATA_TEMPLATES = [
    {
        "tag": "counting",
        "include": [{"class": "wine glass", "count": 2}],
        "exclude": [{"class": "wine glass", "count": 3}],
        "prompt": "a photo of two wine glasses",
    },
    {
        "tag": "color_attr",
        "include": [
            {"class": "handbag", "count": 1, "color": "pink"},
            {"class": "scissors", "count": 1, "color": "black"},
        ],
        "prompt": "a photo of a pink handbag and a black scissors",
    },
]


def _post_json(
    url: str, payload: dict[str, Any], timeout_s: float
) -> tuple[int, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        _ = resp.read()
        code = resp.getcode()
    return code, time.perf_counter() - start


def _build_payload(batch_size: int, only_strict: bool) -> dict[str, Any]:
    messages = []
    meta_datas = []
    for idx in range(batch_size):
        template = _METADATA_TEMPLATES[idx % len(_METADATA_TEMPLATES)]
        messages.append({"image": _PNG_BASE64, "prompt": template["prompt"]})
        meta_datas.append(json.loads(json.dumps(template)))
    metadatas = {
        "meta_datas": meta_datas,
        "only_strict": only_strict,
    }
    return {"model": "geneval", "messages": messages, "metadata": metadatas}


def _worker_run(args: tuple[str, int, int, bool, float, int]) -> dict[str, Any]:
    url, repeats, batch_size, only_strict, timeout_s, worker_id = args
    success = 0
    failures = 0
    latencies: list[float] = []

    for _idx in range(repeats):
        payload = _build_payload(batch_size, only_strict)
        try:
            code, latency = _post_json(url, payload, timeout_s)
            if code >= 400:
                failures += 1
            else:
                success += 1
                latencies.append(latency)
        except Exception:
            failures += 1

    return {
        "success": success,
        "failures": failures,
        "latencies": latencies,
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    idx = max(0, min(len(ordered) - 1, idx))
    return ordered[idx]


class TestRewardServerConcurrency(unittest.TestCase):
    def setUp(self):
        if os.environ.get("RUN_REWARD_SERVER_CONCURRENCY") != "1":
            self.skipTest("Set RUN_REWARD_SERVER_CONCURRENCY=1 to enable this test.")

        self.url = os.environ.get(
            "REWARD_SERVER_URL", "http://127.0.0.1:18085/v1/chat/completions"
        )
        self.processes = int(os.environ.get("CONCURRENCY_PROCESSES", "4"))
        self.repeats = int(os.environ.get("REQUESTS_PER_PROCESS", "5"))
        self.batch_size = int(os.environ.get("BATCH_SIZE", "1"))
        self.timeout_s = float(os.environ.get("REQUEST_TIMEOUT_S", "20"))
        self.only_strict = os.environ.get("ONLY_STRICT", "1") != "0"
        self.max_failure_rate = float(os.environ.get("MAX_FAILURE_RATE", "0"))
        self.allow_failure = os.environ.get("ALLOW_FAILURE", "0") == "1"
        self.start_method = os.environ.get("MP_START_METHOD", "spawn")

    def test_reward_server_concurrency(self):
        ctx = mp.get_context(self.start_method)
        args = [
            (
                self.url,
                self.repeats,
                self.batch_size,
                self.only_strict,
                self.timeout_s,
                worker_id,
            )
            for worker_id in range(self.processes)
        ]

        start = time.perf_counter()
        with ctx.Pool(processes=self.processes) as pool:
            results = pool.map(_worker_run, args)
        elapsed = time.perf_counter() - start

        total_success = sum(r["success"] for r in results)
        total_failures = sum(r["failures"] for r in results)
        total_requests = total_success + total_failures
        latencies = [lat for r in results for lat in r["latencies"]]

        print(
            f"[reward-server] url={self.url} processes={self.processes} "
            f"repeats={self.repeats} batch={self.batch_size} "
            f"success={total_success} failures={total_failures} "
            f"elapsed={elapsed:.2f}s"
        )
        if latencies:
            p50 = _percentile(latencies, 50)
            p95 = _percentile(latencies, 95)
            avg = statistics.mean(latencies)
            if p50 is not None and p95 is not None:
                print(
                    f"[reward-server] latency_s avg={avg:.3f} p50={p50:.3f} p95={p95:.3f}"
                )

        if total_requests == 0:
            self.fail("No requests were issued.")

        if not self.allow_failure:
            failure_rate = total_failures / total_requests
            self.assertLessEqual(
                failure_rate,
                self.max_failure_rate,
                f"Failure rate {failure_rate:.2%} exceeds max {self.max_failure_rate:.2%}",
            )


if __name__ == "__main__":
    unittest.main()
