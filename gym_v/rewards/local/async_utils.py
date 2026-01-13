from __future__ import annotations

import asyncio
import random
import threading
from typing import Awaitable, Callable, Iterable, TypeVar

import openai

T = TypeVar("T")


def build_async_client(
    *,
    azure_endpoint: str | None,
    api_version: str | None,
    api_key: str | None,
    base_url: str | None,
):
    if azure_endpoint:
        return openai.AsyncAzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_version=api_version or "2024-03-01-preview",
            api_key=api_key,
        )
    return openai.AsyncOpenAI(base_url=base_url, api_key=api_key)


def run_async(coro: Awaitable[T]) -> T:
    # Allow sync callers to run async code; if a loop exists, run in a worker thread.
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: dict[str, T] = {}
    error: dict[str, Exception] = {}

    def runner() -> None:
        thread_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(thread_loop)
        try:
            result["value"] = thread_loop.run_until_complete(coro)
        except Exception as exc:
            error["exc"] = exc
        finally:
            thread_loop.close()

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()

    if "exc" in error:
        raise error["exc"]
    return result["value"]


def is_retryable_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if status is None:
        return True
    if status == 429 or status >= 500:
        return True
    return False


async def retry_with_backoff(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int,
    base_delay: float,
    max_delay: float,
    jitter: float,
    retryable: Callable[[Exception], bool] = is_retryable_error,
) -> T:
    # Exponential backoff with optional jitter for transient failures.
    attempts = max(1, int(attempts))
    for attempt in range(attempts):
        try:
            return await fn()
        except Exception as exc:
            if attempt >= attempts - 1 or not retryable(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** attempt))
            if jitter:
                delay *= 1 + random.random() * jitter
            await asyncio.sleep(delay)
    raise RuntimeError("retry_with_backoff exhausted without returning")


async def gather_with_concurrency(limit: int | None, coros: Iterable[Awaitable[T]]) -> list[T]:
    # Cap concurrency to avoid flooding the API; None/<=0 means unbounded.
    tasks = list(coros)
    if not limit or limit <= 0:
        return await asyncio.gather(*tasks)
    semaphore = asyncio.Semaphore(limit)

    async def runner(coro: Awaitable[T]) -> T:
        async with semaphore:
            return await coro

    return await asyncio.gather(*[runner(task) for task in tasks])
