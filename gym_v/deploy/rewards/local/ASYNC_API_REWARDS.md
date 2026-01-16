# API 奖励异步说明

本文说明 API 类奖励的异步并发与 retry/backoff 机制，以及可调参数。

## 适用范围

以下 scorer 会调用外部 API，并支持并发：

- UnifiedReward（SGLang API）
- ImgEdit
- Rise
- Wise

`GEdit` 保持本地评测逻辑不变。

说明：当前 gym-v 仅保留 geneval 部署，本页作为后续扩展参考。

## 运行流程（概览）

每个 scorer 的逻辑一致：

1. 每个样本构造一个 async 请求（`_score_one` / `_chat`）。
2. 通过 `gather_with_concurrency(...)` 并发执行整个 batch。
3. 每次 API 调用包裹 `retry_with_backoff(...)`。
4. 对外仍保留同步 `__call__`，用 `run_async(...)` 执行异步批量。

这样可保持原有接口不变，同时提升吞吐。

## 核心辅助函数

定义在 `gym_v/deploy/rewards/local/async_utils.py`：

- `run_async(coro)`：
  - 当前无事件循环时直接 `asyncio.run`。
  - 若已有 loop，则在新线程中运行，避免报错。
- `gather_with_concurrency(limit, coros)`：
  - `limit=None` 或 `<=0`：不限制并发。
  - `limit>0`：限制最大并发，避免 API 被打爆。
- `retry_with_backoff(fn, attempts, base_delay, max_delay, jitter)`：
  - 指数退避（0.5s、1s、2s...）。
  - 抖动（jitter）可减少集中重试。
  - 对 429/5xx 或未知状态进行重试。

## 可调参数

所有 API 奖励统一支持：

- `max_concurrency`：最大并发请求数
- `max_retries`：总尝试次数
- `backoff_base`：初始退避秒数
- `backoff_max`：最大退避秒数
- `backoff_jitter`：抖动系数（0.0 关闭）

默认值：

- `max_concurrency=None`（不限制）
- `max_retries=3`
- `backoff_base=0.5`
- `backoff_max=8.0`
- `backoff_jitter=0.2`

## 参数推荐（经验值）

按稳定性与吞吐做三档建议：

- 稳定优先（小流量/调试）：
  - `max_concurrency=1~2`
  - `max_retries=2~3`
  - `backoff_base=0.5`
  - `backoff_max=4.0`
- 吞吐优先（批量训练）：
  - `max_concurrency=8~16`
  - `max_retries=3~5`
  - `backoff_base=0.5`
  - `backoff_max=8.0~12.0`
- 受限 API/QPS 较低：
  - `max_concurrency=2~4`
  - `max_retries=4~6`
  - `backoff_base=1.0`
  - `backoff_max=12.0~20.0`

## 用法示例

```python
from gym_v.deploy.rewards.local.wise.reward import WiseReward

reward = WiseReward(
    model="gpt-4o-2024-11-20",
    max_concurrency=8,
    max_retries=5,
    backoff_base=0.5,
    backoff_max=10.0,
    backoff_jitter=0.2,
)
```

## 退回旧行为（串行、无重试）

```python
reward = WiseReward(
    max_concurrency=1,
    max_retries=1,
)
```

## 备注

- 并发粒度是“样本级”。某些 scorer（如 Rise）在单个样本内部仍是串行多次 API 调用，用于保持 prompt 链路逻辑。
- 如果你的上层已经是 async 流程，可以直接调用 scorer 内部 async 方法；外部接口仍保留同步形式以保持兼容。
