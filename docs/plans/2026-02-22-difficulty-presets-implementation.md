# DIFFICULTY_PRESETS 实施计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 为 gym-v 的所有适用环境添加 DIFFICULTY_PRESETS，支持通过 `difficulty=0~9` 控制环境难度。

**Architecture:** 在 `make()` 函数中拦截 `difficulty` 参数，从环境类的 `DIFFICULTY_PRESETS` 获取预设参数并深度合并到 kwargs 中。半自动生成脚本分析环境参数签名，生成候选 PRESETS，人工审核后写入环境类。

**Tech Stack:** Python 3.10+, pytest, uv, OpenRouter API (Qwen3VL-7B)

**Design doc:** `docs/plans/2026-02-22-difficulty-presets-redesign.md`

---

## Phase 0: 分支准备

### Task 0: 重置 jw/difficulty 分支到 main

**Files:**
- None (git operations only)

**Step 1: 删除本地旧分支并从 main 创建新分支**

```bash
cd /Users/geniusgu/Code/projects/gym-unified/gym-v
git checkout main
git branch -D jw/difficulty
git checkout -b jw/difficulty
```

**Step 2: 强制推送到远端（覆盖旧的 PR 分支）**

```bash
git push origin jw/difficulty --force
```

Expected: PR #78 自动更新为只包含 design doc 的 commit。

---

## Phase 1: make() 中的 difficulty 处理逻辑

### Task 1: 为 make() 的 difficulty 处理写测试

**Files:**
- Create: `tests/test_difficulty.py`

**Step 1: 写 difficulty 处理的基础测试**

```python
"""Tests for the difficulty parameter in gym_v.make()."""

from __future__ import annotations

import pytest

import gym_v
from gym_v import Env


class _DummyDifficultyEnv(Env):
    """Minimal env with DIFFICULTY_PRESETS for testing."""

    DIFFICULTY_PRESETS: dict[int, dict] = {
        0: {"size": 3},
        1: {"size": 5},
        2: {"size": 8},
    }

    def __init__(self, size: int = 5, num_players: int = 1, **kwargs):
        super().__init__(num_players=num_players, **kwargs)
        self.size = size

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return {}, {}

    def inner_step(self, action):
        return {}, {}, True, False, {}


class _DummyNoDifficultyEnv(Env):
    """Minimal env without DIFFICULTY_PRESETS."""

    def __init__(self, num_players: int = 1, **kwargs):
        super().__init__(num_players=num_players, **kwargs)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return {}, {}

    def inner_step(self, action):
        return {}, {}, True, False, {}


@pytest.fixture(autouse=True)
def _register_dummy_envs():
    """Register and unregister dummy envs for each test."""
    gym_v.register(
        id="Test/DummyDifficulty-v0",
        entry_point=_DummyDifficultyEnv,
        kwargs=dict(size=5, num_players=1),
    )
    gym_v.register(
        id="Test/DummyNoDifficulty-v0",
        entry_point=_DummyNoDifficultyEnv,
        kwargs=dict(num_players=1),
    )
    yield
    gym_v.envs.registry.pop("Test/DummyDifficulty-v0", None)
    gym_v.envs.registry.pop("Test/DummyNoDifficulty-v0", None)


def test_difficulty_applies_preset():
    """difficulty=0 should override default size=5 with preset size=3."""
    env = gym_v.make("Test/DummyDifficulty-v0", difficulty=0, disable_env_checker=True)
    assert env.unwrapped.size == 3


def test_difficulty_highest_level():
    """difficulty=2 should set size=8."""
    env = gym_v.make("Test/DummyDifficulty-v0", difficulty=2, disable_env_checker=True)
    assert env.unwrapped.size == 8


def test_difficulty_user_kwargs_override():
    """User kwargs should override difficulty preset."""
    env = gym_v.make(
        "Test/DummyDifficulty-v0", difficulty=0, size=99, disable_env_checker=True
    )
    assert env.unwrapped.size == 99


def test_difficulty_invalid_level():
    """Unsupported difficulty level should raise ValueError."""
    with pytest.raises(ValueError, match="difficulty=5 not supported"):
        gym_v.make("Test/DummyDifficulty-v0", difficulty=5, disable_env_checker=True)


def test_difficulty_on_unsupported_env():
    """Passing difficulty to env without DIFFICULTY_PRESETS should raise ValueError."""
    with pytest.raises(ValueError, match="does not support difficulty"):
        gym_v.make("Test/DummyNoDifficulty-v0", difficulty=0, disable_env_checker=True)


def test_no_difficulty_preserves_default():
    """Not passing difficulty should use register() default kwargs."""
    env = gym_v.make("Test/DummyDifficulty-v0", disable_env_checker=True)
    assert env.unwrapped.size == 5
```

**Step 2: 运行测试确认失败**

```bash
cd /Users/geniusgu/Code/projects/gym-unified/gym-v
uv run pytest tests/test_difficulty.py -v
```

Expected: 所有 6 个测试 FAIL（make() 还没有 difficulty 处理逻辑）。

---

### Task 2: 实现 make() 中的 difficulty 处理

**Files:**
- Modify: `gym_v/envs/registration.py:605-630`

**Step 1: 在 registration.py 中添加 `_deep_merge` 辅助函数**

在 `make()` 函数之前（约第 565 行附近）添加：

```python
def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge override into base dict. Modifies base in-place and returns it."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base
```

**Step 2: 修改 make() 函数，在 kwargs 合并处添加 difficulty 处理**

找到 `registration.py` 中这段代码（约第 609-611 行）：

```python
    # Update the env spec kwargs with the `make` kwargs
    env_spec_kwargs = copy.deepcopy(env_spec.kwargs)
    env_spec_kwargs.update(kwargs)
```

替换为：

```python
    # Update the env spec kwargs with the `make` kwargs
    env_spec_kwargs = copy.deepcopy(env_spec.kwargs)

    # Handle difficulty parameter
    difficulty = kwargs.pop("difficulty", None)
    if difficulty is not None:
        # Load the environment class to check for DIFFICULTY_PRESETS
        if env_spec.entry_point is None:
            raise ValueError(f"{env_spec.id} registered but entry_point is not specified")
        elif callable(env_spec.entry_point):
            env_cls = env_spec.entry_point
        else:
            env_cls = load_env_creator(env_spec.entry_point)

        if not hasattr(env_cls, "DIFFICULTY_PRESETS"):
            raise ValueError(
                f"{env_spec.id} does not support the difficulty parameter "
                f"(no DIFFICULTY_PRESETS defined)"
            )
        presets = env_cls.DIFFICULTY_PRESETS
        if difficulty not in presets:
            valid_levels = sorted(presets.keys())
            raise ValueError(
                f"difficulty={difficulty} not supported for {env_spec.id}. "
                f"Valid levels: {valid_levels}"
            )
        preset_kwargs = copy.deepcopy(presets[difficulty])
        _deep_merge(env_spec_kwargs, preset_kwargs)

    # User kwargs override everything (including difficulty presets)
    env_spec_kwargs.update(kwargs)
```

**Step 3: 运行测试确认通过**

```bash
cd /Users/geniusgu/Code/projects/gym-unified/gym-v
uv run pytest tests/test_difficulty.py -v
```

Expected: 所有 6 个测试 PASS。

**Step 4: 提交**

```bash
git add gym_v/envs/registration.py tests/test_difficulty.py
git commit -m "feat(difficulty): add difficulty parameter support to make()"
```

---

## Phase 2: 半自动生成 DIFFICULTY_PRESETS

### Task 3: 写 PRESETS 生成脚本

**Files:**
- Create: `scripts/generate_presets.py`

**Step 1: 实现生成脚本**

脚本功能：
1. 遍历 `gym_v.envs.registry` 中所有环境
2. 加载环境类，通过 `inspect.signature()` 提取 `__init__` 参数
3. 识别数值型参数（int/float），排除 `num_players`, `cell_size`, `cell_px`, `padding` 等渲染参数
4. 根据 register() 中的默认值作为基线（≈ difficulty 2~3）
5. 用线性插值生成 0~9 级的参数值
6. 输出到 `scripts/presets_candidates.json`

脚本应该处理以下边界情况：
- 跳过无 entry_point 的环境
- 跳过纯外部数据集环境（Arc/ArcAgi, Arc/ReArc）
- 跳过评估/离线环境（GenEval, VLMEval, Offline, WISE）
- 对 `min_*` / `max_*` 参数对，同步调整
- 对嵌套参数（如 `dataset_kwargs`），递归处理

**Step 2: 运行脚本生成候选 PRESETS**

```bash
cd /Users/geniusgu/Code/projects/gym-unified/gym-v
uv run python scripts/generate_presets.py
```

Expected: 输出 `scripts/presets_candidates.json`，包含约 170+ 个环境的候选 PRESETS。

**Step 3: 提交**

```bash
git add scripts/generate_presets.py
git commit -m "feat(difficulty): add preset generation script"
```

---

### Task 4: 人工审核候选 PRESETS

**Files:**
- Modify: `scripts/presets_candidates.json`

**Step 1: 逐类别审核**

按以下顺序审核，对每个环境检查：
- 参数范围是否合理（不会导致超时或无效状态）
- 难度递增是否符合直觉（参数增大 = 更难？还是反转？）
- 级别数是否合适（删除冗余级别）
- Default 参数是否约等于 difficulty 2~3

审核顺序：Algorithmic → Cognition → Geometry → Graphs → Logic → Perception → Puzzles → Games → Spatial → Temporal → Arc

**Step 2: 标记不支持 difficulty 的环境**

在 JSON 中标记 `"skip": true` 和原因。

**Step 3: 提交审核结果**

```bash
git add scripts/presets_candidates.json
git commit -m "chore(difficulty): review and finalize preset candidates"
```

> **注意**: 这一步需要大量人工判断，可能需要多轮迭代。

---

### Task 5: 将 PRESETS 写入环境类

**Files:**
- Modify: 约 170+ 个环境 `.py` 文件
- Create: `scripts/write_presets.py` (写入脚本)

**Step 1: 写脚本将 JSON 中的 PRESETS 注入环境类**

脚本功能：
1. 读取审核后的 `presets_candidates.json`
2. 对每个非 skip 的环境，解析对应的 `.py` 文件
3. 在类定义后、`__init__` 之前插入 `DIFFICULTY_PRESETS` 类属性
4. 使用 `ast` 模块确保代码格式正确

**Step 2: 运行写入脚本**

```bash
cd /Users/geniusgu/Code/projects/gym-unified/gym-v
uv run python scripts/write_presets.py
```

**Step 3: 运行 ruff 格式化**

```bash
uv run ruff format gym_v/envs/
uv run ruff check gym_v/envs/ --fix
```

**Step 4: 提交**

```bash
git add gym_v/envs/ scripts/write_presets.py
git commit -m "feat(difficulty): add DIFFICULTY_PRESETS to all applicable environments"
```

---

## Phase 3: 自动化测试

### Task 6: 编写 difficulty 集成测试

**Files:**
- Modify: `tests/test_difficulty.py`

**Step 1: 添加集成测试——所有有 PRESETS 的环境每个级别能 reset()**

在 `tests/test_difficulty.py` 末尾追加：

```python
def _get_envs_with_presets() -> list[tuple[str, int]]:
    """Return (env_id, difficulty) pairs for all envs with DIFFICULTY_PRESETS."""
    from gym_v.envs.registration import load_env_creator, registry

    pairs = []
    for env_id, spec in registry.items():
        if spec.entry_point is None:
            continue
        try:
            cls = (
                spec.entry_point
                if callable(spec.entry_point)
                else load_env_creator(spec.entry_point)
            )
        except Exception:
            continue
        if hasattr(cls, "DIFFICULTY_PRESETS"):
            for d in cls.DIFFICULTY_PRESETS:
                pairs.append((env_id, d))
    return pairs


@pytest.mark.parametrize("env_id,difficulty", _get_envs_with_presets())
def test_env_difficulty_reset(env_id: str, difficulty: int):
    """Every difficulty level of every env with PRESETS should reset() successfully."""
    env = gym_v.make(env_id, difficulty=difficulty, disable_env_checker=True)
    obs, info = env.reset(seed=42)
    # Observation should be non-empty
    assert obs is not None


@pytest.mark.parametrize("env_id,difficulty", _get_envs_with_presets())
def test_env_difficulty_unique_params(env_id: str, difficulty: int):
    """Each difficulty level should produce different parameters from at least one neighbor."""
    from gym_v.envs.registration import load_env_creator, registry

    spec = registry[env_id]
    cls = (
        spec.entry_point
        if callable(spec.entry_point)
        else load_env_creator(spec.entry_point)
    )
    presets = cls.DIFFICULTY_PRESETS
    levels = sorted(presets.keys())
    # Each level's params should differ from at least one adjacent level
    if len(levels) >= 2:
        idx = levels.index(difficulty)
        if idx > 0:
            assert presets[difficulty] != presets[levels[idx - 1]]
        if idx < len(levels) - 1:
            assert presets[difficulty] != presets[levels[idx + 1]]
```

**Step 2: 运行测试**

```bash
cd /Users/geniusgu/Code/projects/gym-unified/gym-v
uv run pytest tests/test_difficulty.py -v --timeout=120
```

Expected: 所有测试 PASS。对超时的环境记录下来，后续调整 PRESETS。

**Step 3: 提交**

```bash
git add tests/test_difficulty.py
git commit -m "test(difficulty): add integration tests for all difficulty presets"
```

---

## Phase 4: 模型评测 + 可视化报告

### Task 7: 编写评测脚本

**Files:**
- Create: `scripts/eval_difficulty.py`

**Step 1: 实现评测脚本**

脚本功能：
1. 遍历所有有 DIFFICULTY_PRESETS 的单轮环境
2. 对每个环境，运行 default（不传 difficulty）和比 default 更难的级别
3. 每个级别：10 个 seed × 每 seed 8 次 = 80 次采样
4. 用 OpenRouter API 调用 Qwen3VL-7B 进行推理
5. 收集 reward 和 accuracy 数据
6. 输出 JSON 结果文件

关键实现点：
- OpenRouter API 调用需要 base64 编码图片
- 需要并发/批处理以控制速度
- 需要 `OPENROUTER_API_KEY` 环境变量

**Step 2: 运行评测**

```bash
cd /Users/geniusgu/Code/projects/gym-unified/gym-v
OPENROUTER_API_KEY=xxx uv run python scripts/eval_difficulty.py --output reports/difficulty_eval/results.json
```

**Step 3: 提交脚本（不提交结果）**

```bash
git add scripts/eval_difficulty.py
git commit -m "feat(difficulty): add model evaluation script for difficulty presets"
```

---

### Task 8: 编写报告生成脚本

**Files:**
- Create: `scripts/generate_difficulty_report.py`

**Step 1: 实现 HTML 报告生成**

脚本功能：
1. 读取评测结果 JSON
2. 对每个环境生成 HTML 页面，包含：
   - 各级别的样本图片（每级 3 张）
   - 参数表格
   - 模型准确率 bar chart（default vs difficulty 4~9）
   - 答案分布统计
3. 生成索引页面（按类别分组，环境列表 + 准确率概览）

**Step 2: 运行生成报告**

```bash
cd /Users/geniusgu/Code/projects/gym-unified/gym-v
uv run python scripts/generate_difficulty_report.py --input reports/difficulty_eval/results.json --output reports/difficulty_eval/
```

Expected: 在 `reports/difficulty_eval/` 下生成 HTML 报告。

**Step 3: 提交脚本**

```bash
git add scripts/generate_difficulty_report.py
git commit -m "feat(difficulty): add HTML report generator for difficulty evaluation"
```

---

## Phase 5: 迭代修正

### Task 9: 根据评测结果修正 PRESETS

**Files:**
- Modify: 需要修正的环境 `.py` 文件

**Step 1: 分析报告，识别问题环境**

检查标准：
- 准确率没有随 difficulty 下降 → 难度区分不足
- 某个级别 reset() 超时 → 参数过大
- 答案分布异常（全 0 或全 1） → 参数设置不合理

**Step 2: 修正 PRESETS 并重新测试**

对每个问题环境：
1. 调整 PRESETS 参数
2. 运行 `uv run pytest tests/test_difficulty.py -k <env_name> -v`
3. 如有必要重新跑评测

**Step 3: 提交修正**

```bash
git add gym_v/envs/
git commit -m "fix(difficulty): adjust PRESETS based on evaluation results"
```

---

## Phase 6: 最终验证 + PR 更新

### Task 10: 最终验证

**Step 1: 运行全部测试**

```bash
cd /Users/geniusgu/Code/projects/gym-unified/gym-v
uv run pytest tests/ -v --timeout=120
```

**Step 2: 推送并更新 PR**

```bash
git push origin jw/difficulty
```

PR #78 会自动更新。更新 PR description 反映新的设计和覆盖范围。
