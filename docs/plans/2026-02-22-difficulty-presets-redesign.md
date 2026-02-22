# DIFFICULTY_PRESETS 重新设计

**日期**: 2026-02-22
**PR**: https://github.com/ModalMinds/gym-v/pull/78
**分支**: `jw/difficulty`（从 main 重新开始）

## 背景

PR #78 之前为 114/122 个环境添加了 `DIFFICULTY_PRESETS`（0~9 级），但存在以下问题：

1. 强制所有环境都做 10 级，部分环境参数空间不足以区分 10 个级别
2. 部分级别的参数和图片差异不明显
3. 部分环境高难度设置导致超时或答案分布异常

需要从 main 分支重新开始，重新设计每个环境的 PRESETS。

## 设计决策

| 决策 | 选择 |
|------|------|
| 接口 | 保持 `difficulty=0~9` 整数参数 |
| 级别数 | 每个环境自行决定，能做几级做几级，不强制 10 级 |
| 不支持的级别 | 传入不支持的 difficulty 值报错 |
| Default 映射 | Default 参数约等于中等偏下难度 |
| 框架代码 | 只改 PRESETS 内容，保留现有 make()/注册机制 |
| 生成方式 | 半自动生成 + 人工审核 |

## 1. make() 中的 difficulty 处理

在 `registration.py` 的 `make()` 函数中添加 difficulty 参数处理：

```python
difficulty = kwargs.pop("difficulty", None)
if difficulty is not None:
    env_cls = load_env_creator(env_spec.entry_point)
    if not hasattr(env_cls, "DIFFICULTY_PRESETS"):
        raise ValueError(f"{env_spec.id} does not support difficulty parameter")
    presets = env_cls.DIFFICULTY_PRESETS
    if difficulty not in presets:
        valid = sorted(presets.keys())
        raise ValueError(
            f"difficulty={difficulty} not supported for {env_spec.id}. Valid: {valid}"
        )
    preset_kwargs = copy.deepcopy(presets[difficulty])
    _deep_merge(env_spec_kwargs, preset_kwargs)

env_spec_kwargs.update(kwargs)  # 用户 kwargs 最终覆盖
```

参数优先级：`register() default < DIFFICULTY_PRESETS < 用户 kwargs`

需要实现 `_deep_merge()` 辅助函数处理嵌套字典（如 `dataset_kwargs`）。

## 2. DIFFICULTY_PRESETS 格式

每个支持难度的环境类定义类属性：

```python
class SomeEnv(Env):
    DIFFICULTY_PRESETS: dict[int, dict[str, Any]] = {
        0: {"max_n": 3},       # 最简单
        1: {"max_n": 4},
        # ...
        N: {"max_n": 12},      # 该环境能支持的最高级别（N <= 9）
    }
```

### 分级规则

- `difficulty=0` 始终是最简单配置
- Default 参数 ≈ difficulty 2~3（中等偏下）
- 每级之间的参数必须有实质差异（不同参数组合 → 不同图片表现）
- 参数空间小的环境可以只有 3~5 级
- 无法产生有意义难度区分的环境不定义 PRESETS

### 不支持 difficulty 的环境

- 外部数据集驱动：Arc/ArcAgi, Arc/ReArc
- 离线/评估环境：Offline/*, GenEval/*, VLMEval/*, WISE/*
- 参数空间太小无法区分的环境

## 3. 半自动生成流程

### Step 1: 生成脚本 `scripts/generate_presets.py`

分析每个环境类的 `__init__` 参数签名，自动生成候选 PRESETS：

- 提取数值型参数（`min_*`, `max_*`, `size`, `grid_size`, `width`, `height` 等）
- 根据 register() 默认值确定基线（≈ difficulty 2~3）
- 线性/对数插值生成 0~9 级参数
- 对反直觉参数（如 `clues` 越多越简单）标注反转
- 输出 JSON 文件供审核

### Step 2: 人工审核 + 修正

- 逐类别审核（Algorithmic → Graphs → Logic → ...）
- 移除无法区分难度的环境
- 调整参数范围（避免超时、答案分布异常）
- 确认每个环境的级别数

### Step 3: 写入环境类

将审核后的 PRESETS 写入各环境类文件。

## 4. 验证流程

### 阶段 1: pytest 自动化测试

新增 `tests/test_difficulty.py`：

- 每个有 DIFFICULTY_PRESETS 的环境，每个级别能成功 `reset()`
- 不同级别的参数确实不同
- observation 包含有效图片
- 传入不支持的 difficulty 值报错
- 用户 kwargs 能覆盖预设值

### 阶段 2: 模型评测 + 可视化报告

新增 `scripts/eval_difficulty.py`：

- **模型**: Qwen3VL-7B (OpenRouter API)
- **采样**: 每个 difficulty 级别 × 10 seed × 每 seed 8 次 = 80 次
- **对比**: default vs 比 default 更难的级别
- **报告**: HTML 页面，展示各级别样本图片、参数、答案、模型准确率对比

预期结论：difficulty 越高 → 模型准确率越低（整体趋势一致即可）。

## 环境覆盖范围

主要类别（196 个环境）：

| 类别 | 数量 | 预期支持难度 |
|------|------|------------|
| Games | 31 | 大部分支持 |
| Spatial | 30 | 大部分支持 |
| Graphs | 24 | 全部支持 |
| Puzzles | 23 | 大部分支持 |
| Algorithmic | 21 | 全部支持 |
| Logic | 17 | 全部支持 |
| Temporal | 13 | 大部分支持 |
| Perception | 12 | 部分支持 |
| Geometry | 8 | 全部支持 |
| Cognition | 8 | 全部支持 |
| Arc | 3 | 部分支持 |
| 其他 (Eval/Offline) | 6 | 不支持 |
