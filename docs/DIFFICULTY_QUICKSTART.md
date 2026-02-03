# Difficulty 快速上手指南

本文档展示如何为环境添加 difficulty 支持，以及如何使用 difficulty 功能。

## 使用 Difficulty

### 1. 创建环境时指定 difficulty

```python
# 简单：直接传入 difficulty
env = gym_v.make("RLVENumbrixEnv", difficulty=5)

# difficulty 会自动映射到合适的参数
# 例如 difficulty=5 -> max_n_m=6, sparsity=0.4
```

### 2. 显式参数优先级更高

```python
# 显式参数会覆盖 difficulty 的设置
env = gym_v.make("RLVENumbrixEnv", difficulty=5, max_n_m=8)
# 结果：max_n_m=8 (显式), sparsity=0.4 (来自 difficulty)
```

### 3. 不使用 difficulty（传统方式）

```python
# 不传 difficulty，使用默认值或显式参数
env = gym_v.make("RLVENumbrixEnv", max_n_m=6, sparsity=0.5)
```

## 为新环境添加 Difficulty 支持

### Step 1: 创建 Controller

在对应领域的 `parameter_controllers.py` 中添加控制器：

```python
class MyNewEnvController(ParameterController):
    """Controller for MyNewEnv difficulty.

    Progression:
    - difficulty 0-5: Grow size from 3 to 8
    - difficulty 6+: Keep size at 8, increase complexity
    """

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        # Phase 1: Grow size
        if difficulty <= 5:
            return {
                "size": 3 + difficulty,  # 3, 4, 5, 6, 7, 8
                "complexity": 0.3,
            }

        # Phase 2: Max size, increase complexity
        return {
            "size": 8,
            "complexity": min(0.8, 0.3 + (difficulty - 5) * 0.1),
        }
```

### Step 2: 注册 Controller

```python
# 在同一文件的 CONTROLLER_REGISTRY 中添加
CONTROLLER_REGISTRY = {
    ...
    "MyNewEnv": MyNewEnvController,
}
```

### Step 3: 环境中使用

在环境的 `__init__` 中：

```python
def __init__(
    self,
    size: int | None = None,
    complexity: float | None = None,
    difficulty: int | None = None,
    **kwargs
):
    super().__init__(difficulty=difficulty, **kwargs)

    # 参数解析逻辑（简单模式）
    defaults = {"size": 5, "complexity": 0.5}  # 默认值

    if difficulty is not None:
        # 从 controller 获取参数
        defaults = MyNewEnvController.get_parameters(difficulty)

    # 显式参数覆盖
    self._size = size if size is not None else defaults["size"]
    self._complexity = complexity if complexity is not None else defaults["complexity"]
```

## 设计指南

### 1. 单调递增原则

参数应该随 difficulty 单调递增（不下降）：

```python
# ✅ 好的设计
if difficulty <= 3:
    return {"size": 2 + difficulty}  # 2, 3, 4, 5
else:
    return {"size": 5 + (difficulty - 3)}  # 继续增长

# ❌ 不好的设计
if difficulty <= 3:
    return {"size": 5}
else:
    return {"size": 3}  # 反而变小了！
```

### 2. 优先增长"规模"类参数

建议顺序：
1. 先增长规模（size, grid_size, num_objects）
2. 再增长密度/复杂度（sparsity, density, complexity）

```python
# ✅ 推荐的渐进策略
if difficulty <= 5:
    return {"size": 3 + difficulty, "density": 0.3}  # 先增大尺寸
else:
    return {"size": 8, "density": 0.3 + (difficulty - 5) * 0.05}  # 再增加密度
```

### 3. 合理的取值范围

- 不要让参数范围太大（避免极端困难）
- 使用 `min()` 限制上界

```python
# ✅ 有上界保护
return {"size": min(10, 3 + difficulty)}  # 最大到 10

# ❌ 无限增长
return {"size": 3 + difficulty}  # difficulty=100 会导致 size=103
```

### 4. 清晰的注释

每个 controller 都应该有：
- 文档字符串说明用途
- 每个阶段的注释
- 参数取值的说明

```python
class MyController(ParameterController):
    """Controller for XXX environment.

    Progression:
    - difficulty 0-3: [说明这个阶段做什么]
    - difficulty 4+: [说明这个阶段做什么]
    """

    @staticmethod
    def get_parameters(difficulty: int) -> dict[str, Any]:
        # Stage 1: [具体说明]
        if difficulty <= 3:
            return {"param": value}  # [解释这个值]

        # Stage 2: [具体说明]
        return {"param": other_value}  # [解释这个值]
```

## 常见模式

### 模式 1: 纯线性增长

```python
@staticmethod
def get_parameters(difficulty: int) -> dict[str, Any]:
    return {"size": min(15, 5 + difficulty)}  # 5, 6, 7, ..., 15
```

### 模式 2: 分段增长

```python
@staticmethod
def get_parameters(difficulty: int) -> dict[str, Any]:
    if difficulty <= 5:
        return {"level": "Easy"}
    elif difficulty <= 10:
        return {"level": "Medium"}
    else:
        return {"level": "Hard"}
```

### 模式 3: 先增大小，再增密度

```python
@staticmethod
def get_parameters(difficulty: int) -> dict[str, Any]:
    if difficulty <= 5:
        # 先增加尺寸
        return {"size": 3 + difficulty, "density": 0.3}
    else:
        # 尺寸到顶，增加密度
        return {
            "size": 8,
            "density": min(0.7, 0.3 + (difficulty - 5) * 0.05)
        }
```

### 模式 4: 多参数独立增长

```python
@staticmethod
def get_parameters(difficulty: int) -> dict[str, Any]:
    return {
        "size": min(10, 5 + difficulty),
        "obstacles": min(20, 5 + difficulty * 2),
        "time_limit": max(30, 100 - difficulty * 5),  # 时间越来越少
    }
```

## 测试你的 Controller

### 快速测试

```python
# 打印不同 difficulty 的参数
controller = MyNewEnvController()
for diff in [0, 3, 5, 7, 10]:
    params = controller.get_parameters(diff)
    print(f"difficulty {diff}: {params}")
```

### 单调性检查

```python
# 确保参数不会随 difficulty 下降
prev_size = 0
for diff in range(20):
    params = controller.get_parameters(diff)
    size = params["size"]
    assert size >= prev_size, f"Size decreased at difficulty {diff}"
    prev_size = size
```

## 参考示例

查看现有的控制器实现：

- **简单增长**: `RLVEGridSizeController`
- **多阶段**: `RLVENumbrixController`
- **离散档位**: `GameRLMinesweeperController`
- **多参数**: `RLVEGraphController`

完整代码在：
- `gym_v/envs/rlve/parameter_controllers.py`
- `gym_v/envs/vgrp/parameter_controllers.py`
- `gym_v/envs/gamerl/parameter_controllers.py`
