# gym-v

面向多模态/视觉推理任务的环境集合，覆盖推理类、文本类增强渲染、经典游戏 RL、GUI 任务与离线数据环境。同时提供 GenEval reward server（Ray Serve），通过 OpenAI 兼容的 `/v1/chat/completions` 接口对外服务。

## 快速开始

```bash
pip install -e .
# 可选：安装 git hook
uv run pre-commit install
```

## Reward Server（GenEval）

更多细节见 `deploy/REWARD_SERVER.md`。

### 启动

```bash
SCORE_JSON='{"geneval":{"device":"cuda","init":{"config_path":"...","ckpt_root":"...","object_names_path":"..."}}}' \
  ./deploy/start.sh
```

- `SCORE_JSON` 必须是映射形式（不再支持 `weight/w` 或数值简写）。
- Ray Serve 会自动合批；如需禁用合批，启动时设置 `--max-batch-size 1`。

### 请求格式（单图）

```bash
curl -s http://127.0.0.1:18085/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "geneval",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
          {"type": "text", "text": "score this image"}
        ]
      }
    ],
    "metadata": {
      "meta_datas": [ ... ],
      "only_strict": true
    }
  }'
```

### 响应结构

服务端返回 `reward_name -> list[dict]` 的结果，list 长度与请求图片数一致：

```json
{
  "geneval": [
    {
      "scores": 0.83,
      "rewards": 1.0,
      "strict_rewards": 1.0,
      "group_rewards": {"color_attr": 1.0},
      "group_strict_rewards": {"color_attr": 1.0},
      "reasoning": null,
      "extra": {}
    }
  ]
}
```

## 已接入环境列表

### ReasoningGym（推理类）
- `ReasoningGym/Sudoku-v0`
- `ReasoningGym/Maze-v0`
- `ReasoningGym/NQueens-v0`
- `ReasoningGym/GameOfLife-v0`
- `ReasoningGym/TowerOfHanoi-v0`
- `ReasoningGym/KnightSwap-v0`
- `ReasoningGym/MiniSudoku-v0`
- `ReasoningGym/Survo-v0`
- `ReasoningGym/Kakurasu-v0`
- `ReasoningGym/Tsumego-v0`
- `ReasoningGym/SpiralMatrix-v0`
- `ReasoningGym/RotateMatrix-v0`
- `ReasoningGym/BinaryMatrix-v0`
- `ReasoningGym/LargestIsland-v0`
- `ReasoningGym/RottenOranges-v0`
- `ReasoningGym/ShortestPath-v0`
- `ReasoningGym/RectangleCount-v0`
- `ReasoningGym/CircuitLogic-v0`
- `ReasoningGym/Arc1D-v0`

### TextArena（文本类增强渲染）
- `TextArena/Crosswords-v0`
- `TextArena/FifteenPuzzle-v0`
- `TextArena/FrozenLake-v0`
- `TextArena/Game2048-v0`
- `TextArena/LightsOut-v0`
- `TextArena/Minesweeper-v0`
- `TextArena/PegJump-v0`
- `TextArena/RushHour-v0`
- `TextArena/Sokoban-v0`
- `TextArena/Sudoku-v0`
- `TextArena/TowerOfHanoi-v0`
- `TextArena/Wordle-v0`
- `TextArena/WordSearch-v0`

### GameRL（经典游戏 RL 版）
- `GameRL/Snake-v0`
- `GameRL/Pacman-v0`
- `GameRL/Tetris-v0`
- `GameRL/SpaceInvaders-v0`
- `GameRL/Maze-v0`
- `GameRL/Lifegame-v0`
- `GameRL/LangtonAnt-v0`
- `GameRL/Minesweeper-v0`
- `GameRL/Sudoku-v0`

### GameRL QA（视觉问答/单轮）
- `GameRL/Snake-QA-v0` / `Pacman-QA-v0` 等共计 30 个 QA 环境

### GUI
- `Webshop`
- `miniwob`

### Offline（离线数据）
- `Offline/SingleTurn-v0`

## 开发

```bash
# 运行全部 pre-commit
pre-commit run --all-files

# 并发压测 reward server（可选）
RUN_REWARD_SERVER_CONCURRENCY=1 python -m pytest tests/test_reward_server_concurrency.py
```
