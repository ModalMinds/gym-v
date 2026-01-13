Reward Server 设计说明

目标
- 把 reward 计算从本地训练逻辑中拆出来，独立部署成服务。
- 统一用 `multi_score` 计算多种 reward，返回同一套格式。
- 支持动态 batching，提高吞吐，降低每次请求的模型开销。

文件结构
- `flow_grpo/rewards/server.py`：Ray Serve 服务实现，内部调用 `multi_score`。
- `flow_grpo/rewards/deploy.py`：部署入口，负责启动 Ray Serve 并加载配置。
- `start.sh`：最简启动脚本。

部署分离的思路
- 训练端只需要“调用奖励函数”的接口，不需要关心模型加载与服务部署。
- 服务端负责：
  - 初始化 reward 组件（`multi_score`）。
  - 接收请求并统一做输入格式归一化（images/prompts/metadata）。
  - 做动态 batch 合并，减少模型反复加载和小 batch 推理的开销。
- 这样训练时可以把 reward 放在另一台机器或同机的独立进程上运行。

动态 batching 的思路
- 使用 Ray Serve 的 `@serve.batch` 把多个请求合并成一个大 batch。
- 合并时按 `only_strict` 维度分组，确保 geneval 这类严格/非严格逻辑不互相干扰。
- 元数据处理：
  - 如果 metadata 是 list 或包含 `meta_datas`，认为“可合并”，直接拼接进入大 batch。
  - 如果 metadata 是 reward 专用的 dict（非 per-sample），认为“不可合并”，该请求单独处理。
- 推理完成后，把大 batch 的结果按请求切回去，保证每个请求拿到自己的 scores。

请求格式（HTTP JSON）
- `images`：单个或列表；支持 bytes 或 base64（配合 `input_format="base64"`）。
- `prompts`：单个或列表；没有就自动填空字符串。
- `metadata`：可选；list（逐样本）或 dict（含 `meta_datas`）。
- `ref_images`：可选；`image_similarity` 需要它。
- `only_strict`：可选，默认 true。
- `input_format`：可选，设置为 `base64` 时会自动解码。

接口路径
- `POST /score`

启动方式
```
SCORE_JSON='{"clipscore":{"w":1.0}}' ./start.sh
```
说明
- `start.sh` 默认 `NUM_REPLICAS=16`、`NUM_GPUS=1`，覆盖可用环境变量改。

多卡路由说明
- 对外仍然是一个统一的 HTTP 接口（同一个 host/port）。
- Ray Serve 在内部把请求分发到多个 replica；每个 replica 绑定一张 GPU。
- 动态 batching 只在单个 replica 内生效，不会跨 replica 合并。

多卡启动示例
```
ray start --head

python -m flow_grpo.rewards.deploy \
  --score-json '{"clipscore":{"w":1.0}}' \
  --device cuda \
  --num-replicas 8 \
  --num-gpus 1 \
  --host 0.0.0.0 \
  --port 18080
```

动态 batching 参数
- `--max-batch-size`：最大合并 batch 大小。
- `--batch-wait-s`：等待更多请求进入 batch 的时间窗口（秒）。

依赖
- 服务端入口使用 FastAPI 路由；需安装 `fastapi`。

扩展建议
- 重模型单独部署（多副本/多 GPU），轻量 reward 可合并到一个服务里。
- 如果 reward 特别耗时，可把 `max_batch_size` 调大，提升吞吐。
