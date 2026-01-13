#!/usr/bin/env bash
set -e

SCORE_JSON=${SCORE_JSON:-'{"clipscore":{"w":1.0}}'}
DEVICE=${DEVICE:-cuda}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-18080}
NUM_REPLICAS=${NUM_REPLICAS:-16}
NUM_GPUS=${NUM_GPUS:-1}

ray start --head --port=6379 >/dev/null

python -m flow_grpo.rewards.deploy \
  --ray-address auto \
  --score-json "${SCORE_JSON}" \
  --device "${DEVICE}" \
  --num-replicas "${NUM_REPLICAS}" \
  --num-gpus "${NUM_GPUS}" \
  --host "${HOST}" \
  --port "${PORT}"
