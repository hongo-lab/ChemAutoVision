#!/usr/bin/env bash
set -euo pipefail

CONTAINER_ID="${CONTAINER_ID:-7c66e86425f5}"

echo "Starting CAM faithfulness shard 1/4 in container ${CONTAINER_ID}"
exec docker exec \
  -w /chemAutoVision/src \
  "${CONTAINER_ID}" \
  python3 -u run_selected_cam_faithfulness.py \
  --shard-index 0 \
  --num-shards 4 \
  "$@"
