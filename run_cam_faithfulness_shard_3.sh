#!/usr/bin/env bash
set -euo pipefail

CONTAINER_ID="${CONTAINER_ID:-a9cca8f0945e}"

echo "Starting CAM faithfulness shard 3/4 in container ${CONTAINER_ID}"
exec docker exec \
  -w /chemAutoVision/src \
  "${CONTAINER_ID}" \
  python3 -u run_selected_cam_faithfulness.py \
  --shard-index 2 \
  --num-shards 4 \
  "$@"
