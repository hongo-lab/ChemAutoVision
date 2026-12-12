#!/usr/bin/env bash
set -euo pipefail

CONTAINER_ID="${CONTAINER_ID:-5f055e6aadc5}"

echo "Starting CAM faithfulness shard 4/4 in container ${CONTAINER_ID}"
exec docker exec \
  -w /chemAutoVision/src \
  "${CONTAINER_ID}" \
  python3 -u run_selected_cam_faithfulness.py \
  --shard-index 3 \
  --num-shards 4 \
  "$@"
