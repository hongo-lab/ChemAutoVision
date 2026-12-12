#!/usr/bin/env bash
set -euo pipefail

CONTAINER_ID="${CONTAINER_ID:-a80fe046ff3e}"

echo "Starting CAM faithfulness shard 2/4 in container ${CONTAINER_ID}"
exec docker exec \
  -w /chemAutoVision/src \
  "${CONTAINER_ID}" \
  python3 -u run_selected_cam_faithfulness.py \
  --shard-index 1 \
  --num-shards 4 \
  "$@"
