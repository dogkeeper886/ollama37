#!/usr/bin/env bash
# Recreate the container under test with the GPU launch count on or off (#660).
#
# With the count on, the server writes the number of GPU launches it has dispatched to
# OLLAMA37_LAUNCH_FILE inside the container (GGML_CUDA_LAUNCH_COUNT), for launches.ts to read.
#
# Usage: launch-count.sh on|off
#
# Knobs:
#   OLLAMA37_ROOT         repo root holding docker/ (default: two levels above this script)
#   OLLAMA37_LAUNCH_FILE  default /tmp/ollama37-launches
#   OLLAMA_HOST           default http://localhost:11434
#   COMPOSE_FILE          passed through to docker compose (the runner's .env sets it)
set -euo pipefail
root=${OLLAMA37_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
HOST=${OLLAMA_HOST:-http://localhost:11434}
case "${1:-}" in
  on)  export GGML_CUDA_LAUNCH_COUNT=${OLLAMA37_LAUNCH_FILE:-/tmp/ollama37-launches} ;;
  off) export GGML_CUDA_LAUNCH_COUNT= ;;
  *)   echo "usage: launch-count.sh on|off" >&2; exit 2 ;;
esac
(cd "$root/docker" && docker compose up -d --force-recreate)
for _ in $(seq 1 60); do curl -sf "$HOST/api/tags" >/dev/null && exit 0; sleep 2; done
echo "launch-count: the server did not answer at $HOST" >&2
exit 1
