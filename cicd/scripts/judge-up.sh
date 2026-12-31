#!/usr/bin/env bash
# Start the agent judge's own server and wait for it to answer (#597).
#
# The judge is a digest-pinned ollama37 image from the cicd-1 GitHub environment
# (JUDGE_IMAGE), so no build moves it: a CI build retags dogkeeper886/ollama37:latest,
# a local build replaces the host's own server, and the judge runs neither. It reads
# the host's model store read-only, never prunes it, and fails when its model is not
# the pinned one. runTest starts it after the body and removes it (judge-down.sh)
# before the GPU goes back.
#
# Knobs:
#   JUDGE_IMAGE               digest-pinned judge image (repo:tag@sha256:...; cicd-1 sets it)
#   OLLAMA37_MODELS_DIR       the host's model store (the runner's .env sets it)
#   OLLAMA37_GPU_DEVICES       GPU selection: "all" (default), one UUID, or comma-separated UUIDs (#743, #776)
#   OLLAMA37_JUDGE_GPU_DEVICES optional judge-only GPU override (default: OLLAMA37_GPU_DEVICES, #776)
#   OLLAMA37_JUDGE_CONTAINER   container name (default ollama37-judge)
#   OLLAMA37_JUDGE_PORT        host port (default 11435)
#   OLLAMA37_JUDGE_CTX         judge context length (default 8192, #804)
set -euo pipefail

NAME=${OLLAMA37_JUDGE_CONTAINER:-ollama37-judge}
IMAGE=${JUDGE_IMAGE:?judge-up: JUDGE_IMAGE must name the pinned judge image}
[[ "$IMAGE" == *@sha256:* ]] || { echo "judge-up: JUDGE_IMAGE must be pinned by @sha256: digest, got '$IMAGE'" >&2; exit 1; }
MODEL=ornith-1.5:9b
DIGEST=e5df7dcdd8a263994df62d610317e07be0d6af23f96fcbd8543273058fce575e
PORT=${OLLAMA37_JUDGE_PORT:-11435}
CTX=${OLLAMA37_JUDGE_CTX:-8192}
GPU_DEVICES=${OLLAMA37_JUDGE_GPU_DEVICES:-${OLLAMA37_GPU_DEVICES:-all}}
MODELS=${OLLAMA37_MODELS_DIR:?judge-up: OLLAMA37_MODELS_DIR must name the model store}

# A job killed mid-run leaves its judge behind; this one replaces it.
# Use NVIDIA_VISIBLE_DEVICES (matching docker/docker-compose.yml) rather than
# `--gpus device=...`, which rejects comma-separated multi-GPU UUIDs (#776).
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES="$GPU_DEVICES" \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e OLLAMA_CONTEXT_LENGTH="$CTX" \
  -e OLLAMA_NOPRUNE=1 \
  -p "$PORT:11434" \
  -v "$MODELS:/root/.ollama/models:ro" "$IMAGE" >/dev/null

tags=
for _ in $(seq 1 60); do tags=$(curl -sf "http://localhost:$PORT/api/tags") && break; sleep 2; done
[ -n "$tags" ] || { echo "judge-up: $NAME did not answer on :$PORT" >&2; exit 1; }
ver=$(curl -sf "http://localhost:$PORT/api/version" | jq -r '.version // "unknown"')
got=$(jq -r --arg m "$MODEL" '.models[] | select(.name == $m) | .digest' <<<"$tags")
[ "$got" = "$DIGEST" ] || { echo "judge-up: $MODEL is '${got:-missing}', want $DIGEST" >&2; exit 1; }
echo "judge-up: $MODEL on $IMAGE (version $ver, ctx=$CTX), :$PORT"
