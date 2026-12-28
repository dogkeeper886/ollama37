#!/usr/bin/env bash
# Give the GPU back and wait for the restored server to answer (#542, #743).
#
# Systemd host: stops OLLAMA37_SERVICE and starts OLLAMA37_YIELD_SERVICE again,
# only where the host named both and left the yielded one enabled -- so a job
# killed mid-run heals on the next one.
# k3s GPU node: stops the CI compose container (unless OLLAMA37_NO_START=1) and
# scales OLLAMA37_YIELD_K8S_DEPLOY back to 1, waiting for rollout readiness.
# A host that names neither is untouched.
#
# Knobs: as gpu-yield.sh.
set -euo pipefail
HOST=${OLLAMA_HOST:-http://localhost:11434}
root=${OLLAMA37_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}

if [ -n "${OLLAMA37_SERVICE:-}" ]; then
  systemctl --user stop "$OLLAMA37_SERVICE"
  if [ -n "${OLLAMA37_YIELD_SERVICE:-}" ] && systemctl --user is-enabled --quiet "$OLLAMA37_YIELD_SERVICE"; then
    systemctl --user start "$OLLAMA37_YIELD_SERVICE"
    for _ in $(seq 1 60); do curl -sf "$HOST/api/tags" >/dev/null && break; sleep 2; done
    curl -sf "$HOST/api/tags" >/dev/null || { echo "gpu-restore: $OLLAMA37_YIELD_SERVICE did not come back at $HOST" >&2; exit 1; }
  fi
fi

if [ -n "${OLLAMA37_YIELD_K8S_DEPLOY:-}" ]; then
  ns=${OLLAMA37_YIELD_K8S_NS:-llm}
  if [ -z "${OLLAMA37_SERVICE:-}" ] && [ "${OLLAMA37_NO_START:-}" != "1" ]; then
    (cd "$root/docker" && docker compose down) || true
  fi
  kubectl -n "$ns" scale "deployment/$OLLAMA37_YIELD_K8S_DEPLOY" --replicas=1
  kubectl -n "$ns" rollout status "deployment/$OLLAMA37_YIELD_K8S_DEPLOY" --timeout=180s
fi
