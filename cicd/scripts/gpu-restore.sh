#!/usr/bin/env bash
# Give the GPU back and wait for the restored server to answer (#542, #743).
#
# Systemd host: stops OLLAMA37_SERVICE and starts OLLAMA37_YIELD_SERVICE again,
# only where the host named both and left the yielded one enabled -- so a job
# killed mid-run heals on the next one.
# k3s / Compose GPU node: stops the CI compose container when compose-managed
# (OLLAMA37_COMPOSE_MANAGED=1 or OLLAMA37_YIELD_K8S_DEPLOY set, unless OLLAMA37_NO_START=1)
# and scales any OLLAMA37_YIELD_K8S_DEPLOY Deployment(s) back to 1, waiting for readiness (#776).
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

if [ -z "${OLLAMA37_SERVICE:-}" ] && [ "${OLLAMA37_NO_START:-}" != "1" ] \
   && { [ "${OLLAMA37_COMPOSE_MANAGED:-}" = "1" ] || [ -n "${OLLAMA37_YIELD_K8S_DEPLOY:-}" ]; }; then
  (cd "$root/docker" && docker compose down) || true
fi

if [ -n "${OLLAMA37_YIELD_K8S_DEPLOY:-}" ]; then
  ns=${OLLAMA37_YIELD_K8S_NS:-llm}
  IFS=', ' read -r -a deploys <<< "$OLLAMA37_YIELD_K8S_DEPLOY"
  for deploy in "${deploys[@]}"; do
    [ -n "$deploy" ] || continue
    kubectl -n "$ns" scale "deployment/$deploy" --replicas=1
  done
  for deploy in "${deploys[@]}"; do
    [ -n "$deploy" ] || continue
    ready=
    for _ in $(seq 1 90); do
      ready=$(kubectl -n "$ns" get "deployment/$deploy" -o jsonpath='{.status.readyReplicas}' 2>/dev/null || true)
      [ "$ready" = "1" ] && break
      sleep 2
    done
    if [ "$ready" != "1" ]; then
      echo "gpu-restore: deployment/$deploy in $ns did not become ready (readyReplicas=${ready:-0})" >&2
      exit 1
    fi
  done
fi
