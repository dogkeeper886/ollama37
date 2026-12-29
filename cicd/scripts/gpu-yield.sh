#!/usr/bin/env bash
# Hand the GPU to the server under test and wait for it to answer (#542, #743).
#
# Supports two GPU hand-over modes via the runner's .env:
#   1. Systemd host (e.g. Tesla K80): names OLLAMA37_SERVICE (unit under test)
#      and OLLAMA37_YIELD_SERVICE (unit to stop first).
#   2. k3s GPU node (e.g. 1080 Ti / RTX 3060 / mixed): names OLLAMA37_YIELD_K8S_DEPLOY
#      (one or more comma/space-separated Deployments to scale to 0 before starting the CI container).
#   3. Standalone Compose host/card (no k3s Deployment to yield): sets OLLAMA37_COMPOSE_MANAGED=1 (#776).
# A host that names none of these is left alone: its server is whatever already
# listens on OLLAMA_HOST.
#
# Knobs:
#   OLLAMA37_SERVICE           systemd unit to start; unset = none
#   OLLAMA37_YIELD_SERVICE     systemd unit to stop first; unset = none
#   OLLAMA37_YIELD_K8S_DEPLOY  k3s Deployment(s) (comma/space-separated) to scale to 0; unset = none (#743, #776)
#   OLLAMA37_YIELD_K8S_NS      namespace for OLLAMA37_YIELD_K8S_DEPLOY (default llm)
#   OLLAMA37_COMPOSE_MANAGED   1 = start/stop the CI docker compose container even without k3s yield (#776)
#   OLLAMA37_NO_START          1 = yield live GPU consumer only, do not start CI container (canary.sh)
#   OLLAMA37_COMPOSE_FALLBACK  1 = on a host with no OLLAMA37_SERVICE, docker compose
#                              up the container instead of only waiting for a server;
#                              set by the setup workflow, which owns the container
#   OLLAMA37_ROOT              repo root holding docker/ (default: two levels above this script)
#   OLLAMA_HOST                default http://localhost:11434
set -euo pipefail
HOST=${OLLAMA_HOST:-http://localhost:11434}
root=${OLLAMA37_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}

if [ -n "${OLLAMA37_YIELD_K8S_DEPLOY:-}" ]; then
  ns=${OLLAMA37_YIELD_K8S_NS:-llm}
  IFS=', ' read -r -a deploys <<< "$OLLAMA37_YIELD_K8S_DEPLOY"
  for deploy in "${deploys[@]}"; do
    [ -n "$deploy" ] || continue
    kubectl -n "$ns" scale "deployment/$deploy" --replicas=0
  done
  for deploy in "${deploys[@]}"; do
    [ -n "$deploy" ] || continue
    replicas=
    for _ in $(seq 1 60); do
      replicas=$(kubectl -n "$ns" get "deployment/$deploy" -o jsonpath='{.status.replicas}' 2>/dev/null || true)
      [ -z "$replicas" ] || [ "$replicas" = "0" ] && break
      sleep 2
    done
    if [ -n "$replicas" ] && [ "$replicas" != "0" ]; then
      echo "gpu-yield: deployment/$deploy in $ns still has $replicas replica(s)" >&2
      exit 1
    fi
  done
fi

if [ -n "${OLLAMA37_SERVICE:-}" ]; then
  systemctl --user stop 'ollama37-*' || true
  [ -z "${OLLAMA37_YIELD_SERVICE:-}" ] || systemctl --user stop "$OLLAMA37_YIELD_SERVICE"
  systemctl --user start "$OLLAMA37_SERVICE"
elif [ "${OLLAMA37_NO_START:-}" = "1" ]; then
  echo "gpu-yield: yielded GPU without starting CI container (OLLAMA37_NO_START=1)"
elif [ "${OLLAMA37_COMPOSE_MANAGED:-}" = "1" ] || [ "${OLLAMA37_COMPOSE_FALLBACK:-}" = "1" ] || [ -n "${OLLAMA37_YIELD_K8S_DEPLOY:-}" ]; then
  docker volume inspect ollama-data >/dev/null 2>&1 || docker volume create ollama-data >/dev/null
  (cd "$root/docker" && docker compose up -d)
else
  echo "gpu-yield: no OLLAMA37_SERVICE on this host; testing whatever serves $HOST"
fi

for _ in $(seq 1 60); do curl -sf "$HOST/api/tags" >/dev/null && exit 0; sleep 2; done
echo "gpu-yield: the server under test did not answer at $HOST" >&2
exit 1
