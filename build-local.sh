#!/usr/bin/env bash
# Usage: OLLAMA_VERSION=<version> ./build-local.sh [--clean] [--profile fleet|release] [--jobs N]
#   --profile fleet    3-arch fleet CUBINs (37;61;86, default for fast local dev)
#   --profile release  full 9-arch sweep (37..86, matches release.yml)
#   --clean            wipe the selected profile's out-of-source build dir first
#   --cache-list / --cache-rm <p> / --cache-prune  manage script-owned build caches (#757)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)

is_cache_op=0
has_profile=0
for arg in "$@"; do
  case "$arg" in
    --cache-list|--cache-rm|--cache-prune|-h|--help) is_cache_op=1 ;;
    --profile) has_profile=1 ;;
  esac
done

if [ "$is_cache_op" -eq 1 ]; then
  exec env OLLAMA37_ROOT="$ROOT" "$ROOT/cicd/scripts/compile-in-builder.sh" "$@"
fi

OLLAMA_VERSION=${OLLAMA_VERSION:?set OLLAMA_VERSION, e.g. OLLAMA_VERSION=2.4.0}

if pgrep -f "^$ROOT/dist/bin/ollama" >/dev/null; then
  echo "build-local: $ROOT/dist/bin/ollama is running; stop it first (systemctl --user stop ollama)" >&2
  exit 1
fi

args=()
[ "$has_profile" -eq 1 ] || args+=(--profile fleet)
args+=("$@")

OLLAMA37_ROOT="$ROOT" OLLAMA_VERSION="$OLLAMA_VERSION" \
  "$ROOT/cicd/scripts/compile-in-builder.sh" "${args[@]}"

"$ROOT/dist/bin/ollama" --version 2>&1 | tail -1
