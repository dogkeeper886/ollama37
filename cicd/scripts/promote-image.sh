#!/usr/bin/env bash
# Promote a verified candidate image to immutable release tags without rebuilding (#743).
#
# Pulls SOURCE_IMAGE if needed, confirms its baked version is not 0.0.0, then tags
# and pushes RELEASE_TAG (and optionally :latest) to DOCKERHUB_REPO and, when set,
# MIRROR_REPO.
#
# Knobs:
#   SOURCE_IMAGE     verified candidate image ref or digest (required)
#   RELEASE_TAG      immutable release tag, e.g. v2.4.0 (required)
#   DOCKERHUB_REPO   default dogkeeper886/ollama37
#   MIRROR_REPO      optional private/LAN mirror repo, e.g. registry.example/ollama37/ollama37
#   PUSH_LATEST      true|false (default true)
set -euo pipefail

SOURCE=${SOURCE_IMAGE:?promote-image: SOURCE_IMAGE is required}
TAG=${RELEASE_TAG:?promote-image: RELEASE_TAG is required}
HUB=${DOCKERHUB_REPO:-dogkeeper886/ollama37}
MIRROR=${MIRROR_REPO:-}
PUSH_LATEST=${PUSH_LATEST:-true}

if ! docker image inspect "$SOURCE" >/dev/null 2>&1; then
  echo "promote-image: pulling $SOURCE"
  docker pull "$SOURCE"
fi

v=$(docker run --rm --entrypoint /usr/bin/ollama "$SOURCE" --version 2>&1 | grep -o '[0-9][0-9.]*' | tail -1 || true)
if [ -z "$v" ] || [ "$v" = "0.0.0" ]; then
  echo "promote-image: refusing to promote image with baked version '${v:-none}'" >&2
  exit 1
fi
echo "promote-image: verified $SOURCE (baked version $v)"

push_repo() {
  local repo=$1
  docker tag "$SOURCE" "$repo:$TAG"
  docker push "$repo:$TAG"
  if [ "$PUSH_LATEST" = "true" ]; then
    docker tag "$SOURCE" "$repo:latest"
    docker push "$repo:latest"
  fi
}

push_repo "$HUB"
[ -z "$MIRROR" ] || push_repo "$MIRROR"
echo "promote-image: promoted $TAG OK"
