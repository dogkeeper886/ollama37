#!/usr/bin/env bash
# Check the builder toolchain, optionally compile in ollama37-builder with the
# script-managed out-of-source cache (#757), package the slim runtime image
# (Dockerfile.package), and retag/push it as the image compose runs (#542, #743).
#
# Setup, not a test: it leaves a usable image or fails the job.
#
# Usage: build-image.sh [--build]
#   --build   compile via cicd/scripts/compile-in-builder.sh, package dist/ with
#             docker/runtime/Dockerfile.package (~10s), retag ollama37:latest as
#             dogkeeper886/ollama37:latest, and optionally push CANDIDATE_IMAGE.
#             Without --build, only checks the toolchain and existing image.
#
# Knobs:
#   OLLAMA_VERSION          required with --build; baked into the binary (refuses 0.0.0).
#   OLLAMA37_BUILD_PROFILE  fleet (37;61;86, default) | release (37..86) (#757).
#   OLLAMA37_BUILD_CLEAN    1 = wipe profile build dir before compiling (release.yml).
#   OLLAMA37_BUILD_CACHE    host cache root passed to compile-in-builder.sh.
#   OLLAMA37_BUILD_JOBS     parallel compile jobs cap passed to compile-in-builder.sh.
#   CANDIDATE_IMAGE         optional registry tag to push after verify (#743).
#   OLLAMA37_ROOT           repo root holding docker/ (default: two levels above).
set -uo pipefail

ROOT=${OLLAMA37_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
BUILDER=${OLLAMA37_BUILDER:-${BUILDER:-ollama37-builder:latest}}
PROFILE=${OLLAMA37_BUILD_PROFILE:-fleet}
CLEAN=${OLLAMA37_BUILD_CLEAN:-0}
failed=0
ok()   { printf '  ok    %s\n' "$*"; }
fail() { printf '  FAIL  %s\n' "$*"; failed=1; }
in_builder() { docker run --rm "$BUILDER" "$@" 2>&1; }

echo "builder image"
docker image inspect "$BUILDER" >/dev/null 2>&1 && ok "$BUILDER exists" || fail "$BUILDER missing"
v=$(in_builder nvcc --version | grep -o 'release [0-9.]*'); [[ "$v" == "release 11.4" ]] && ok "CUDA $v" || fail "CUDA: '${v:-none}', want release 11.4"
v=$(in_builder gcc --version | head -1);                    [[ "$v" =~ \ 10\. ]] && ok "$v" || fail "GCC: '${v:-none}', want 10.x"
v=$(in_builder go version);                                 [[ "$v" =~ go1\.2[0-9] ]] && ok "$v" || fail "Go: '${v:-none}', want 1.20+"
v=$(in_builder ccache --version 2>/dev/null | head -1 || true); [[ "$v" == ccache* ]] && ok "$v" || printf '  info  ccache not installed in %s (local CMake cache still active)\n' "$BUILDER"

if [ "${1:-}" = "--build" ]; then
  [ -n "${OLLAMA_VERSION:-}" ] || { echo "build-image: OLLAMA_VERSION is unset; refusing to build a 0.0.0 image" >&2; exit 1; }
  echo "runtime image (building ${OLLAMA_VERSION}, profile=${PROFILE}, clean=${CLEAN})"
  old=$(docker image inspect ollama37:latest --format '{{.Id}}' 2>/dev/null || true)

  compile_args=(--profile "$PROFILE")
  [ "$CLEAN" = "1" ] && compile_args+=(--clean)

  if OLLAMA37_ROOT="$ROOT" OLLAMA_VERSION="$OLLAMA_VERSION" OLLAMA37_BUILDER="$BUILDER" \
      "$ROOT/cicd/scripts/compile-in-builder.sh" "${compile_args[@]}"; then
    ok "compiled dist/ in $BUILDER (profile=$PROFILE)"
  else
    fail "compile-in-builder.sh failed"
  fi

  if [ "$failed" -eq 0 ]; then
    log=$(mktemp)
    if docker build -f "$ROOT/docker/runtime/Dockerfile.package" -t ollama37:latest "$ROOT/dist" >"$log" 2>&1; then
      ok "packaged slim runtime image from dist/"
    else
      fail "docker package build failed; last lines:"; tail -20 "$log" | sed 's/^/        /'
    fi
    rm -f "$log"
  fi
else
  echo "runtime image"
fi

docker image inspect ollama37:latest >/dev/null 2>&1 && ok "ollama37:latest exists" || fail "ollama37:latest missing"
bytes=$(docker image inspect ollama37:latest --format '{{.Size}}' 2>/dev/null || echo 0)
gb=$(awk -v b="$bytes" 'BEGIN { printf "%.2f", b / 1073741824 }')
awk -v g="$gb" 'BEGIN { exit !(g >= 0.5 && g <= 3.0) }' && ok "$gb GB, without the build toolchain" || fail "$gb GB, want 0.5-3.0 GB (the toolchain must not ship)"
v=$(docker run --rm --entrypoint /usr/bin/ollama ollama37:latest --version 2>&1 | grep -o '[0-9][0-9.]*' | tail -1)
[ -n "$v" ] && [ "$v" != "0.0.0" ] && ok "baked version $v" || fail "baked version '${v:-none}'; a 0.0.0 image gets 412 on gated pulls"

if [ "${1:-}" = "--build" ] && [ "$failed" -eq 0 ]; then
  docker tag ollama37:latest dogkeeper886/ollama37:latest \
    && ok "retagged $(docker image inspect dogkeeper886/ollama37:latest --format '{{.Id}}' | cut -c1-19) as dogkeeper886/ollama37:latest" \
    || fail "retag"
  if [ -n "${CANDIDATE_IMAGE:-}" ]; then
    if docker tag ollama37:latest "$CANDIDATE_IMAGE" && docker push "$CANDIDATE_IMAGE"; then
      digest=$(docker image inspect "$CANDIDATE_IMAGE" --format '{{index .RepoDigests 0}}' 2>/dev/null || true)
      ok "pushed candidate $CANDIDATE_IMAGE${digest:+ ($digest)}"
      if [ -n "${GITHUB_OUTPUT:-}" ]; then
        echo "candidate_image=$CANDIDATE_IMAGE" >> "$GITHUB_OUTPUT"
        [ -z "$digest" ] || echo "candidate_digest=$digest" >> "$GITHUB_OUTPUT"
      fi
    else
      fail "push candidate $CANDIDATE_IMAGE"
    fi
  fi
  # Remove only the image this build left with no tag: the judge's image has no tag either
  # (pinned by digest), and rmi without -f refuses an image a container still uses.
  if [ -n "$old" ] && [ "$(docker image inspect "$old" --format '{{len .RepoTags}}' 2>/dev/null)" = 0 ]; then
    docker rmi "$old" >/dev/null 2>&1 && printf '  info  removed the replaced image %s\n' "${old:0:19}" \
      || printf '  info  kept the replaced image %s: a container uses it\n' "${old:0:19}"
  fi
fi

[ "$failed" -eq 0 ] && { echo "image OK"; exit 0; }
echo "build-image: checks failed" >&2
exit 1
