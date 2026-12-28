#!/usr/bin/env bash
# Compile ollama37 inside ollama37-builder with a script-managed out-of-source
# build cache (#757). Shared by build-local.sh and cicd/scripts/build-image.sh.
#
# Usage:
#   OLLAMA_VERSION=<ver> cicd/scripts/compile-in-builder.sh [options]
#   cicd/scripts/compile-in-builder.sh --cache-list
#   cicd/scripts/compile-in-builder.sh --cache-rm <profile>
#   cicd/scripts/compile-in-builder.sh --cache-prune [--days N]
#
# Compile options:
#   --profile <name>     fleet (37;61;86) | release (37..86, default) | custom name
#   --cuda-archs <list>  explicit CMAKE_CUDA_ARCHITECTURES (required for custom profile)
#   --clean              wipe $CACHE_ROOT/<profile>/build before configuring
#   --jobs <N>           parallel compile jobs (default: OLLAMA37_BUILD_JOBS or nproc)
#
# Environment knobs:
#   OLLAMA37_ROOT        repo root (default: two levels above this script)
#   OLLAMA_VERSION       version baked into dist/bin/ollama (required to compile)
#   OLLAMA37_BUILDER     builder image (default: ${BUILDER:-ollama37-builder:latest})
#   OLLAMA37_BUILD_CACHE host cache root (default: ${XDG_CACHE_HOME:-$HOME/.cache}/ollama37-build)
#   OLLAMA37_BUILD_JOBS  parallel build jobs cap (default: nproc)
#   OLLAMA37_CUDA_ARCHS  optional CMAKE_CUDA_ARCHITECTURES override
set -euo pipefail

ROOT=${OLLAMA37_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
BUILDER=${OLLAMA37_BUILDER:-${BUILDER:-ollama37-builder:latest}}
CACHE_ROOT=${OLLAMA37_BUILD_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/ollama37-build}
BUILD_JOBS=${OLLAMA37_BUILD_JOBS:-${BUILD_JOBS:-$(nproc)}}

PROFILE="release"
CUDA_ARCHS="${OLLAMA37_CUDA_ARCHS:-}"
CLEAN=0
ACTION="compile"
RM_TARGET=""
PRUNE_DAYS=14

ARCHS_FLEET="37-real;61-real;86-real"
ARCHS_RELEASE="37-real;50-real;52-real;60-real;61-real;70-real;75-real;80-real;86-real"

usage() {
  sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
}

validate_profile() {
  local p=$1
  if [[ ! "$p" =~ ^[a-zA-Z0-9._-]+$ ]] || [[ "$p" == "." || "$p" == ".." ]] \
     || [[ "$p" == "go-build" || "$p" == "go-mod" || "$p" == "home" || "$p" == "xdg" ]]; then
    echo "compile-in-builder: invalid profile name '$p'" >&2
    exit 1
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --profile)
      PROFILE=${2:?--profile requires a value}; shift 2 ;;
    --cuda-archs)
      CUDA_ARCHS=${2:?--cuda-archs requires a value}; shift 2 ;;
    --clean)
      CLEAN=1; shift ;;
    --jobs|-j)
      BUILD_JOBS=${2:?--jobs requires a value}; shift 2 ;;
    --cache-list)
      ACTION="cache-list"; shift ;;
    --cache-rm)
      ACTION="cache-rm"; RM_TARGET=${2:?--cache-rm requires a profile name}; shift 2 ;;
    --cache-prune)
      ACTION="cache-prune"; shift ;;
    --days)
      PRUNE_DAYS=${2:?--days requires an integer}; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "compile-in-builder: unknown option '$1'" >&2
      usage >&2
      exit 1 ;;
  esac
done

cache_list() {
  echo "cache root: $CACHE_ROOT"
  if [ ! -d "$CACHE_ROOT" ]; then
    echo "  (empty — directory does not exist yet)"
    return 0
  fi
  printf "%-18s %10s  %-20s  %s\n" "ENTRY" "SIZE" "LAST_USED" "CUDA_ARCHS"
  local found=0 d name sz used archs
  for d in "$CACHE_ROOT"/*; do
    [ -d "$d" ] || continue
    name=$(basename "$d")
    [[ "$name" == "home" || "$name" == "xdg" ]] && continue
    found=1
    sz=$(du -sh "$d" 2>/dev/null | awk '{print $1}')
    if [ -f "$d/.last_used" ]; then
      used=$(date -r "$d/.last_used" '+%Y-%m-%d %H:%M')
    else
      used=$(date -r "$d" '+%Y-%m-%d %H:%M')
    fi
    if [ -f "$d/.stamp" ]; then
      archs=$(awk -F= '$1=="cuda_archs"{print $2}' "$d/.stamp")
    elif [[ "$name" == "go-build" || "$name" == "go-mod" ]]; then
      archs="(shared Go cache)"
    else
      archs="(no stamp)"
    fi
    printf "%-18s %10s  %-20s  %s\n" "$name" "$sz" "$used" "$archs"
  done
  [ "$found" -eq 1 ] || echo "  (empty)"
}

cache_rm() {
  validate_profile "$RM_TARGET"
  local target="$CACHE_ROOT/$RM_TARGET"
  if [ ! -d "$target" ]; then
    echo "compile-in-builder: profile '$RM_TARGET' not found under $CACHE_ROOT"
    return 0
  fi
  local sz
  sz=$(du -sh "$target" 2>/dev/null | awk '{print $1}')
  rm -rf "$target"
  echo "compile-in-builder: removed profile '$RM_TARGET' ($sz)"
}

cache_prune() {
  if [ ! -d "$CACHE_ROOT" ]; then
    echo "compile-in-builder: nothing to prune ($CACHE_ROOT does not exist)"
    return 0
  fi
  local removed=0 d name marker sz
  for d in "$CACHE_ROOT"/*; do
    [ -d "$d" ] || continue
    name=$(basename "$d")
    case "$name" in
      fleet|release|go-build|go-mod|home|xdg) continue ;;
    esac
    marker="$d/.last_used"
    [ -f "$marker" ] || marker="$d"
    if [ -n "$(find "$marker" -maxdepth 0 -mtime +"$PRUNE_DAYS" 2>/dev/null)" ]; then
      sz=$(du -sh "$d" 2>/dev/null | awk '{print $1}')
      rm -rf "$d"
      echo "compile-in-builder: pruned '$name' ($sz, older than ${PRUNE_DAYS}d)"
      removed=$((removed + 1))
    fi
  done
  echo "compile-in-builder: prune complete ($removed profile(s) removed; fleet, release, and Go caches retained)"
}

case "$ACTION" in
  cache-list)  cache_list;  exit 0 ;;
  cache-rm)    cache_rm;    exit 0 ;;
  cache-prune) cache_prune; exit 0 ;;
esac

validate_profile "$PROFILE"

if [ -z "$CUDA_ARCHS" ]; then
  case "$PROFILE" in
    fleet)   CUDA_ARCHS="$ARCHS_FLEET" ;;
    release) CUDA_ARCHS="$ARCHS_RELEASE" ;;
    *)
      echo "compile-in-builder: custom profile '$PROFILE' requires --cuda-archs (or OLLAMA37_CUDA_ARCHS)" >&2
      exit 1 ;;
  esac
fi

OLLAMA_VERSION=${OLLAMA_VERSION:?compile-in-builder: set OLLAMA_VERSION, e.g. OLLAMA_VERSION=2.4.0}
if [ "$OLLAMA_VERSION" = "0.0.0" ]; then
  echo "compile-in-builder: refusing to build with OLLAMA_VERSION=0.0.0" >&2
  exit 1
fi

BUILDER_ID=$(docker image inspect "$BUILDER" --format '{{.Id}}' 2>/dev/null || true)
if [ -z "$BUILDER_ID" ]; then
  echo "compile-in-builder: builder image '$BUILDER' not found" >&2
  exit 1
fi

list_repo_files() {
  if git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$ROOT" ls-files --cached --others --exclude-standard | LC_ALL=C sort
  else
    (cd "$ROOT" && find . -maxdepth 8 -type f \
      ! -path './.git/*' ! -path './build/*' ! -path './dist/*' ! -path './.cache/*' \
      | sed 's|^\./||' | LC_ALL=C sort)
  fi
}

compute_stamp() {
  local files cmake_files cmake_hash sources_hash
  files=$(list_repo_files)

  cmake_files=$(printf '%s\n' "$files" | grep -E '(^|/)CMakeLists\.txt$|^CMakePresets\.json$|\.cmake$' || true)
  if [ -n "$cmake_files" ]; then
    cmake_hash=$(
      cd "$ROOT"
      while IFS= read -r f; do
        [ -f "$f" ] && sha256sum "$f"
      done <<< "$cmake_files" | sha256sum | awk '{print $1}'
    )
  else
    cmake_hash="none"
  fi

  # Track the sorted C/C++/CUDA file list (add/delete/rename) so stale .o files never linger,
  # while edits inside existing .cu/.cuh/.cpp files keep the stamp intact for incremental CMake.
  sources_hash=$(
    printf '%s\n' "$files" \
      | grep -E '^(ml|llama)/.*\.(c|cc|cpp|cu)$' \
      | sha256sum | awk '{print $1}'
  )

  cat <<EOF
builder_id=${BUILDER_ID}
cuda_archs=${CUDA_ARCHS}
cmake_hash=${cmake_hash}
sources_hash=${sources_hash}
EOF
}

PROFILE_DIR="$CACHE_ROOT/$PROFILE"
STAMP_FILE="$PROFILE_DIR/.stamp"
BUILD_DIR="$PROFILE_DIR/build"
NEW_STAMP=$(compute_stamp)

mkdir -p "$PROFILE_DIR" "$CACHE_ROOT/go-build" "$CACHE_ROOT/go-mod" "$CACHE_ROOT/home" "$CACHE_ROOT/xdg"

CACHE_REASON=""
if [ "$CLEAN" -eq 1 ]; then
  CACHE_REASON="--clean requested"
elif [ ! -f "$STAMP_FILE" ] || [ ! -f "$BUILD_DIR/CMakeCache.txt" ]; then
  CACHE_REASON="cold profile (no valid stamp/CMakeCache)"
else
  OLD_STAMP=$(cat "$STAMP_FILE")
  if [ "$OLD_STAMP" != "$NEW_STAMP" ]; then
    diff_keys=$(comm -13 <(printf '%s\n' "$OLD_STAMP" | sort) <(printf '%s\n' "$NEW_STAMP" | sort) | awk -F= '{print $1}' | paste -sd, -)
    CACHE_REASON="stamp mismatch (${diff_keys:-changed})"
  fi
fi

if [ -n "$CACHE_REASON" ]; then
  echo "compile-in-builder: profile=${PROFILE} cache=MISS (${CACHE_REASON}); wiping ${BUILD_DIR}"
  rm -f "$STAMP_FILE"
  rm -rf "$BUILD_DIR"
  mkdir -p "$BUILD_DIR"
else
  echo "compile-in-builder: profile=${PROFILE} cache=HIT (${BUILD_DIR})"
fi

echo "compile-in-builder: version=${OLLAMA_VERSION} archs=${CUDA_ARCHS} jobs=${BUILD_JOBS}"

t0=$(date +%s)
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$ROOT:/src" \
  -v "$CACHE_ROOT:/cache" \
  -w /src \
  -e HOME=/cache/home \
  -e XDG_CACHE_HOME=/cache/xdg \
  -e GOCACHE=/cache/go-build \
  -e GOMODCACHE=/cache/go-mod \
  -e OLLAMA_VERSION="$OLLAMA_VERSION" \
  -e PROFILE="$PROFILE" \
  -e CUDA_ARCHS="$CUDA_ARCHS" \
  -e BUILD_JOBS="$BUILD_JOBS" \
  -e NEW_STAMP="$NEW_STAMP" \
  "$BUILDER" bash -c '
    set -euo pipefail
    export LD_LIBRARY_PATH=/usr/local/lib:/usr/local/lib64:/usr/lib64:${LD_LIBRARY_PATH:-}
    export CC=/usr/local/bin/gcc CXX=/usr/local/bin/g++

    bdir="/cache/${PROFILE}/build"
    cmake --preset "CUDA 11 K80" \
      -S /src -B "$bdir" \
      -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
      -DCMAKE_INSTALL_PREFIX=/src/dist

    # Record stamp once CMake configuration is clean so an interrupted compile can resume.
    printf "%s\n" "$NEW_STAMP" > "/cache/${PROFILE}/.stamp"

    cmake --build "$bdir" -j"$BUILD_JOBS"

    rm -rf /src/dist/bin /src/dist/lib
    cmake --install "$bdir" --component CPU --strip --prefix /src/dist
    cmake --install "$bdir" --component CUDA --strip --prefix /src/dist

    mkdir -p /src/dist/bin /src/dist/lib/gcc10
    cp -a /usr/local/lib64/libstdc++.so* /usr/local/lib64/libgcc_s.so* /src/dist/lib/gcc10/

    go build -ldflags "-X github.com/ollama/ollama/version.Version=${OLLAMA_VERSION}" -o /src/dist/bin/ollama .
  '

touch "$PROFILE_DIR/.last_used"
elapsed=$(( $(date +%s) - t0 ))
echo "compile-in-builder: done in ${elapsed}s (dist/ updated)"
