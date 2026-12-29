#!/usr/bin/env bash
# Compile ollama37 inside ollama37-builder with a script-managed out-of-source
# build cache and optional local + HTTP remote ccache (#757, #759).
# Auto-detects both `main` (root CMakePresets.json) and `ref/upstream-k80`
# (`llama/server/CMakePresets.json`) layouts, storing each in its own cache
# namespace so switching branches never collides.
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
#   --clean              wipe $CACHE_ROOT/<profile-key>/build before configuring
#   --jobs <N>           parallel compile jobs (default: OLLAMA37_BUILD_JOBS or nproc)
#
# Environment knobs:
#   OLLAMA37_ROOT            repo root (default: two levels above this script)
#   OLLAMA_VERSION           version baked into dist/bin/ollama (required to compile)
#   OLLAMA37_BUILDER         builder image (default: ${BUILDER:-ollama37-builder:latest})
#   OLLAMA37_BUILD_CACHE     host cache root (default: ${XDG_CACHE_HOME:-$HOME/.cache}/ollama37-build)
#   OLLAMA37_BUILD_JOBS      parallel build jobs cap (default: nproc)
#   OLLAMA37_CUDA_ARCHS      optional CMAKE_CUDA_ARCHITECTURES override
#   OLLAMA37_CCACHE_REMOTE   optional HTTP remote ccache URL (e.g. http://192.168.1.7:8080;
#                            auto-appends |layout=bazel|connect-timeout=1500|keep-alive=true
#                            when no '|' options are present; non-fatal fallback if offline)
#   OLLAMA37_CCACHE_MAXSIZE  local ccache cap (default: 10G)
#   OLLAMA37_NO_CCACHE       1 = disable ccache even when installed in builder
set -euo pipefail

ROOT=${OLLAMA37_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
BUILDER=${OLLAMA37_BUILDER:-${BUILDER:-ollama37-builder:latest}}
CACHE_ROOT=${OLLAMA37_BUILD_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/ollama37-build}
BUILD_JOBS=${OLLAMA37_BUILD_JOBS:-${BUILD_JOBS:-$(nproc)}}
CCACHE_REMOTE=${OLLAMA37_CCACHE_REMOTE:-}
CCACHE_MAXSIZE=${OLLAMA37_CCACHE_MAXSIZE:-10G}
NO_CCACHE=${OLLAMA37_NO_CCACHE:-0}

PROFILE="release"
CUDA_ARCHS="${OLLAMA37_CUDA_ARCHS:-}"
CLEAN=0
ACTION="compile"
RM_TARGET=""
PRUNE_DAYS=14

ARCHS_FLEET="37-real;61-real;86-real"
ARCHS_RELEASE="37-real;50-real;52-real;60-real;61-real;70-real;75-real;80-real;86-real"

usage() {
  sed -n '2,31p' "$0" | sed 's/^# \{0,1\}//'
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
  printf "%-22s %10s  %-20s  %s\n" "ENTRY" "SIZE" "LAST_USED" "CUDA_ARCHS"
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
    elif [ "$name" = "ccache" ]; then
      archs="(shared ccache, cap ${CCACHE_MAXSIZE})"
    else
      archs="(no stamp)"
    fi
    printf "%-22s %10s  %-20s  %s\n" "$name" "$sz" "$used" "$archs"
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
  echo "compile-in-builder: removed cache entry '$RM_TARGET' ($sz)"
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
      fleet|release|upstream-fleet|upstream-release|ccache|go-build|go-mod|home|xdg) continue ;;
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
  echo "compile-in-builder: prune complete ($removed profile(s) removed; fleet, release, upstream-*, ccache, and Go caches retained)"
}

case "$ACTION" in
  cache-list)  cache_list;  exit 0 ;;
  cache-rm)    cache_rm;    exit 0 ;;
  cache-prune) cache_prune; exit 0 ;;
esac

validate_profile "$PROFILE"
if [ "$PROFILE" = "ccache" ]; then
  echo "compile-in-builder: 'ccache' is reserved for the shared ccache store" >&2
  exit 1
fi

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

# Auto-detect repo build layout (#759):
#   upstream = ref/upstream-k80 (llama/server/CMakePresets.json, cpu + llama_cuda_v11_linux)
#   main     = ollama37 main (root CMakePresets.json, CUDA 11 K80)
if [ -f "$ROOT/llama/server/CMakePresets.json" ]; then
  LAYOUT="upstream"
  PROFILE_KEY="upstream-${PROFILE}"
else
  LAYOUT="main"
  PROFILE_KEY="${PROFILE}"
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

hash_file_contents() {
  local file_list=$1
  if [ -z "$file_list" ]; then
    echo "none"
    return
  fi
  (
    cd "$ROOT"
    while IFS= read -r f; do
      [ -f "$f" ] && sha256sum "$f"
    done <<< "$file_list" | sha256sum | awk '{print $1}'
  )
}

compute_stamp() {
  local files
  files=$(list_repo_files)

  if [ "$LAYOUT" = "upstream" ]; then
    local cmake_files patch_files cmake_hash patches_hash
    cmake_files=$(printf '%s\n' "$files" | grep -E '^llama/server/(CMakePresets\.json|CMakeLists\.txt)$|^LLAMA_CPP_VERSION$|^cmake/.*\.cmake$|^llama/compat[^/]*/.*\.cmake$' || true)
    patch_files=$(printf '%s\n' "$files" | grep -E '^llama/compat(-k80)?/.*' || true)
    cmake_hash=$(hash_file_contents "$cmake_files")
    patches_hash=$(hash_file_contents "$patch_files")
    cat <<EOF
layout=upstream
builder_id=${BUILDER_ID}
cuda_archs=${CUDA_ARCHS}
cmake_hash=${cmake_hash}
patches_hash=${patches_hash}
EOF
  else
    local cmake_files cmake_hash sources_hash
    cmake_files=$(printf '%s\n' "$files" | grep -E '(^|/)CMakeLists\.txt$|^CMakePresets\.json$|\.cmake$' || true)
    cmake_hash=$(hash_file_contents "$cmake_files")
    # Track sorted C/C++/CUDA file paths (add/delete/rename) so stale .o files never linger,
    # while edits inside existing .cu/.cuh/.cpp files keep the stamp intact for incremental CMake.
    sources_hash=$(
      printf '%s\n' "$files" \
        | grep -E '^(ml|llama)/.*\.(c|cc|cpp|cu)$' \
        | sha256sum | awk '{print $1}'
    )
    cat <<EOF
layout=main
builder_id=${BUILDER_ID}
cuda_archs=${CUDA_ARCHS}
cmake_hash=${cmake_hash}
sources_hash=${sources_hash}
EOF
  fi
}

PROFILE_DIR="$CACHE_ROOT/$PROFILE_KEY"
STAMP_FILE="$PROFILE_DIR/.stamp"
BUILD_DIR="$PROFILE_DIR/build"
NEW_STAMP=$(compute_stamp)

mkdir -p "$PROFILE_DIR" "$CACHE_ROOT/ccache" "$CACHE_ROOT/go-build" "$CACHE_ROOT/go-mod" "$CACHE_ROOT/home" "$CACHE_ROOT/xdg"

cache_ready=0
if [ "$LAYOUT" = "upstream" ]; then
  [ -f "$BUILD_DIR/cpu/CMakeCache.txt" ] && [ -f "$BUILD_DIR/cuda_v11/CMakeCache.txt" ] && cache_ready=1
else
  [ -f "$BUILD_DIR/CMakeCache.txt" ] && cache_ready=1
fi

CACHE_REASON=""
if [ "$CLEAN" -eq 1 ]; then
  CACHE_REASON="--clean requested"
elif [ ! -f "$STAMP_FILE" ] || [ "$cache_ready" -eq 0 ]; then
  CACHE_REASON="cold profile (no valid stamp/CMakeCache)"
else
  OLD_STAMP=$(cat "$STAMP_FILE")
  if [ "$OLD_STAMP" != "$NEW_STAMP" ]; then
    diff_keys=$(comm -13 <(printf '%s\n' "$OLD_STAMP" | sort) <(printf '%s\n' "$NEW_STAMP" | sort) | awk -F= '{print $1}' | paste -sd, -)
    CACHE_REASON="stamp mismatch (${diff_keys:-changed})"
  fi
fi

CACHE_HIT=0
if [ -n "$CACHE_REASON" ]; then
  echo "compile-in-builder: layout=${LAYOUT} profile=${PROFILE_KEY} cache=MISS (${CACHE_REASON}); wiping ${BUILD_DIR}"
  rm -f "$STAMP_FILE"
  rm -rf "$BUILD_DIR"
  mkdir -p "$BUILD_DIR"
else
  CACHE_HIT=1
  echo "compile-in-builder: layout=${LAYOUT} profile=${PROFILE_KEY} cache=HIT (${BUILD_DIR})"
fi

CCACHE_REMOTE_SPEC=""
if [ -n "$CCACHE_REMOTE" ]; then
  if [[ "$CCACHE_REMOTE" == *"|"* ]]; then
    CCACHE_REMOTE_SPEC="$CCACHE_REMOTE"
  else
    CCACHE_REMOTE_SPEC="${CCACHE_REMOTE%/}|layout=bazel|connect-timeout=1500|keep-alive=true"
  fi
fi

echo "compile-in-builder: version=${OLLAMA_VERSION} archs=${CUDA_ARCHS} jobs=${BUILD_JOBS}${CCACHE_REMOTE_SPEC:+ ccache_remote=${CCACHE_REMOTE}}"

t0=$(date +%s)
docker run --rm \
  --network=host \
  --user "$(id -u):$(id -g)" \
  -v "$ROOT:/src" \
  -v "$CACHE_ROOT:/cache" \
  -w /src \
  -e HOME=/cache/home \
  -e XDG_CACHE_HOME=/cache/xdg \
  -e GOCACHE=/cache/go-build \
  -e GOMODCACHE=/cache/go-mod \
  -e OLLAMA_VERSION="$OLLAMA_VERSION" \
  -e LAYOUT="$LAYOUT" \
  -e CACHE_HIT="$CACHE_HIT" \
  -e PROFILE_KEY="$PROFILE_KEY" \
  -e CUDA_ARCHS="$CUDA_ARCHS" \
  -e BUILD_JOBS="$BUILD_JOBS" \
  -e NEW_STAMP="$NEW_STAMP" \
  -e NO_CCACHE="$NO_CCACHE" \
  -e CCACHE_MAXSIZE="$CCACHE_MAXSIZE" \
  -e CCACHE_REMOTE_SPEC="$CCACHE_REMOTE_SPEC" \
  "$BUILDER" bash -c '
    set -euo pipefail
    export LD_LIBRARY_PATH=/usr/local/lib:/usr/local/lib64:/usr/lib64:${LD_LIBRARY_PATH:-}
    export CC=/usr/local/bin/gcc CXX=/usr/local/bin/g++

    cmake_ccache_args=()
    use_ccache=0
    if [ "${NO_CCACHE}" != "1" ] && command -v ccache >/dev/null 2>&1; then
      use_ccache=1
      export CCACHE_DIR=/cache/ccache
      export CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-10G}"
      export CCACHE_BASEDIR=/src
      export CCACHE_NOHASHDIR=true
      export CCACHE_SLOPPINESS=include_file_ctime,include_file_mtime
      if [ -n "${CCACHE_REMOTE_SPEC:-}" ]; then
        export CCACHE_REMOTE_STORAGE="$CCACHE_REMOTE_SPEC"
      fi
      ccache -z >/dev/null 2>&1 || true
      cmake_ccache_args=(
        -DCMAKE_C_COMPILER_LAUNCHER=ccache
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
        -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
      )
      echo "compile-in-builder: ccache enabled ($(ccache --version | head -1), dir=/cache/ccache, max=${CCACHE_MAXSIZE}${CCACHE_REMOTE_SPEC:+, remote=${CCACHE_REMOTE_SPEC}})"
    fi

    bdir="/cache/${PROFILE_KEY}/build"

    if [ "$LAYOUT" = "upstream" ]; then
      # Upstream Ollama (ref/upstream-k80): two CMake builds under llama/server/
      # merge into dist/lib/ollama/ and dist/lib/ollama/cuda_v11/.
      # On cache=HIT, stamp already verified CMakePresets, LLAMA_CPP_VERSION, and
      # all compat patches are unchanged; skip reconfigure so FetchContent does not
      # hit the network or re-run apply-git-patches.cmake on overlapping K80 patches.
      if [ "$CACHE_HIT" -ne 1 ]; then
        cmake -S /src/llama/server -B "$bdir/cpu" --preset cpu \
          -DCMAKE_INSTALL_PREFIX=/src/dist \
          "${cmake_ccache_args[@]}"
        cmake -S /src/llama/server -B "$bdir/cuda_v11" --preset llama_cuda_v11_linux \
          -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
          -DCMAKE_INSTALL_PREFIX=/src/dist \
          "${cmake_ccache_args[@]}"

        # Record stamp once both configures succeed so an interrupted compile can resume.
        printf "%s\n" "$NEW_STAMP" > "/cache/${PROFILE_KEY}/.stamp"
      fi

      cmake --build "$bdir/cpu" --target llama-server --target llama-quantize -j"$BUILD_JOBS"
      cmake --build "$bdir/cuda_v11" --target ggml-cuda -j"$BUILD_JOBS"

      rm -rf /src/dist/bin /src/dist/lib
      cmake --install "$bdir/cpu" --component llama-server --strip --prefix /src/dist
      for lib in /usr/local/lib64/libgomp.so* /usr/lib64/libgomp.so*; do
        [ -e "$lib" ] && cp -a "$lib" /src/dist/lib/ollama/ || true
      done
      cmake --install "$bdir/cuda_v11" --component llama-server --strip --prefix /src/dist
    else
      # ollama37 main: single root CMake build ("CUDA 11 K80" preset).
      cmake --preset "CUDA 11 K80" \
        -S /src -B "$bdir" \
        -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
        -DCMAKE_INSTALL_PREFIX=/src/dist \
        "${cmake_ccache_args[@]}"

      printf "%s\n" "$NEW_STAMP" > "/cache/${PROFILE_KEY}/.stamp"

      cmake --build "$bdir" -j"$BUILD_JOBS"

      rm -rf /src/dist/bin /src/dist/lib
      cmake --install "$bdir" --component CPU --strip --prefix /src/dist
      cmake --install "$bdir" --component CUDA --strip --prefix /src/dist
    fi

    mkdir -p /src/dist/bin /src/dist/lib/gcc10
    cp -a /usr/local/lib64/libstdc++.so* /usr/local/lib64/libgcc_s.so* /src/dist/lib/gcc10/

    go build -ldflags "-X github.com/ollama/ollama/version.Version=${OLLAMA_VERSION}" -o /src/dist/bin/ollama .

    if [ "$use_ccache" -eq 1 ]; then
      echo "compile-in-builder: ccache summary:"
      ccache -s | grep -E "Hits:|Misses:|Remote|Local storage|Primary storage|Cacheable" || ccache -s
    fi
  '

touch "$PROFILE_DIR/.last_used"
elapsed=$(( $(date +%s) - t0 ))
echo "compile-in-builder: done in ${elapsed}s (dist/ updated)"
