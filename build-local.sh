#!/usr/bin/env bash
# Usage: OLLAMA_VERSION=<version> ./build-local.sh [--clean]
#   --clean  delete build/ first: CMake reconfigures and every CUDA kernel recompiles.
#            Absent: reuse build/; only changed sources recompile.
# Build layout: upstream uses llama/server as the CMake source root. Two builds
# merge into one payload (as in the upstream root Dockerfile):
#   cpu preset -> llama-server binary + core libs in dist/lib/ollama/
#   llama_cuda_v11_linux preset -> gpu backend in dist/lib/ollama/cuda_v11/
# The Go module at workspace root produces the ollama binary via `go build .`.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
# The version baked into the binary: any version string, e.g. 2.3.2. Required.
OLLAMA_VERSION=${OLLAMA_VERSION:?set OLLAMA_VERSION, e.g. OLLAMA_VERSION=2.3.2}
# Image with CUDA 11.4, GCC 10, CMake 4, Go: any tag built from docker/builder/Dockerfile.
BUILDER=${BUILDER:-ollama37-builder:latest}

if pgrep -f "^$ROOT/dist/bin/ollama" >/dev/null; then
  echo "build-local: $ROOT/dist/bin/ollama is running; stop it first (systemctl --user stop ollama)" >&2
  exit 1
fi
[ "${1:-}" = "--clean" ] && rm -rf "$ROOT/build/llama-server-cpu" "$ROOT/build/llama-server-cuda_v11"

docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$ROOT:$ROOT" -w "$ROOT" \
  -e HOME="$ROOT/.cache/home" \
  -e GOCACHE="$ROOT/.cache/go-build" \
  -e GOMODCACHE="$ROOT/.cache/go-mod" \
  -e OLLAMA_VERSION="$OLLAMA_VERSION" \
  -e CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-}" \
  "$BUILDER" bash -c '
    set -euo pipefail
    mkdir -p "$HOME"
    export LD_LIBRARY_PATH=/usr/local/lib:/usr/local/lib64:/usr/lib64:${LD_LIBRARY_PATH:-}
    export CC=/usr/local/bin/gcc CXX=/usr/local/bin/g++
    # Server build presets live in llama/server/CMakePresets.json.
    # cpu preset installs the llama-server binary + core libs (OLLAMA_RUNNER_DIR="").
    cmake -S llama/server --preset cpu
    cmake --build build/llama-server-cpu --target llama-server --target llama-quantize -j"$(nproc)"
    cmake --install build/llama-server-cpu --component llama-server --strip
    for lib in /usr/local/lib64/libgomp.so* /usr/lib64/libgomp.so*; do
      [ -e "$lib" ] && cp -a "$lib" dist/lib/ollama/ || true
    done
    # llama_cuda_v11_linux compiles native sm_37 code for Tesla K80 (CUDA 11.4).
    # Optional CUDA_ARCHITECTURES (e.g. "37-real") narrows dev builds; unset keeps the preset sweep.
    cuda_arch_arg=()
    if [ -n "${CUDA_ARCHITECTURES:-}" ]; then
      cuda_arch_arg=(-DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}")
    fi
    cmake -S llama/server --preset llama_cuda_v11_linux "${cuda_arch_arg[@]}"
    cmake --build build/llama-server-cuda_v11 --target ggml-cuda -j"$(nproc)"
    cmake --install build/llama-server-cuda_v11 --component llama-server --strip
    mkdir -p dist/bin
    go build -ldflags "-X github.com/ollama/ollama/version.Version=${OLLAMA_VERSION}" -o dist/bin/ollama .
  '

"$ROOT/dist/bin/ollama" --version 2>&1 | tail -1
