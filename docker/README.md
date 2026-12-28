# Ollama37 Docker build

This page covers building, configuring and repairing the images. To run the published image,
start with the [Quick Start](../README.md#quick-start).

## What gets built

| Image | Dockerfile | Size | Holds |
|---|---|---|---|
| `ollama37-builder` | [`builder/Dockerfile`](builder/Dockerfile) | ~19 GB | Rocky Linux 8, the CUDA 11.4 toolkit, GCC 10 and CMake 4 built from source, Go 1.25.3. Never shipped |
| `ollama37` | [`runtime/Dockerfile`](runtime/Dockerfile) | ~1.3 GB | `/usr/bin/ollama`, the GGML and CUDA libraries in `/usr/lib/ollama`, the GCC 10 runtime libraries. No compilers |

The builder image compiles the runtime image's code with the `CUDA 11 K80` preset (native
CUBIN for `sm_37` to `sm_86`), and the runtime image keeps only the artifacts, on a slim
Rocky Linux 8 base. Both images rely on the host's driver, which the NVIDIA Container
Runtime mounts at run time. Only the Tesla K80 is tested.

`runtime/Dockerfile` clones the source from GitHub. `runtime/Dockerfile.local` compiles and
packages from local source inside Docker. `runtime/Dockerfile.package` is a thin ~10s
packager used by CI (`cicd/scripts/build-image.sh`) over `dist/` compiled by
`cicd/scripts/compile-in-builder.sh` (#757).

## Prerequisites

- NVIDIA driver 470 on the host for a K80: it's the last branch that supports the K80. Other
  cards need 470 or newer.
- Docker, Docker Compose and the NVIDIA Container Runtime:
  ```bash
  docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi
  ```

## Build

Run the commands below from this folder. The first build builds GCC 10 and CMake 4 from source
too, which takes far longer than the rest. After that a runtime build takes about 25 minutes on
the K80 host.

| Command | What it does |
|---|---|
| `make build` | builder image, then runtime image from GitHub |
| `make build-builder` | the builder image only |
| `make build-runtime` | runtime image from GitHub, with cache |
| `make build-runtime-no-cache` | runtime image from GitHub, fresh clone |
| `make build-runtime-local` | runtime image from this host's source, with cache |
| `make build-runtime-local-no-cache` | the same without cache |
| `make clean` | remove the images |
| `make help` | list the targets |

`OLLAMA_VERSION` sets the version in the binary. It comes from the environment, or from a
`.env` file in this folder (copy [`.env.example`](.env.example)), and is 0.0.0 otherwise.

The build skill covers a build on the host, without Docker:
[`.agents/skills/build-ollama37`](../.agents/skills/build-ollama37/SKILL.md).

## Run

```bash
docker volume create ollama-data     # once: the compose file expects it to exist
docker compose up -d
docker compose logs -f
docker compose down
```

- [`docker-compose.yml`](docker-compose.yml) runs the published image,
  `dogkeeper886/ollama37:latest`. To run an image you built with `make build`
  (`ollama37:latest`), change its `image:` line, or run it by hand:
  ```bash
  docker run -d --name ollama37 --runtime=nvidia --gpus all \
    -p 11434:11434 -v ollama-data:/root/.ollama ollama37:latest
  ```
- `docker compose down -v` leaves `ollama-data` in place, because the compose file marks it
  external.
- [`docker-compose.ci.yml`](docker-compose.ci.yml) applies to CI only: it serves models from the
  CI host's store.

Then pull and run a model:

```bash
docker exec ollama37 ollama pull gemma3:4b
docker exec ollama37 ollama run gemma3:4b "Hello"
```

## Settings

Set these under `environment:` in the compose file, or with `-e` on `docker run`.

| Variable | Default | What it does |
|---|---|---|
| `OLLAMA_HOST` | `0.0.0.0:11434` | Address the server listens on |
| `OLLAMA_NUM_PARALLEL` | 1 | Requests answered at once per model. Each needs its own cache |
| `OLLAMA_DEBUG` | unset | `1` for verbose logs |
| `OLLAMA_FLASH_ATTENTION` | unset | `1` turns flash attention on where the GPU supports it. The K80 keeps it off |
| `OLLAMA_KV_CACHE_TYPE` | `f16` | `q8_0` needs flash attention |
| `OLLAMA_GRAPH_SAFETY_MULTIPLIER` | unset (2.5) | Margin for the compute buffer. It keeps large models on the K80's small dies instead of the CPU |
| `GGML_CUDA_DEBUG` | unset | `1` for CUDA and cuBLAS debug logs |
| `GGML_CUDA_LAUNCH_COUNT` | unset | A file path makes the server write there how many GPU launches it has dispatched, for CI's launch check (#660) |
| `NVIDIA_VISIBLE_DEVICES` | `all` | Which GPUs the container sees |

Models live in `/root/.ollama`, which the `ollama-data` volume keeps.

To use some GPUs only:

```bash
docker run --gpus '"device=0"' ...        # one
docker run --gpus '"device=0,1"' ...      # two
```

A Tesla K80 board holds two GPUs of 12 GB each. Size a model to fit one or more of them: the
[README](../README.md#tested-models) has a table.

## Troubleshooting

### Ollama reports 0 GPUs, but `nvidia-smi` works

CUDA needs the UVM device files for memory and kernels, and `nvidia-smi` works without them.
The host lacks them. Run this on the **host** (and add `/dev/nvidia-uvm` + `/dev/nvidia-uvm-tools` under `devices:` in `docker-compose.yml` if your Docker/NVIDIA toolkit still hides them from CUDA, #459):

```bash
nvidia-modprobe -u -c=0
docker compose restart
```

Check that the files exist, and what the server found:

```bash
ls -l /dev/nvidia-uvm*
docker compose logs | grep "inference compute"
```

The second command prints one line per GPU, with `library=CUDA` and `description="Tesla K80"`.

### No GPU in the container at all

```bash
docker exec ollama37 nvidia-smi
docker info | grep -i runtime
```

### A model fails to load

```bash
docker run --rm --runtime=nvidia --gpus all -e OLLAMA_DEBUG=1 -e GGML_CUDA_DEBUG=1 \
  -p 11434:11434 -v ollama-data:/root/.ollama ollama37:latest
```

### A library is missing from the image

The driver supplies `libcuda.so.1`, so it shows as missing without `--gpus`.

```bash
docker run --rm --runtime=nvidia --gpus all --entrypoint bash ollama37:latest -c \
  'for f in /usr/lib/ollama/*.so; do ldd "$f" 2>&1 | grep "not found" && echo "$f"; done'
```

### The build runs out of memory

Change `-j$(nproc)` to `-j2` on the `cmake --build` line of `runtime/Dockerfile`.

### Port 11434 is in use

```bash
sudo lsof -i :11434
```

Change the host port in `docker-compose.yml`: `"11435:11434"`.
