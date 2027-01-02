# Ollama37

**Run modern LLMs on the NVIDIA Tesla K80.** Ollama37 is a fork of [Ollama](https://github.com/ollama/ollama) that restores CUDA compute capability 3.7, so a 2014-era K80 can serve today's models — Gemma, Qwen, DeepSeek, and more — long after upstream dropped Kepler support.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Docker image](https://img.shields.io/docker/v/dogkeeper886/ollama37?label=docker%20hub&sort=semver)](https://hub.docker.com/r/dogkeeper886/ollama37)
[![Docker pulls](https://img.shields.io/docker/pulls/dogkeeper886/ollama37.svg)](https://hub.docker.com/r/dogkeeper886/ollama37)

![Ollama37 brings modern LLMs to the Tesla K80](docs/images/readme/concept.png)

> [!IMPORTANT]
> **The Tesla K80 (compute capability 3.7) is the only tested target** — the hardware this
> project is built and tuned for. The published image now also compiles native CUBIN
> for the whole 470-era datacenter range (`sm_37`–`sm_86`, Kepler through Ampere), so a
> P100, V100, T4, A100 and similar cards *should* load it — but those are **not yet
> hardware-validated, so treat them as experimental**. Cards outside that range (Ada,
> Hopper) need a self-build — see [Building for other GPUs](#building-for-other-gpus).

## Contents

- [Why Ollama37](#why-ollama37)
- [Features](#features)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Tested Models](#tested-models)
- [How It's Built](#how-its-built)
- [Building for other GPUs](#building-for-other-gpus)
- [Troubleshooting](#troubleshooting)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## Why Ollama37

The Tesla K80 is a 24 GB (2×12 GB) datacenter GPU you can buy used for very little, but
modern Ollama won't run on it: CUDA 12, recent drivers, and upstream's prebuilt binaries
all dropped Kepler (`sm_37`). Ollama37 keeps that hardware useful by pinning the exact
toolchain the K80 still needs and shipping a ready-to-run image. Doing this by hand also
teaches the parts that "just works" hides — compiling CUDA kernels, matching GCC to CUDA,
and wrangling end-of-life drivers.

## Features

- **Tesla K80 support** — full CUDA compute capability 3.7 (`sm_37`), the tested target.
- **Broader datacenter range (experimental)** — the image also compiles native CUBIN for
  `sm_50`–`sm_86` (Maxwell through Ampere: P100, V100, T4, A100, …), so they can load it,
  though only the K80 is hardware-validated.
- **Fast cold start** — compiled to native CUBIN, so there's no multi-minute PTX JIT on
  container start (a PTX build re-JITs for ~3–4 min on every restart).
- **Qwen3.5 DeltaNet** — first Ollama fork to support the DeltaNet recurrent architecture.
- **Tool calling** — verified via the API.

## Requirements

- A **Tesla K80** (the tested target), or another NVIDIA datacenter card in the
  `sm_37`–`sm_86` range (Maxwell→Ampere) — experimental, see the note at the top.
- **NVIDIA driver 470** on the host for a K80: it's the last branch that supports Kepler, and
  newer drivers dropped the K80. Other cards need 470 or newer.
- **Docker** with the **NVIDIA Container Runtime**.

> [!TIP]
> **Multi-GPU hosts:** keep Tesla K80 (`sm_37`) GPUs in their own dedicated `ollama37` instance
> (pinned via `NVIDIA_VISIBLE_DEVICES`) instead of mixing a K80 with a newer Pascal (`sm_61`) or
> Ampere (`sm_86`) card in one server. For MoE models, mixing a K80 slows prefill by 1.6×–3.8× and
> decode by 7%–20% compared to running the newer card alone (see [#818](https://github.com/dogkeeper886/ollama37/issues/818)).

The container ships no driver of its own. At run time the NVIDIA Container Runtime mounts
the host's driver in via `--gpus`, which is how the image reaches the K80:

![Host driver → NVIDIA Container Runtime → ollama37 image → Tesla K80](docs/images/readme/runtime-stack.png)

Why those exact versions? The K80's age pins the entire chain — newer drivers, CUDA, and
GCC have all removed Kepler support:

![K80 needs driver 470, which pairs with CUDA 11.4, which caps GCC at 10](docs/images/readme/version-chain.png)

## Quick Start

![Pull the image, start the server, pull a model, then chat](docs/images/readme/quickstart-flow.png)

Pull the prebuilt image from Docker Hub and run it (no build required):

```bash
docker run -d \
  --name ollama37 \
  --runtime=nvidia \
  --gpus all \
  -p 11434:11434 \
  -v ollama-data:/root/.ollama \
  dogkeeper886/ollama37:latest
```

Then pull a model and chat:

```bash
docker exec ollama37 ollama pull gemma3:4b
docker exec ollama37 ollama run gemma3:4b "Why is the sky blue?"
```

Or call the API:

```bash
curl http://localhost:11434/api/generate -d '{
  "model": "gemma3:4b",
  "prompt": "Why is the sky blue?",
  "stream": false
}'
```

For Docker Compose and the full configuration, see [docker/README.md](docker/README.md).

## Tested Models

![Small models run at full precision or Q8, medium at Q4_K_M, large at Q4_0 or multi-GPU](docs/images/readme/model-sizing.png)

A K80 has **12 GB VRAM per GPU** (24 GB for a dual-GPU board). Size quantization to fit:

| Model size    | Quantization         |
|---------------|----------------------|
| Small (1–4B)  | Full precision or Q8 |
| Medium (7–8B) | Q4_K_M               |
| Large (13B+)  | Q4_0 or multi-GPU    |

CI checks that these answer on the K80: `deepseek-r1:1.5b`, `deepseek-r1:8b`, `flint-1.1`,
`gemma3:270m`, `gemma3:27b`, `gemma3n:e2b`, `gemma4:12b`, `gemma4:31b`, `gemma4:e2b`,
`gpt-oss:20b`, `inkling-2-mini`, `lfm2.5:8b`, `lfm2.5-thinking:1.2b`, `llama3.1:8b`, `ministral-3:3b`,
`muse-glimmer:30b`, `ornith:35b`, `ornith-1.5:9b`, `ornith-1.5:35b`, `qwen3.5:9b`,
`qwen3.6:35b`, `qwen3.8:27b`, `qwen3-vl:2b`, `qwen3-vl:30b` and `qwen4:35b-a3b-q4_K_M`. Verified on the K80 earlier:
`gemma3:4b`, `gemma4:e4b`, `gemma4:26b`, `qwen3.5:27b`, `deepseek-r1:7b` and `functiongemma`.

## How It's Built

Ollama37 is split into two Docker images so the thing you run stays small:

![Source compiles in a ~15 GB builder image into a ~1 GB runtime image, published to Docker Hub](docs/images/readme/build-pipeline.png)

- **`ollama37-builder` (~19 GB)** — the build environment only: CUDA 11.4 toolkit, GCC 10
  and CMake 4 (compiled from source, ~90 min the first time), and Go. It is never shipped.
- **`ollama37` (~1.3 GB)** — a multi-stage build. The code is compiled *inside* the builder
  with the `CUDA 11 K80` preset (native CUBIN for `sm_37`–`sm_86`, the 470 datacenter sweep), then only the
  artifacts — the `ollama` binary, the GGML/CUDA libraries, the bundled CUDA runtime libs
  (cuBLAS, cuBLASLt, cudart), and the GCC 10 runtime libs — are copied onto a slim
  `rockylinux:8-minimal` base. This is the image published to Docker Hub.

To build it yourself:

```bash
cd docker
make build          # builds the builder image (first time only), then the runtime image
docker compose up -d
```

## Building for other GPUs

The published image now targets the whole 470-era datacenter range (`sm_37` through
`sm_86`, Kepler through Ampere), but **only the K80 is tested** — the other architectures
are compiled in and should load, yet are unvalidated, so you are on your own there.

For cards **outside** that range — Ada (RTX 40-series) and Hopper (H100), which need
CUDA 12+ and a newer driver — you have to build it yourself: `CMakePresets.json` ships
`CUDA 12` / `CUDA 13` presets for them. Note that moving to a newer CUDA/driver **drops
K80 support** — the very thing this project pins CUDA 11.4 / driver 470 to keep. See
[docker/README.md](docker/README.md).

## Troubleshooting

The most common K80 snag: `nvidia-smi` works inside the container but Ollama reports **0
GPUs**, because the host is missing the UVM device files. Fix it on the host with:

```bash
nvidia-modprobe -u -c=0
```

This and other issues (GPU not detected, model load failures, build problems) are covered
in [docker/README.md](docker/README.md#troubleshooting).

## Documentation

- **[docker/README.md](docker/README.md)** — full build system: architecture, build
  commands, configuration, and troubleshooting.
- **[deploy/k3s/README.md](deploy/k3s/README.md)** — Kubernetes/k3s multi-GPU service deployment (K80 `EndpointSlice` + UUID-pinned GPU overlays) and staged CD rollout.
- **[AGENTS.md](AGENTS.md)** — behavioral guidelines for coding agents in this repo.
- **[API reference](docs/api/)** — OpenAI compatibility, errors, streaming, usage, and the
  endpoints in [`docs/openapi.yaml`](docs/openapi.yaml). Includes [Anthropic messages](docs/api/anthropic-messages.mdx)
  (`POST /v1/messages`, used by Claude Code) and [metrics](docs/api/metrics.mdx) (`GET /api/metrics`).
- **[docs/porting-k80.md](docs/porting-k80.md)** — the rules for porting code to the K80 and measuring it.
- **[docs/server-log-metrics.md](docs/server-log-metrics.md)** — how to read prefill and decode speed in the server log.
- **[ml/backend/ggml/README.md](ml/backend/ggml/README.md)** — where this fork's K80 code is.
- **[docs/mtp-drafting.md](docs/mtp-drafting.md)** — faster Gemma 4 decode with an MTP drafter: how to build the model and turn it on.
- **[Upstream Ollama](https://github.com/ollama/ollama)** — the original project.

## Contributing

Issues and pull requests are welcome — Tesla K80 compatibility reports and fixes
especially. See the [issue tracker](https://github.com/dogkeeper886/ollama37/issues).

## License

MIT, the same as upstream Ollama. See [LICENSE](LICENSE).
