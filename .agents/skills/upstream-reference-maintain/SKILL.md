---
name: upstream-reference-maintain
description: >-
  ollama37 stays on main to keep its Tesla K80 speed and stability instead of
  chasing every upstream engine rewrite. Upstream Ollama and llama.cpp still
  land speed, memory, and model changes across sm37 (K80), sm61 (Pascal), and
  sm86 (Ampere) that main may want to port. Without a persistent reference
  branch kept compilable under CUDA 11.4 and GCC 10, each upstream release
  forces a rebuild from scratch before any benchmark can run. This skill asks
  the agent to maintain and push ref/upstream-k80 by the steps below.
---

Maintain the upstream reference branch:
1. Keep `ref/upstream-k80` separate from `main`, and never merge it into `main`.
2. Rebase or update `ref/upstream-k80` onto the target upstream Ollama tag when syncing to a new release.
3. Update the `llama/compat-k80/` patch series (`1000+`) against `LLAMA_CPP_VERSION` so `llama-server` and `ggml-cuda` compile native CUBINs (`37-real` through `86-real`) under CUDA 11.4 and GCC 10 per `docs/porting-k80.md`.
4. Clean `dist/` and reset cached `build/llama-server-*/_deps/llama_cpp-src` git trees before building across `main` and `ref/upstream-k80`.
5. Compile-verify `ref/upstream-k80` by the [`build-ollama37`](../build-ollama37/SKILL.md) skill.
6. Push updates on `ref/upstream-k80` to `origin`, then use [`upstream-reference-benchmark`](../upstream-reference-benchmark/SKILL.md) to benchmark `main` against `ref/upstream-k80` on each target GPU architecture.
