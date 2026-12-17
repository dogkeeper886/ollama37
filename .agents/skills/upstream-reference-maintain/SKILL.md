---
name: upstream-reference-maintain
description: >-
  ollama37 stays on main to keep its Tesla K80 speed and stability instead of
  chasing every upstream engine rewrite. Upstream Ollama and llama.cpp still
  land speed, memory, and model changes that can beat main on K80 workloads.
  Without a persistent reference branch and repeatable steps, each model port
  or upstream release forces a rebuild from scratch and hides where upstream
  wins. This skill asks the agent to maintain ref/upstream-k80, benchmark it
  against main on the K80, and port winning changes by the steps below.
---

Maintain the upstream K80 reference branch:
1. Keep `ref/upstream-k80` separate from `main`, and never merge it into `main`.
2. Rebase or update `ref/upstream-k80` onto the target upstream Ollama tag when syncing to a new release.
3. Update the `llama/compat-k80/` patch series (`1000+`) against `LLAMA_CPP_VERSION` so `llama-server` and `ggml-cuda` build under CUDA 11.4 and GCC 10 per `docs/porting-k80.md`.
4. Clean `dist/` and reset cached `build/llama-server-*/_deps/llama_cpp-src` git trees before switching builds across `main` and `ref/upstream-k80`.
5. Build and deploy `main` and `ref/upstream-k80` in turn on the Tesla K80 by the `build-ollama37` and `product-verify` skills.
6. Benchmark both builds with identical prompts, `temperature: 0`, `seed`, `num_predict`, and `num_ctx` (default `4096` and long-context `12288`), recording prefill tok/s, decode tok/s, GPU VRAM, die count, `GGML_CUDA_LAUNCH_COUNT`, and greedy output parity.
7. Trace any kernel, graph, or memory mechanism where upstream beats `main`, and file a port issue on `main` with `git-issue-file`.
8. Push updates on `ref/upstream-k80` to `origin` so the branch persists across sessions.
9. Restore the K80 host to the released `ollama37` build when benchmarking ends.
