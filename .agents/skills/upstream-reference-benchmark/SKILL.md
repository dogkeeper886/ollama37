---
name: upstream-reference-benchmark
description: >-
  ollama37 compares main against ref/upstream-k80 across sm37 (Tesla K80),
  sm61 (Pascal), sm86 (Ampere), and mixed-GPU rigs to decide which upstream
  optimizations are worth porting. Writing one-off benchmark scripts wastes
  effort, skips CI's prompts and report format, hides runtime confounds in
  server logs, and tempts agents to port tiny single-digit gains that add
  maintenance debt. Without a repeatable CI-backed comparison pass, future
  ports cannot reuse the measurements and low-value changes clutter main. This
  skill asks the agent to benchmark main against ref/upstream-k80 using the CI
  suite and triage only worthwhile gaps by the steps below.
---

Benchmark main against ref/upstream-k80:
1. Build `main` and `ref/upstream-k80` via [`build-ollama37`](../build-ollama37/SKILL.md) (cleaning `dist/` and resetting `build/llama-server-*/_deps/llama_cpp-src` between switches) and stage each `dist/` tree to `/tmp` so both run back-to-back without rebuilding.
2. Select the target GPU architecture (`sm37`, `sm61`, `sm86`, or a manual mixed-GPU check) and yield its serving unit (systemd `ollama` or its k3s Deployment) with a shell `trap` that restores it on exit.
3. Start `main` and `ref/upstream-k80` in turn on the target GPU (`CUDA_VISIBLE_DEVICES=<gpu-uuid>`, running multi-GPU tiers sequentially so CPU/RAM contention does not skew results).
4. Run the existing CI test suite from `cicd/tests/` against each build (`npx tsx pipeline.ts --checks throughput,throughput-8k`, or `npx tsx throughput.ts` and `npx tsx launches.ts` with `GGML_CUDA_LAUNCH_COUNT`) instead of writing one-off benchmark scripts, saving JSON outputs for diffing against `cicd/reports/releases/`.
5. Extract active runtime confounds directly from both server logs (`flash_attn`, KV cache type, offloaded layers and tensor overrides, `draft-mtp`, and eager `mmproj` allocation) and record both `/api/ps` and `nvidia-smi` VRAM before comparing numbers.
6. Drop small or noisy gains whose maintenance cost outweighs the speedup; keep only clearly worthwhile wins (such as double-digit throughput gains, major launch reductions, or OOM/capability fixes).
7. Trace each worthwhile gap in code (separating architecture-gated regressions from shared engine wins) and file a targeted port issue on `main` with `git-issue-file`.
8. Confirm the host is restored to its normal serving state (systemd `ollama` active or k3s Deployment at `replicas=1`).
