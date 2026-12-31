---
name: strata-reference-benchmark
description: >-
  ollama37 compares main against Niko1221/Strata on the same quantized MoE GGUF
  weights across sm61 (Pascal), sm37 (Tesla K80), and sm86 (Ampere) to find
  worthwhile engine optimizations to port. Running ad-hoc benchmarks with
  different prompts, KV formats, or context lengths hides runtime confounds and
  tempts agents to port techniques that win on one architecture while
  regressing another. Without a repeatable, confound-checked comparison pass
  grounded in real hardware, future ports repeat measurements or ship
  architecture-mismatched regressions to main. This skill asks the agent to
  benchmark ollama37 against the Strata reference binary and triage only
  worthwhile ports by the steps below.
---

Benchmark ollama37 against the Strata reference binary:
1. Ensure the target Strata reference binary (`build-cuda11-sm61/strata-q36` or `build-cuda11-sm37/strata-q36`) is up to date via [`strata-reference-maintain`](../strata-reference-maintain/SKILL.md) and build `ollama37` `main` via [`build-ollama37`](../build-ollama37/SKILL.md).
2. Resolve existing local GGUF blob paths read-only from the local Ollama model store instead of re-downloading weights or reading over NFS.
3. Claim any shared GPU soft lock and yield the target GPU's serving unit (systemd `ollama` or its k3s Deployment) with a shell `trap` that restores it on exit.
4. Benchmark `ollama37` `main` on the target GPU using the repo CI suite (`cicd/tests/pipeline.ts --scope moe-64k --checks auto` with read-only local `OLLAMA37_MODELS_DIR` and pinned local judge `JUDGE_IMAGE`, `JUDGE_BASE_URL`, `JUDGE_MODEL`) rather than hand-written `ollama37` benchmark scripts.
5. Run `strata-q36` inside the CUDA 11.4 container (`--ulimit memlock=-1:-1`, matching `NVIDIA_VISIBLE_DEVICES`, `--max-context 65536`, matched `--kv` format such as `fp16`, `int8`, or `q4_0`, `--peer-device 1` for dual-die rigs, and `stdbuf -oL -eL`) on the same GGUF blob, including a single-pass `--tokens ... --n 100` run to verify coherent `gen:` output rather than relying solely on 3x synthetic `--bench-pp`.
6. Extract an explicit confound checklist directly from both logs (`prompt_tokens`, `chunk` and `n_batch`, `kv_type`, `gpu_slots`, `peer_slots`, pinned host bytes, GPU/peer/CPU `hit_rate`, and `mtp` draft state) before comparing prefill and decode tok/s.
7. Drop techniques that lose on the target architecture or add high maintenance cost for single-digit gains, keeping only clearly worthwhile CUDA 11.4-feasible wins.
8. Trace each worthwhile gap to the concrete Strata source kernel or scheduling loop, file a targeted port issue on `ollama37` with `git-issue-file`, and confirm the host's serving unit and GPU locks are fully restored.
