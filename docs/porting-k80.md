# Porting upstream code to CUDA 11.4 GPUs (`sm_37`, `sm_61`, `sm_86`)

This fork ships one CUDA 11.4 / GCC 10 build with native CUBINs (`37-real` through `86-real`).
The **Tesla K80** (`sm_37`, no tensor cores, no DP4A, 12 GiB per die) is the reference floor;
the same binary also serves and tunes **Pascal** (`sm_61`, e.g. GTX 1080 Ti / P40, DP4A, no tensor
cores), **Ampere** (`sm_86`, e.g. RTX 3060, FP16/BF16 tensor cores, CUDA 11.4 runtime limit), and
**mixed-GPU rigs** (such as K80 + P40/P100 or 1080 Ti + 3060). Porting upstream code onto this
build has two disciplines. The first is *getting it to build*; the second — the one most easily
skipped — is *confirming it actually wins on every architecture where it activates*.

## 1. Port the source; don't adapt the environment

Vendor the upstream files into our tree and rewrite each one to compile with the
**existing** toolchain (nvcc 11.4 / GCC 10 / C++17 / `37-real..86-real`, with cuBLAS or SIMT
fallbacks where tensor cores or CUDA 11.8+ PTX instructions would be used). Mirror how
`ml/backend/ggml` already vendors and patches ggml in-tree.

Do **not** change the builder image, pull upstream source unmodified, or otherwise bend
the environment to the code. The fork exists to make one CUDA 11.4 build run fast across legacy
and constrained hardware — if using upstream unmodified were acceptable, upstream Ollama would
already be the answer.

## 2. Benchmark every ported optimization on every architecture it touches — it may be a net *loss*

Upstream optimizations are tuned for modern GPUs under CUDA 12+ (MMA tensor cores, large register
files, Hopper/Blackwell layouts). Conversely, K80-only workarounds (`cc < 500`, `keplerOnly`) can
accidentally shut off valid fusions or CUDA graphs on Pascal (`sm_61`) and Ampere (`sm_86`), or
collapse a mixed-GPU rig to the wrong path. Building and producing correct output is **not**
evidence that a ported optimization helps — measure it per architecture.

**Worked example — flash attention.** Both upstream and our own `docker/.env.example`, at
the time, assumed FA was a small win ("~3% tok/s"). On the K80 (`sm_37`) it is the opposite: for
`gemma4:26b`, FA off decodes ~22% faster at short context and **7.4× faster** at a 6,800-token
prompt (8.74 vs 1.18 tok/s; a 25-minute tool-calling run drops to under 3 minutes with FA off). The
"optimization" was the bottleneck. See **#337**. On Ampere (`sm_86`) under CUDA 11.4, upstream's
`MMA_F16` FA kernel uses `movmatrix.sync.aligned` (CUDA 11.8+) and emits NaN, so default `f16` FA
stays gated off on pre-Volta (`FlashAttentionSupported` in `ml/device.go`, #347, #385) while
opt-in `OLLAMA_KV_CACHE_TYPE=q8_0` / `q4_0` FlashAttention is unlocked on `sm_37` and `sm_61`
(#788).

## 3. Four-stage hardware-first rewrite workflow

To preserve the K80 rewrite discipline as `ollama37` also optimizes Pascal (`sm_61`), Ampere
(`sm_86`), and mixed-GPU rigs (`#809`), follow four separate stages:

1. **Study hardware first (`.agents/skills/study-hardware`):** Inspect GPUs, clocks, PCIe topology,
   per-unit instruction rates (e.g., Pascal GP102's native `dp4a` and 484 GB/s bandwidth vs. its
   1/64-rate `half2` FP16), measure plain-read memory bandwidth ceilings, and audit the actual
   executed CUDA/Go path before choosing what to rewrite.
2. **Design minimal boundaries (`code-structure-design`):** Before splitting code, agree on thin
   capability-based dispatch hooks (such as `is_kepler`, `has_dp4a`, `fast_fp16`) and pure Go
   placement-policy modules while leaving vendored upstream `ggml-cuda` internals untouched.
3. **Refactor without behavior change (`code-refactor`):** Land structural splits in their own PR
   locked by `go test`, `launches.ts`, and CI baselines—never mixed with kernel rewrites.
4. **Rewrite & benchmark per architecture:** Implement hardware-specific kernels or policies and
   verify them across the primary K80 gate (`sm37`) and optional tiers (`sm61`, `sm86`, `sm61-sm86`,
   plus legacy `sm37-2die` / `sm37-sm61`).

**Rule:** when you port or enable an optimization — a flash-attention path, a fused kernel,
CUDA graphs, a tensor-core routine, a KV-cache quantization, or selective MoE offload — gate it by
the actual hardware capability it needs (not a blanket `keplerOnly` flag), benchmark it on each
target architecture (`sm_37`, `sm_61`, `sm_86`) against the path it replaces, and keep it enabled
only on architectures where it actually wins. When a change touches multi-GPU scheduling or
per-device capability checks, also run a manual mixed-GPU check to confirm mixed cards use their
own safe kernels without crashing.

## 4. Measure at realistic context lengths and single-card VRAM budgets

The FA regression on K80 was only +22% at a short prompt but **7.4×** at 6,800 tokens — a
short-prompt benchmark would have hidden it. Attention-related costs and KV-cache pressure scale
with context, and single-card Pascal/Ampere GPUs (`11–12 GiB`) hit spill or OOM boundaries that
multi-die K80 rigs do not. Profile at short (`num_ctx: 4096`), 8k (`num_ctx: 12288`), and 64k
(`moe-64k`, `num_ctx: 65536`) context lengths, not just a one-line prompt.

## How to benchmark across target GPUs (`sm37`, `sm61`, `sm86`, `sm61-sm86`)

The steps — which workflow, which inputs — live in the project's skills and
[`cicd/README.md`](../cicd/README.md), and change with CI. This section holds only the rules.

- **Study on the target GPU host first, then confirm through CI.** Run local `dist/bin/ollama`
  or `profile=fleet` container A/B studies on the target architecture (yielding the card's systemd
  unit or k3s Deployment with a restore `trap` and pinning `NVIDIA_VISIBLE_DEVICES`), then confirm
  what ships via `verify.yml` / `release.yml` across the primary `sm37` gate and optional tiers
  (`sm61`, `sm86`, `sm61-sm86`, plus legacy `sm37-2die` / `sm37-sm61`). All tiers run the same
  unified catalog and classify `vram-fit` vs `sysram-offload` post-run (`#808`).
- **Keep Tesla K80 (`sm_37`) isolated from newer GPUs for MoE workloads.** Six-tier `v2.4.2`
  measurements (`#818`) show that mixing a K80 with Pascal (`sm_61`) or Ampere (`sm_86`) slows
  64k MoE prefill by 1.6×–3.8× and decode by 7%–20% below the solo newer card, and even on
  `sm61-sm86` a secondary chipset PCIe x4 slot bottlenecks streamed host-expert prefill (`#806`).
- **Reuse the CI test suite (`cicd/tests/`), not one-off scripts.** Run `pipeline.ts`
  (`throughput`, `throughput-8k`), `throughput.ts`, and `launches.ts` against
  `cicd/tests/prompts.yaml` so every benchmark uses the same prompts, produces reusable JSON, and
  diffs directly against `cicd/reports/releases/`.
- **Drop ports whose gain is too small to earn their complexity.** Only keep or file ports that
  deliver a clear, worthwhile speedup or fix an OOM/capability gap; skip marginal single-digit
  tweaks that add maintenance debt.
- **Check what else holds the GPUs and run tiers sequentially for clean numbers.** Other agents or
  serving pods share the hosts, and concurrent runs on one host contend for CPU/RAM (especially
  hybrid-RAM MoE models).
- **Compare against the path the change replaces**, on the same model, prompt, and context size,
  run the same way (`temperature: 0`, fixed `seed`, identical `num_predict` and `num_ctx`).
- **Change one variable at a time and name every confound.** When one setting forces or accompanies
  another — `q8_0` KV cache requires FA, `ref/upstream-k80` may auto-enable `draft-mtp` speculative
  decoding or selective MoE expert offload, or eagerly allocate a multi-GiB `mmproj` buffer — name
  every confound right next to the numbers.
- **Report prefill, decode, VRAM, and launches separately.** They stress different paths, and a
  change can win decode while regressing prefill or VRAM. Report both `/api/ps` and `nvidia-smi`
  VRAM alongside `GGML_CUDA_LAUNCH_COUNT`. [Reading prefill and decode speed in the server
  log](./server-log-metrics.md) covers where the log's numbers differ from the API's.
- **Restore every setting and yielded service** (systemd `ollama` or k3s Deployment `replicas=1`)
  once the run is done.
