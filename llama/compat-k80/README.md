# llama/compat-k80 — fork-owned K80 patch series

Ordered `*.patch` set restoring Tesla K80 (compute 3.7) support on top of the
pinned llama.cpp (`LLAMA_CPP_VERSION`, currently `b13665`). Applied by
`llama/compat-k80/compat-k80.cmake` **after** upstream's `llama/compat/`
patches via the FetchContent `PATCH_COMMAND` chain in `llama/server`.

Numbering starts at 1000 to stay disjoint from upstream compat numbers.
Discipline (docs/porting-k80.md): port the source; never bend the builder's
CUDA 11.4 / GCC 10 pin. A kernel that cannot compile under CUDA 11.4 gets
CMake-gated off and filed as an issue, keeping the K80 build green.

## Patches

| # | File | Issue | What |
|---|---|---|---|
| 1000 | `1000-cublas-pre-volta-fallback.patch` | #367-era | `cublasGemmEx`/`*Ex` batched need CC >= 5.0 and TENSOR_OP needs Volta+; pre-Volta uses `CUBLAS_GEMM_DEFAULT` + legacy `cublasSgemm{StridedBatched,Batched}` for F32 |
| 1001 | `1001-k80-clock-pinning.patch` | #587 | Autoboost clock filler for multi-die K80 decode (`clock-k80.cu`). Re-based on b12177 (2026-11-15): the `ggml-cuda.cu` include list gained `batch-get.cuh`, shifting the include hunk |
| 1002 | `1002-kepler-cuda-graphs.patch` | #573 | Keep CUDA graphs on Kepler (upstream gates them to Ampere+) |
| 1003 | `1003-fa-guard-cuda11.patch` | #385 | Disable MMA_F16 FA under CUDA 11.4 for cc >= 7.5 (NaN); Volta keeps a working path |
| 1004 | `1004-cpu-variant-toolchain-guards.patch` | sync | Guard cooperlake/zen4/alderlake/sapphirerapids CPU backends behind compiler/assembler feature checks (need GCC 11 + binutils 2.36); the CUDA 11.4 pin's GCC 10 skips them like upstream's POWER11/z17 pattern |
| 1005 | `1005-cublas-bf16-pre-volta.patch` | sync | Pin the cuBLAS compute type to F32 on pre-Volta NVIDIA: the BF16 branch keeps `GGML_TYPE_BF16` for small matrices, and `cublasGemmEx(CUDA_R_16BF)` needs cc >= 8.0 → `CUBLAS_STATUS_ARCH_MISMATCH` (repro: `gemma4:e4b` on K80 aborted llama-server) |
| 1006 | `1006-cuda-arch-list-from-cmake.patch` | sync | nvcc < 11.5 never defines `__CUDA_ARCH_LIST__`, so `system_info` carried no `CUDA : ARCHS` and ollama disabled GPU/arch filtering (startup WARN, unmatched GPUs not filtered). Emit the list from `CMAKE_CUDA_ARCHITECTURES` in the same 3-digit form |
| 1007 | `1007-mmq-few-ifconstexpr-cuda11.patch` | sync | b12969 new few-row kernel `mul_mat_q_few` (cp.async path, compiles only for arch >= 80): the `load_stage` device lambda does `if constexpr (unaligned)` on its `[&]`-captured local, which nvcc 11.4 (EDG) cannot constant-fold through the closure ("the value of *this cannot be used as a constant") -> `expression must have a constant value` for all 45 template instantiations (Q8_0/Q3_K/Q4_K/Q5_K/Q6_K/IQ3_S/IQ4_NL/IQ4_XS/NVFP4, fp4 on/off). Port to a plain `if`: `unaligned` is a per-instantiation compile-time constant, so the dead branch is elided either way. No CMake gate: the whole kernel stays in the build; K80 (arch 37) uses the file's register-based fallback path, which was already green.
| 1008 | `1008-mmvq-k80.patch` | #563-era (deferred cluster #563-#585) | `mmvq-k80` q4_K/q6_K/q5_1/q8_0/MXFP4 dense mat-vec (+ `_ny` 2-4-token + `_id` single-token MoE decode entries) — the K80 decode path; runtime-gated `cc < 500` |
| 1009 | `1009-mmid-k80.patch` | same cluster | `mmid-k80` grouped-expert (MoE) prefill mat-vec-id (routing count/plan/scatter + tile GEMM, Q4_K/Q6_K/Q5_1/Q8_0); `GGML_K80_MMID_SLOTS` override; also mirrors the new b12973 `ggml_cuda_mul_mat_id_needs_sync` CUDA-graphs compat check |
| 1010 | `1010-mmvf-k80.patch` | same cluster | `mmvf-k80` F16 dense mat-vec + `kqv_k80` decode-attention helper + `ggml_cuda_k80_attn_per_token` (2-4-token) |
| 1011 | `1011-dequantize-q4k-k80.patch` | #585 | `dequantize_block_q4_K_k80` (one-PRMT-per-value row dequant) + its selection in the F32 cuBLAS prefill path (`ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>` branch) |
| 1012 | `1012-fattn-k80-prefill.patch` | #385 line | K80 dense-prefill FA dispatch: WMMA-F16 selection branch + launch case + `BEST_FATTN_KERNEL_WMMA_F16` enum + alloc-size case; self-sufficient (forward-declares the WMMA entry so numeric apply order holds; 1013 swaps the decl for the header include) |
| 1013 | `1013-fattn-wmma-f16.patch` | #385 line | Volta WMMA FA kernel `fattn-wmma-f16.cu/.cuh` (677+51 lines) restored onto b13665's restructured `fattn_kernel_t` ABI; `GGML_PREC_DEFAULT`→`GGML_PREC_UNDEFINED` (b12973 rename); gate = exactly-Volta (`ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA`) — inert on K80 (sm_37) by design, restores FA speed on sm_70 cards in the 470 datacenter sweep |
| 1014 | `1014-vmad-dp4a-fallback.patch` | #522 | Kepler `vmad.s32.s32.s32` fallback in `ggml_cuda_dp4a` (`common-math.cuh`) |
| 1015 | `1015-cuda-launch-count.patch` | #660 | `GGML_CUDA_LAUNCH_COUNT` dispatch counter in `ggml-cuda.cu` / `graph.cuh` |
| 1016 | `1016-k80-iq4nl-and-fp32-5to8.patch` | #712-era | K80 `IQ4_NL` + FP32 5-8 batch support in `mmid-k80.cu` / `mmvq-k80.cu` |
| 1017 | `1017-gcc10-mm-loadu-si32.patch` | sync (b13665) | Inline `_mm_loadu_si32` fallback for GCC < 11.3 in `ggml-cpu/tiled/tiled-kernel.cpp` |

The perf kernels (1008-1011) and the FA dispatch/WMMA port (1012-1013) are
now patches — see the Patches table. Verification: 2026-12-06, see
docs/k80-phase2-findings.md.

## Absorbed upstream / obsolete under the llama-server engine (do NOT port)

- Upstream `llama/compat/002` (Metal unary cast) → landed in b12177 (04088e7c9)
  and deleted from the upstream compat chain. Not in the fork series; the
  `llama/compat/*.patch` glob in the apply loop simply has one fewer file.
- Go num_parallel guard for recurrent/vision arches → removed upstream in
  v0.40.16 (llama-server b12177 allows parallel requests for recurrent and
  vision models, 84dc81db1); the fork took the deletion in the merge.
- BF16 cc >= 8.0 gate for the **kernels** → `fast_bf16_hardware_available()` upstream.
  This does not cover the cuBLAS compute type, where BF16 GEMM also needs cc >= 8.0 —
  that layer is patch 1005.
- VMM granularity alignment → upstream aligns `reserve_size` to
  `vmm_granularity`.
- Patch 0028 CUDA spin scheduling → upstream (SM121 spin).
- Patches 0033/0034 lfm2 → native lfm2/lfm2moe (b11963, still in b12177).
- Patch 0024 device reset + #509 + 04028f51 ghost pruning → the ghost came
  from the Go ggml engine touching unused devices; that engine is gone.
  The new engine still opens a CUDA context (~112 MB on a K80) per device for
  discovery, so `/api/metrics` only flags `ghost` while a model is loaded
  (server/metrics.go); reintroduce the reset only if a real ghost reappears.
- Patches 0016/0019/0021/0022/0029 → embedded-runner/Windows infra, gone
  with the old engine.
- Model architectures (qwen3.5/DeltaNet, gemma4, lfm2) → native in b11963,
  still native in b12177.
  DeltaNet sm_37 verified: `select_gdn_mma_path` declines pre-Ampere
  (`ampere_mma_available` false on cc 370) and falls through to the pure-FP32
  `gated_delta_net_cuda` step kernel (no wmma/ldmatrix/cp.async/bf16) — no
  patch needed. Re-confirm at Phase 5/6 on sm37.

## Known limitations (accepted)

- **1001 host flag across two devices.** `k80_fill_prev` is a plain static
  pointer read/written from `graph_compute`; two K80 dies computing at the
  same time race on it. Benign in practice (one store per launch, the value
  is a context that outlives the call) and inherited from the fork-era patch;
  an atomic would remove the formal UB but is not worth re-generating a
  runtime-verified patch for. Revisit if a TSan-style audit lands here.
  2026-12-06 harness evidence: `test-backend-ops -j>1` (multi-context per
  die) exposed the `k80_fill_prev` teardown race as a silent segfault at
  worker destruction — 2 of 2 multi-worker runs died mid-run, while the same
  in-flight cases pass serially. Production config (one context per die,
  sequential teardown) is unaffected; a per-device slot (or mutex) fix is
  recommended before anyone runs multi-context workloads on one die.
- **1005 ignores `GGML_CUDA_CUBLAS_COMPUTE_TYPE` on pre-Volta.** The pin is a
  hardware-safety guard (BF16 GEMM needs cc >= 8.0), so it deliberately wins
  over the debug override. Set `GGML_CUDA_CUBLAS_COMPUTE_TYPE` on Volta+ only.
- **Upstream b12973 gap (issue to file).** `ggml_get_to_fp32_nc_cuda`
  (convert.cu:802) has no K-quant/IQ/MXFP4/NVFP4 entries while
  `ggml_backend_cuda_device_supports_op` reports all quant types supported →
  K-quant MUL_MAT with a k_v/m_v src0 view on the cuBLAS fallback path hits
  `GGML_ASSERT(convert_func != nullptr)` (ggml-cuda.cu:1991). Repro (any
  GPU, b12973 + test-backend-ops): `MUL_MAT(type_a=q4_K,type_b=f32,m=1000,
  n=16,k=1024,k_v=1280)`; on K80 the exposed class is q4_K/q5_K/q6_K
  k_v=1280 n∈{5,8,9,13,16} + q4_K k_v=5120 n=13 (n≤4 is served by 1008's
  `_ny` kernel and passes). Not caused by the K80 series (convert.cu and the
  crashing branch are unmodified upstream code) — but it is a live crash
  path on this engine; the issue text is in docs/k80-phase2-findings.md.

## Scratch verification (no CUDA 11.4 on the workstation)

```sh
# one-time helper image (nvcc 11.4.3 + gcc 8.5 + cmake 3.31; the real builder
# uses GCC 10 — final gate is the ollama37-builder image, Phase 4):
docker build -t kilo-compilecheck:cuda11.4 -f - . <<EOF
FROM nvidia/cuda:11.4.3-devel-rockylinux8
RUN dnf -y install git make && dnf clean all
RUN curl -fsSL https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-linux-x86_64.tar.gz -o /tmp/c.tgz \
    && tar xzf /tmp/c.tgz -C /opt && ln -s /opt/cmake-3.31.6-linux-x86_64/bin/cmake /usr/local/bin/cmake
EOF

# reproduce the patched tree (what ollama builds):
git clone --depth 1 --branch b12177 https://github.com/ggml-org/llama.cpp work && cd work
git apply ../llama/compat/*.patch            # in numeric order
cmake -DPATCH_DIR=$PWD/../llama/compat-k80 -DPATCH_LABEL=compat-k80 -P ../cmake/apply-git-patches.cmake

# compile-check CUDA 11.4 + sm_37:
docker run --rm -v $PWD:/work -w /work kilo-compilecheck:cuda11.4 sh -c \
  'cmake -B b -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=37 -DGGML_CCACHE=OFF . && cmake --build b --target ggml-cuda -j 8'

# compile-check the CPU preset under GCC 10 (patch 1004). llama/compat side
# sources are wired by ollama's llama/server/CMakeLists.txt, not by the
# patches, so replicate that here (copy llama-ollama-compat*.{cpp,h} into
# src/, target_sources(llama ...) after add_library(llama), and add src/ to
# mtmd's includes) before building target llama-server:
docker run --rm -v $PWD:/work -w /work kilo-compilecheck:gcc10 sh -c \
  'cmake -B bc -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=ON -DGGML_CCACHE=OFF . && cmake --build bc --target llama-server -j 8'
```

Regenerating a patch after editing the scratch tree:
`git add -N <new files> && git diff <base-commit> > ../llama/compat-k80/NNNN-*.patch`

Status: 1000–1003 compile-verified together (b11963 + llama/compat + all four)
under nvcc 11.4.3 / sm_37 — `ggml-cuda` target green. 1004 compile-verified
with the CPU preset (`GGML_CPU_ALL_VARIANTS`, llama-server + llama-quantize)
under GCC 10.3 — the four guarded variants are skipped, all others build.
1005 runtime-verified on a Tesla K80 (driver 470.256.02): `gemma4:e4b` failed
with `CUBLAS_STATUS_ARCH_MISMATCH` before the patch and answers correctly
after, using the rebuilt `libggml-cuda.so` over the shipped image.

Re-audit 2026-11-15 against **b12177** (v0.40.16 sync): the full chain
`llama/compat/001 + 1000..1006` applies cleanly on a fresh b12177 clone —
1001 re-based (the `ggml-cuda.cu` include list gained `batch-get.cuh`),
1000/1002–1006 apply with byte-identical context. `ggml-cuda` compiles green
(nvcc 11.4.3, sm_37, `GGML_CUDA_NCCL=OFF` — the builder ships no NCCL;
b12177's new NCCL allreduce path, ON by default, needs NCCL ≥ 2.17 and breaks
on hosts with an older distro NCCL). 1004 re-audited without rebuild: b12177
adds no new x86 CPU variants (the set still ends at sapphirerapids, guards
intact).

Re-audit 2026-12-05 against **b12973** (v0.40.21 sync): the full chain
`llama/compat/001 (v0.40.21 version) + 1000..1007` applies **cleanly, no
rebase** — verified cumulatively (`git apply --check` then applied, strict
pre-image match) in the scratch tree
`/home/mcarrere/scratch-llama-b12973/llama.cpp`. `b12969..b12973` is 4 commits
(hexagon conv2d_dw split, vulkan pool1d, rpc alloc_size, ui) touching neither
`ggml-cuda/` nor the model loader, so the b12969 re-bases of 1001/1003/1006/1007
hold. Upstream 001 was re-based to b12973 and now **also hooks
`tools/mtmd/mtmd-model.cpp`** (renamed from `clip.cpp` at b12257) — active in
this sync, qwen4 vision in scope. In-window pre-Volta audit (551 commits,
b12177..b12973): GDN gains a `replay` template variant that stays pure FP32
SIMT and is selected at cc 370 (MMA path requires Ampere+ and an arch
whitelist) — the qwen4 linear-attention path is re-confirmed safe; FA with
indexed bias (QSA) never dispatches to the MMA kernel (1003's guard path),
its new VEC variant is plain SIMT gather+add; no sm_37 deprecation or removed
pre-Volta fallback anywhere in the window; new `.cu` files are arch-safe
(`fp8` is an empty TU below CUDA 11.8, `mmq-few`'s cp.async/NVFP4 sections are
self-gated at `__CUDA_ARCH__ >= 800` / `CUDART >= 11080` — 1007 carries the
EDG fix). 1007 compile-verified under nvcc 11.4.3 (`kilo-compilecheck:cuda11.4`,
`-std=c++17`) for both `sm_37` and `sm_80`.

Re-verification 2026-12-06 against **b12973** (Phase 2A, 1008-1013): the full
chain `001 + 1000..1013` applies cleanly on a fresh clone (byte-identical
`diff -r` vs the working port), `ggml-cuda` compiles green under nvcc 11.4.3
for BOTH sm_37 and sm_80 (`GGML_CUDA_NCCL=OFF`), MUL_MAT correctness
1089/1089 vs CPU reference on a Tesla K80 (test-backend-ops,
q4_K/q5_K/q6_K/q8_0/f16, MUL_MAT + MUL_MAT_ID). Runtime A/B vs the unpatched
sync line: ornith-1.5:9b decode 14.88 vs 7.48 t/s (1.99x) and
Mellum2.1-12B-A2.5B (Instruct Q4_K_M) decode 29.63 vs 13.01 t/s (2.28x) /
prefill 165.0 vs 110.5 t/s (1.49x). Full record: docs/k80-phase2-findings.md.

Audit of every cuBLAS call site against pre-Volta (cc 3.7): `mul_mat_cublas`
covered by 1000 + 1005; `conv2d`/`conv3d` never take the cuBLAS path on K80
(`use_blas` requires fast FP16); `ssm-scan`'s `GemmStridedBatchedEx` calls sit
behind upstream's `cc >= TURING` SSD gate, so the pre-Volta build uses the
cuBLAS-free scan path; `out-prod` already uses legacy `cublasSgemm*`.
