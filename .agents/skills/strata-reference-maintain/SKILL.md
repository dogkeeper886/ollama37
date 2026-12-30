---
name: strata-reference-maintain
description: >-
  ollama37 serves MoE models across sm37 (Tesla K80), sm61 (Pascal), and sm86
  (Ampere) from a CUDA 11.4 and GCC 10 toolchain. Niko1221/Strata lands MoE
  streaming, hybrid CPU/GPU dispatch, and quantized KV optimizations targeting
  CUDA 12+ and C++20 on newer GPUs. Without an isolated Strata checkout kept
  compilable under CUDA 11.4 and GCC 10, each upstream Strata release breaks
  sm_61 and sm_37 builds and forces re-porting compatibility shims from scratch
  before any benchmark can run. This skill asks the agent to maintain the
  Strata CUDA 11.4 reference branch by the steps below.
---

Maintain the Strata CUDA 11.4 reference branch:
1. Keep the `Niko1221/Strata` checkout in a sibling directory outside the `ollama37` repository, and never commit Strata files into `ollama37`.
2. Maintain the CUDA 11.4 compatibility patch stack on dedicated reference branches (`exp/cuda114-sm61` for Pascal and `exp/cuda114-sm37` stacked on it for Kepler) rather than modifying `main`.
3. Rebase `exp/cuda114-sm61` and `exp/cuda114-sm37` onto the target upstream `origin/main` commit when syncing to a new Strata release.
4. Keep the minimal CUDA 11.4 and C++17 compatibility guards intact (`-DCMAKE_CXX_STANDARD=17`, `-DCMAKE_CUDA_STANDARD=17`, `-DSTRATA_EXPERIMENTAL_SM60=ON`, `-DSTRATA_BUILD_TESTS=OFF`, plus `< sm_53` `__half2` arithmetic, `< sm_60` `atomicAdd(double*, double)`, and `< sm_50` FP32 `cublasSgemm` and split-K attention fallbacks on `exp/cuda114-sm37`).
5. Compile `strata-q36` inside the `ollama37` CUDA 11.4 and GCC 10 builder container with `-DSTRATA_ENABLE_CUDA=ON` into separate architecture build directories (`build-cuda11-sm61` with `CMAKE_CUDA_ARCHITECTURES=61` and `build-cuda11-sm37` with `CMAKE_CUDA_ARCHITECTURES=37`), and verify the target CUBIN is embedded via `cuobjdump --list-elf`.
6. Check `git remote -v` targets your personal fork (never upstream `Niko1221/Strata`) before pushing updated reference branches, then run [`strata-reference-benchmark`](../strata-reference-benchmark/SKILL.md) to measure gaps against `ollama37` `main`.
