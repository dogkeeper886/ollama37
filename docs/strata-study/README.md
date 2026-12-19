# Studying Strata's four speed ideas for the K80

[Strata](https://github.com/Niko1221/Strata) runs large mixture-of-experts (MoE) models on
consumer GPUs by sharing the work across GPU, RAM and SSD. Its build refuses GPUs below
`sm_52` and needs CUDA 12.0 or newer (`engine/cmake/backends/cuda.cmake:62` at commit
`eb6613f`), so it does not run on the K80. Issues #703 to #706 each take one of its four
ideas and ask, row by row, whether the idea fits in ollama37 or needs a separate engine,
called strata37 here.

| Issue | Idea | Study |
|---|---|---|
| #703 | Keep the busiest experts on the GPU | [703-expert-cache.md](703-expert-cache.md) |
| #704 | Run the CPU and GPU at the same time | [704-cpu-gpu-overlap.md](704-cpu-gpu-overlap.md) |
| #705 | Produce several tokens per pass | [705-tokens-per-pass.md](705-tokens-per-pass.md) |
| #706 | Let many prompt tokens share each streamed expert | [706-prompt-chunks.md](706-prompt-chunks.md) |

Strata paths in these files are under `engine/` at commit `eb6613f`. ollama37 paths are from
`main` at `77269399`.

## The verdicts

Each row of each study gets one verdict:

- **in ollama37** — ollama37 already has it or an equivalent.
- **ollama37** — it fits ollama37's Go engine and vendored ggml, and needs a port under
  [porting-k80.md](../porting-k80.md).
- **strata37** — it needs a decode or prompt loop that ollama37's structure does not have,
  so it belongs in a separate engine.
- **skip** — it depends on hardware or a CUDA version the K80 lacks, or pays only on
  hardware unlike the K80.

Every verdict is a study result, not a measurement. [porting-k80.md](../porting-k80.md)
requires a K80 benchmark against the path a port replaces before any port is kept.

## The K80 facts the verdicts rest on

| Fact | Source |
|---|---|
| Compute capability 3.7, CUDA 11.4, GCC 10, driver 470, no tensor cores, 12 GB per die | [README.md](../../README.md), [porting-k80.md](../porting-k80.md) |
| Two GK210 dies per board, each its own CUDA device; both share one PCIe 3.0 x16 link through an on-board switch | NVIDIA's K80 datasheet; not measured here |
| No FP16 arithmetic (needs 5.3), no `__dp4a` (6.1), no `__nanosleep` or `__match_any_sync` (7.0), no tensor-core `mma` or `ldmatrix` (7.0 / 7.5), no `cp.async` (8.0) | CUDA C Programming Guide, compute capabilities |
| 112 KB shared memory per SM, at most 48 KB per block | CUDA C Programming Guide, compute capability 3.7 |
| The CI host: four K80 dies on two boards, an Intel i7-9700 with 8 cores, AVX2 and FMA but no AVX-512, and 32 GB of RAM | `/proc/driver/nvidia/gpus`, `/proc/cpuinfo`, `/proc/meminfo`, read with no GPU call |
| CUDA 11.4 has CUDA graphs with `cudaGraphExecUpdate`, `cudaLaunchHostFunc`, mapped pinned memory, stream priorities and `cudaMallocAsync` | CUDA 11.4 runtime API |
| CUDA 11.4 lacks conditional graph nodes (12.3), green contexts (12.4), `cudaMemcpyBatchAsync` (12.8), `cudaLaunchKernelEx` (11.8) and the FP8 types (11.8) | CUDA runtime API; Strata gates these on the same versions |

## What this study could not do

The study ran in a git worktree while another agent worked in the main checkout, and it used
no hardware. So it did not:

- read the K80 host's GPU clocks, or measure each die's read ceiling, which steps 1
  and 3 of the [study-hardware](../../.agents/skills/study-hardware/SKILL.md) skill ask for;
- build ollama37 or Strata, or run either;
- benchmark any verdict on the K80, which [porting-k80.md](../porting-k80.md) requires.

Each study lists the measurements its verdicts still need.
