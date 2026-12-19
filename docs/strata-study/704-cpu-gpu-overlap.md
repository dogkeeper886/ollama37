# #704 — Run the CPU and GPU at the same time during decode

In ollama37 a decode step never has the CPU and the GPU computing at once, and with today's layer
placement it cannot. Inputs always sit on the CPU and the GPUs fill from the last layer down, so a
token runs its CPU part first and its GPU part after, and each part needs the one before. Overlap
first needs #703's step 1, which puts a layer's experts on the CPU and its attention on the GPU.
After that, Strata's doorbell window, which overlaps the two inside one CUDA graph, needs its own
decode loop, so it belongs in strata37. The K80 can run it: ollama37 already ships a kernel that
spins on a flag in mapped host memory. A persistent CPU thread pool fits ollama37 once step 1
gives each token a CPU split per layer. AVX-512 dot products are out, because the K80 host's
i7-9700 has AVX2 and FMA only.

## What ollama37 does today

- **One split after another.** The Go engine creates the scheduler with `parallel=false`
  (`ml/backend/ggml/ggml.go:467-475`), so pipeline copies and scheduler events are off.
  `ggml_backend_sched_compute_splits` walks the splits in order; a CPU split runs synchronously on
  the calling thread. When a CPU split needs a GPU result, the copy falls back to
  `ggml_backend_synchronize` and a blocking copy (`ml/backend/ggml/ggml/src/ggml-backend.cpp:1600-1610`).
- **Layer order.** Inputs always sit on the CPU (`ml/backend/ggml/ggml.go:270-271`), and
  `greedyFit` fills the GPUs from the last layer down (`llm/server.go:1236-1262`), so the CPU holds
  the first layers. A decode token runs one CPU split, the embedding and the CPU layers, then the
  GPU splits, and nothing returns to the CPU before the logits. This is read from the code;
  `GGML_SCHED_DEBUG` would confirm it.
- **Die overlap only at prefill.** With every GPU a Kepler, the dies work on consecutive batches at
  once, but only for batches of 32 tokens or more (`ggml-backend.cpp:1415-1419`, #617). At decode
  the dies take turns, and the idle die runs the clock filler.
- **A K80 kernel already waits on a host flag.** `k80_fill` spins on one thread on an `int` in
  `cudaHostAllocMapped` memory, read in place, until the host bumps it
  (`ml/backend/ggml/ggml/src/ggml-cuda/clock-k80.cu:8-16,24-29`, #587). It gates no compute.
- **CPU weights in plain memory.** CPU-resident weights come from `posix_memalign`, not pinned or
  mapped memory, and the Go engine does not map the model file (`llm/server.go:665-689`). Pinned
  memory backs only recurrent checkpoints (#684).
- **A thread pool per CPU split.** Go attaches no ggml thread pool, so each CPU graph compute
  creates and frees one (`ml/backend/ggml/ggml/src/ggml-cpu/ggml-cpu.c:3189-3194,3247-3249`). It
  starts only as many threads as the split's widest op uses (`ggml-cpu.c:2903`), and the token
  embedding's `GET_ROWS` uses one (`ggml-cpu.c:2266-2270`). So a model with every layer on the GPUs
  starts no worker threads per token, and one with CPU layers starts up to 7, once a token.
- **CPU dot products.** The build ships x86 variants up to `icelake` (AVX512-VBMI, AVX512-VNNI;
  `ml/backend/ggml/ggml/src/CMakeLists.txt:327-338`), and the loader picks the best one at run time. But
  the q4_K, q6_K and mxfp4 dot products have AVX2 and AVX code only, no AVX-512
  (`ggml-cpu/arch/x86/quants.c:799,1805,2187`). There is no repack and no OpenMP. The K80 host is an
  Intel i7-9700 with 8 cores, AVX2 and FMA, and no AVX-512 (`/proc/cpuinfo`).
- **CUDA graphs on the K80.** Kepler keeps graphs (`ggml-cuda.cu:3758-3767`, #573), one cached
  graph per CUDA backend; a batch over 1 token is not captured (`ggml-cuda.cu:3134-3140`).
- **Die-to-die copies** use `cudaMemcpyPeerAsync` with an event and a stream wait, no host sync
  (`ggml-cuda.cu:3060-3081`).
- **K80 kernels.** `mmvq-k80`, `mmid-k80`, `mmvf-k80` and the fused kernels listed in
  [ml/backend/ggml/README.md](../../ml/backend/ggml/README.md) are the K80's own tuned set.

## Verdict per row

| Strata row | ollama37 today | Verdict | Why, and what a port needs |
|---|---|---|---|
| PCIe share rule: copy some missed experts to the GPU, compute the rest on the CPU | Decode computes a CPU layer's experts on the CPU; prefill copies all routed experts | **strata37** | It needs #703's step 1 first, so a layer's experts and attention sit on different devices. The split is decided per layer from that layer's routing, in Strata's host loop. ollama37 can measure the two sides first: the CPU's expert rate and the PCIe copy rate on the K80 host |
| `resident_hits_plan`: the GPU plans its own cache hits | Not found | **strata37** | It belongs to the doorbell window and the expert cache of #703 |
| Doorbell window: GPU and CPU on one layer at once, inside one CUDA graph | Splits in sequence, a stream sync at each GPU-to-CPU hand-off | **strata37** | ggml's scheduler runs a backend's split to the end before the next starts; overlapping a CPU split with a GPU split of the same layer needs a decode loop built for it. It also needs #703's step 1: today no decode token hands work from GPU to CPU, so there is nothing to overlap. The K80 can host it: `k80_fill` shows a GPU spinning on a mapped host flag works under driver 470. Two K80 costs to measure: Kepler has no `__nanosleep`, so the spin re-reads host memory over PCIe in a tight loop (Strata's pause is empty below `sm_70`, `include/strata/kernels/dp4a.hpp:39-43`), and both dies share that link |
| `GraphRegistry`: record each layer's kernels once, replay them | CUDA graphs kept on for Kepler | **in ollama37** | #573 |
| `ExpertPool`: persistent CPU workers, lock-free claims | A thread pool created and freed per CPU split | **ollama37**, after #703's step 1 | ggml has a persistent thread pool (`ggml_threadpool_new`, `ggml_backend_cpu_set_threadpool`), which Go does not attach. Today a token starts at most 7 worker threads, once: about 0.1–0.2 ms at a typical 10–30 µs per Linux thread start (an estimate), against a token slowed by CPU layers. After step 1 a token runs one CPU split per CPU-expert layer, and the starts add up; attach the pool then |
| CPU expert kernel: AVX-512 VNNI dot products | AVX2 and AVX only for q4_K, q6_K, mxfp4 | **skip** | The K80 host's i7-9700 has AVX2 and FMA, no AVX-512. Strata's kernel is for its own 2-bit pack; the lessons that carry over are one shared activation conversion per layer and one reduction per row |
| Pipelined windows: card 0 starts window K+1 while card 1 checks window K | Dies take turns at decode | **strata37** | The next window is a guess that every draft is accepted; it needs drafting that pays (#705) and a per-die state restore on a miss. ggml computes one graph across the dies at a time. Strata keeps it off by default on NVIDIA |
| Per-card switch sets: a switch joins only when tokens stay identical and it is faster | The K80's own kernels, and the porting rules | **in ollama37** | [porting-k80.md](../porting-k80.md) and CI's `launches` and `throughput` tests hold the same discipline |

## What I did

- Read the scheduler, the CPU backend, the CUDA graph gates, the K80 clock filler and the CPU build
  variants, and checked the prefill-only overlap (`ggml-backend.cpp:1413-1420`), the blocking
  copy (`ggml-backend.cpp:1600-1610`), `k80_fill` (`clock-k80.cu`) and the per-call thread pool
  (`ggml-cpu.c:3180-3252`) by hand.
- Read Strata's `pcie_share_rule.hpp`, `device_hits_plan.hpp`, `verify.hpp`, `graph.hpp`,
  `include/strata/kernels/cpu/pool.hpp`, `include/strata/kernels/cpu/expert.hpp`, `nv_defaults.hpp`, its GPU wait kernels
  (`src/kernels/cuda/verify_kernels.cu:2718`) and [MULTI_GPU.md](https://github.com/Niko1221/Strata/blob/eb6613f/docs/MULTI_GPU.md).
- In a second pass, read the host CPU from `/proc/cpuinfo`, with no GPU call, and traced the layer
  order (`ml/backend/ggml/ggml.go:270-296`, `llm/server.go:1236-1262`) and the CPU split's thread count
  (`ggml-cpu.c:2266-2270,2903`).

## What I could not do

- Read the RAM speed, which needs root (`dmidecode`). The i7-9700 takes dual-channel DDR4-2666,
  about 42 GB/s at peak by Intel's spec, not measured.
- Time a decode step with CPU layers to see how much the stream syncs and the per-split thread
  pool cost.
- Measure the PCIe rate each die gets from pinned and from pageable host memory, or how much a
  spinning `k80_fill`-style wait slows the other die's copies.

## What still needs doing

1. Do #703's step 1 first: a layer's experts on the CPU and its attention on the GPU. Every row
   above needs that layout.
2. On that build, run a decode with `GGML_SCHED_DEBUG` to count the GPU-to-CPU hand-offs per
   token, and time a token with `OLLAMA_DEBUG=2` timestamps.
3. Attach a persistent ggml thread pool in `ml/backend/ggml/ggml.go` and benchmark decode on that
   setup by [porting-k80.md](../porting-k80.md).
4. Before any strata37 work, measure a spin-wait kernel's effect on the other die's PCIe copies.
