# #706 — Let many prompt tokens share each streamed expert

Strata's large prompt chunks pay because they share each expert copied over PCIe among many tokens;
on cards that hold every expert, its larger chunks measured flat (`include/strata/core/nv_chunk.hpp`).
On the K80 the tested MoE models sit wholly in VRAM, so the gain there comes from another place: a
larger batch gives each expert more tokens, and `mmid-k80`'s tiles run fuller. ollama37 already
takes that step (1,024-token batches for MoE models) and its prefix cache matches Strata's. The
streaming rows matter only where experts sit on the CPU, as on one K80 board; there ollama37 copies
them blocking from pageable memory, and two fixes fit in ollama37.

## What ollama37 does today

- **Batch.** `num_batch` defaults to 512 (`api/types.go:855`) and is raised to 1,024 for qwen35moe,
  gemma4, flint, qwen4exp and gpt-oss while chunked attention is on, which it is by default
  (`llm/server.go:303-311`; measured +10 % on `ornith-1.5:35b`, +6 % on flint and qwen4 at 7K, and
  +14–21 % on `gpt-oss:20b`, #609, #687). A batch is one graph; the Go engine has no micro-batch.
  Memory limits the batch: the worst-case graph is reserved on every die
  (`runner/ollamarunner/runner.go:1322-1451`, `llm/server.go:1064`).
- **MoE prefill kernel.** `mmid-k80` plans the routing on the GPU and packs each expert's tokens
  into 16- or 32-slot tiles; it runs from 64 tokens, 128 for q6_K
  (`ml/backend/ggml/ggml/src/ggml-cuda/mmid-k80.cu:405-418,438-491`). At a 256-token batch each
  expert got about 8 tokens a matmul, so the tiles ran half empty (#609). Other types fall back to a
  per-expert loop with a host sync (`ggml-cuda.cu:2581-2662`). MMQ is off on `sm_37`; dense weights
  are dequantized to FP32 for `cublasSgemm`.
- **Experts on the CPU at prefill.** For a batch of 32 tokens or more, the scheduler moves the
  `MUL_MAT_ID` to the GPU, reads the routing ids back with a sync, and copies the union of the
  routed experts for every batch and layer (`ml/backend/ggml/ggml/src/ggml-backend.cpp:852-865,1540-1598`).
  The source is plain pageable memory, there is no copy stream, and nothing stays on the GPU
  between batches.
- **What overlaps.** The dies work on consecutive batches (#617), and the runner builds batch N+1
  while batch N computes (`runner/ollamarunner/runner.go:503-530`). Weight copies do not overlap compute.
- **Prefix cache.** An exact token prefix is reused (`runner/ollamarunner/cache.go:361-377`); a
  slot about to lose 1,024 tokens or more is saved to host RAM first, within `OLLAMA_CACHE_RAM`,
  4 GiB by default (`runner/ollamarunner/cache.go:48-55,280-359`, #608). Recurrent models keep 24 checkpoints at least
  1,664 tokens apart, plus prompt-end ones (`kvcache/recurrent.go:14-22`).
- **Measuring.** `cicd/tests/throughput.ts` takes `--num-batch` and `--num-ctx`; its prefill rate
  is valid only without a cache hit (`cicd/tests/lib/ollama.ts:169-171`).

## Verdict per row

| Strata row | ollama37 today | Verdict | Why, and what a port needs |
|---|---|---|---|
| Prompt chunks of 8K–32K tokens, grouped by expert | 1,024-token batches for MoE, `mmid-k80` groups by expert | **in ollama37**; a larger batch is **ollama37** tuning | Strata's chunk gain is in the streaming, which the K80 does not do for models in VRAM. What can still pay is tile fill: a sweep of 1,024 against 2,048 and 4,096, with `mmid-k80` tiles widened to 64 slots as #609 proposed, priced in VRAM per die |
| `PinnedRing` + copy stream: stream the next layer's experts while attention runs | Blocking copies from pageable memory, no copy stream | **ollama37**, for CPU-resident experts only | Two steps. First, allocate CPU-layer weights in pinned memory, which the llama.cpp runner already does with mmap off (`llama/llama.cpp/src/llama-model.cpp:329-343`), so the copy stops blocking the host. Second, in the vendored scheduler, copy the next layer's experts on a second stream with an event, before its routing is known; at a large batch the union covers most experts anyway |
| CPU prompt share: the CPU computes experts that few tokens route to | Not found | **skip** with experts in VRAM; **strata37** with experts on the CPU | Strata arms it only when the GPU cache misses experts. Splitting one `MUL_MAT_ID` between CPU and GPU by token count needs a custom op and a host thread that runs beside the GPU, which ggml's scheduler does not have (#704) |
| Wave planner: order which experts to fetch from the SSD | Not found | **skip** | ollama37 has no SSD tier; the Go engine reads every weight into RAM at load |
| `kv_host_dma`: new KV entries to RAM in one DMA | KV on the GPU | **ollama37** only together with #703's KV streaming for qwen4 | It exists to feed a host copy of the KV cache |
| Fused int8 prompt experts | `mmid-k80` on FP32 | **in ollama37** (`mmid-k80`); **skip** the int8 path | The K80 has no `__dp4a`, and its FP32 units are its strength (#583, #609) |
| Conversation cache: reuse a shared prefix's state | Exact-prefix reuse, a host-RAM tier, recurrent checkpoints | **in ollama37** | #608 and #684 built it |
| Batched DMA: many copies in one call | Contiguous runs of routed experts merged into one copy each | **skip** | `cudaMemcpyBatchAsync` needs CUDA 12.8; the run merging in `ggml-backend.cpp:1561-1598` already cuts the calls |

## What I did

- Read ollama37's batch sizing, prefill kernels, op offload, copy paths, prefix cache and
  checkpoints, and checked the MoE batch rule (`llm/server.go:303-311`), the `mmid-k80` thresholds
  (`mmid-k80.cu:405-418`) and the checkpoint spacing (`kvcache/recurrent.go:14-22`) by hand.
- Read Strata's `include/strata/prefill/prefill.hpp`, `nv_chunk.hpp`, `pinned_ring.hpp`, `moe_wave_plan.hpp`,
  `kv_host_dma.hpp`, `conversation_cache.hpp`, `dma_batch.hpp` and the CPU-share rows of its
  `docs/DETAILS.md` at commit `eb6613f`.
- Read #609's prefill study to tie the batch size to `mmid-k80`'s tile fill.

## What I could not do

- Sweep `num_batch` on the K80, or measure the VRAM each larger batch takes per die.
- Time the routed-expert copy at prefill on a setup with CPU layers, or measure the PCIe rate from
  pinned against pageable memory.
- Count tokens per expert at each batch size on real prompts, which sets how full the tiles run.

## What still needs doing

1. Sweep `num_batch` 1,024, 2,048 and 4,096 with `cicd/tests/throughput.ts --num-batch` on
   `qwen3.6:35b`, `ornith-1.5:35b` and `gemma4:26b` at 8K–32K prompts, recording prefill tok/s and
   VRAM per die, with no cache hit.
2. If 2,048 wins, try `GGML_K80_MMID_SLOTS=64` on top of it, and keep the pair only if it beats
   `main` by [porting-k80.md](../porting-k80.md).
3. On two dies with CPU layers, run a long prompt with `GGML_SCHED_DEBUG` to confirm the expert
   offload, and time the copies' share of prefill.
4. If the copies matter, allocate CPU-layer weights in pinned memory and benchmark; then, only if
   copies still dominate, add the next-layer copy stream.
