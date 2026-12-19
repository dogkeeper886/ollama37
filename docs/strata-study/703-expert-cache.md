# #703 — Keep the busiest experts on the GPU

ollama37 places a model by whole layers: a layer's experts always sit on the same device as its
attention, and no option moves them apart. On the four-die CI host every tested MoE model fits
in VRAM, so there is nothing to cache. The idea pays where a model outgrows VRAM, as a 35B MoE
does on one K80 board (24 GB): today whole layers then fall to the CPU, attention included.
Strata's study gives a path in three steps: move only the experts to the CPU (ollama37), keep a
ranked subset of them in VRAM (ollama37, with a custom ggml op), and swap that subset as the
conversation goes (strata37).

## What ollama37 does today

- **Engine.** Most MoE models run on the Go engine: qwen3moe, qwen35moe, qwen3next, qwen4exp,
  gpt-oss, gemma4, llama4, flint, inkling2_loop and k2-horizon (`fs/ggml/ggml.go:246-265`).
  deepseek2 and mixtral-style models run on the llama.cpp runner (`model/models/llama/model.go:36-38`).
- **Placement by layer.** The tensor switch puts every tensor named `blk.N.*` on layer N's device
  (`ml/backend/ggml/ggml.go:412-421`), so `ffn_*_exps` follows the layer's attention. The server
  picks the layers per device (`llm/server.go:999-1103`) and fills the GPUs from the last layer
  (`llm/server.go:1240`). No API option or environment variable places a single tensor; the
  llama.cpp path has `tensor_buft_overrides`, but Go never sets it (`llama/llama.go:290-297`).
- **Experts of a CPU layer.** At decode they run on the CPU. A batch of 32 tokens or more moves
  the `MUL_MAT_ID` to the GPU: the scheduler reads the routing ids back with a sync, then copies
  only the routed experts, again for every batch (`ml/backend/ggml/ggml/src/ggml-backend.cpp:852-865,1540-1598`).
- **No expert statistics, cache or prefetch** anywhere in the repo.
- **KV cache** lives on its layer's device (`kvcache/causal.go:862-874`) and is f16 on the K80,
  because a quantized cache needs flash attention, which is off there (`ml/device.go:443-465`,
  `llm/server.go:350-365`).
- **Host tables.** qwen4's 13.4 GiB n-gram table and the per-layer embeddings of gemma4 and
  gemma3n stay in host RAM, and their lookup runs on the CPU (`ml/backend/ggml/ggml.go:392-394`,
  `ml/device.go:190-192`).
- **Sparse attention.** `qwen4:35b-a3b` reads only the KV blocks an indexer scores highest
  (QSA, `model/models/qwen35/qwen4.go:21,306-308`), the same attention Strata streams.

## Verdict per row

| Strata row | ollama37 today | Verdict | Why, and what a port needs |
|---|---|---|---|
| `ExpertCache`: a profile-ranked set of experts in VRAM | Whole layers per device | **ollama37**, in two steps | Step 1: a placement rule that keeps every layer's attention and dense weights on the GPU and puts the experts of chosen layers on the CPU, as llama.cpp's `--n-cpu-moe` does. It changes the tensor switch (`ml/backend/ggml/ggml.go:381-427`) and the fit loop (`llm/server.go`), and prefill already copies routed experts to the GPU. Step 2: a profile-ranked subset per layer in VRAM. ggml's `MUL_MAT_ID` takes one weight tensor, so this needs a custom op that computes resident experts from GPU slots and skips them on the CPU side, a vendored-ggml change like `mmid-k80.cu` |
| `--expert-cache auto`: size the cache from what is really free | A Fit → Alloc → Commit loop measures real allocations | **in ollama37** | `llm/server.go:780-956` already sizes by measurement with a backoff; a cache from step 2 would size inside the same loop |
| Adaptive tier: swap in the experts this conversation uses | Not found | **strata37** | Counting routing per conversation and remapping slots between tokens needs a host loop that sees each layer's routing at decode. Strata has one because its CPU pool computes the misses; ollama37 runs a token as one graph and never reads the routing ids at decode |
| Async adaptive tier | Not found | **strata37** | It builds on the adaptive tier |
| Foresight swap: spare slots refilled with experts that just missed | Not found | **strata37** | The host pool decides per layer who computes each expert; it needs the same host loop |
| `RouterLookahead`: predict layers L+1 and L+2's routing | Not found | **strata37** | It only feeds the foresight slots and SSD page warming |
| Route tail skip: drop low-rank missed experts | Not found | **skip** | It changes the output, and Strata turned it off by default in engine 0.1.63 |
| KV streaming `--kv-resident` + `kv_lazy` | KV on its layer's device, f16 | **ollama37** for qwen4's QSA layers; **skip** for dense attention | QSA reads only the blocks its indexer picks, so cold blocks can wait in pinned RAM and the GPU reads them over PCIe when picked. A dense-attention model reads every cell on every token, so streaming would read the whole cache over PCIe each token. Strata's 8-bit default needs a quantized cache without flash attention, which ollama37 does not have on the K80 |
| `PleTable`: the n-gram table on the SSD | qwen4's table in host RAM, looked up on the CPU | **in ollama37** (RAM); **skip** the SSD tier | RAM already keeps the table off the GPU. Direct SSD reads matter only on a host whose RAM cannot hold 13.4 GiB beside the weights |

## What I did

- Read ollama37's placement, offload, KV and host-table code, and checked the tensor switch
  (`ml/backend/ggml/ggml.go:412-421`), the offload rule (`ggml-backend.cpp:852-865`), the routed-expert copy
  (`ggml-backend.cpp:1540-1560`) and the host-weights note (`ml/device.go:188-193`) by hand.
- Read Strata's `expert_cache.hpp`, `auto_cache.hpp`, `adapt_*`, `foresight_swap.hpp`,
  `router_lookahead_v2.hpp`, `tail_skip_default.hpp`, `kv_lazy.hpp` and `ple_residency.hpp` at
  commit `eb6613f`.
- Read the earlier K80 studies #352, #609 and #628, and the tested-model list in
  [README.md](../../README.md), to find where a model outgrows VRAM.

## What I could not do

- Load a 35B MoE on two dies to see how many layers fall to the CPU and what decode speed it
  keeps: that needs the K80.
- Measure how often each expert is routed on real prompts, which sets the hit rate a VRAM subset
  would reach: that needs the model running on the GPU.
- Read the K80 host's RAM size, which decides whether the 13.4 GiB table and a CPU expert copy fit
  together.

## What still needs doing

1. On two dies (one board), load `qwen3.6:35b` or `qwen4:35b-a3b` with a long context, and record
   the layers on the CPU, decode tok/s and prefill tok/s. This is the baseline every step below
   has to beat.
2. Add the step-1 placement (experts of chosen layers on the CPU, attention on the GPU) and
   compare on the same setup, by [porting-k80.md](../porting-k80.md).
3. Log each layer's routed experts over a few sessions to measure the hit rate a profile-ranked
   VRAM subset would reach. Strata reached 64 % with 4,105 slots on its model.
4. Only if step 3 shows a high hit rate, write the custom `MUL_MAT_ID` op for step 2.
5. For qwen4, measure the KV cache's share of VRAM at long context before porting KV streaming.
