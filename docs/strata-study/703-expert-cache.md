# #703 — Keep the busiest experts on the GPU

ollama37 places a model by whole layers: a layer's experts always sit on the same device as its
attention, and no option moves them apart. On the four-die CI host every tested MoE model fits
in VRAM, so there is nothing to cache. The idea pays where a model outgrows VRAM, as a 35B MoE
does on one K80 board (24 GB): today whole layers then fall to the CPU, attention included.
Strata's study gives a path in three steps: move only the experts to the CPU (ollama37), keep a
ranked subset of them in VRAM (ollama37, with a custom ggml op), and swap that subset as the
conversation goes (strata37). Step 1's gain is what the CPU stops reading, above all attention at
long context, and on the K80 it needs a CUDA graph cache per split and a persistent CPU thread
pool to pay.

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

## Step 1, worked out

Moving only the experts to the CPU is a small change in ollama37, but on the K80 it brings three
costs, and the model files show that its gain comes from what the CPU stops reading, not from
VRAM. The figures below are estimates from GGUF tensor sizes and an assumed CPU read rate of about
30 GB/s; none is measured.

**What the model files say.** The expert tensors (`blk.N.ffn_*_exps*`) against the rest of each
layer, read from the GGUF headers of the models on the K80 host:

| Model | Size | Experts' share | Per layer: experts / rest | Experts used per token |
|---|--:|--:|--:|--:|
| `qwen3.6:35b`, `ornith-1.5:35b` | 20.2 GiB | 92 % | 466 / 23 MiB | 8 of 256 |
| `qwen4:35b-a3b` | 33.6 GiB, 13.8 GiB of it host tables | 56 % | 466 / 29 MiB | 8 of 256 |
| `flint-1.1` | 22.5 GiB | 95 % | 445 / 17 MiB | 6 of 256 |
| `gemma4:26b` | 15.8 GiB | 85 % | 456 / 57 MiB | 8 of 128 |
| `gpt-oss:20b` | 12.8 GiB | 74 % | 404 / 51 MiB | 4 of 32 |

- Moving a layer's experts frees nearly as much VRAM as moving the whole layer, so a 35B on one
  board sends about the same handful of layers off the GPU either way.
- What differs is the CPU's work per token for each such layer. A whole layer costs its 23 MiB of
  attention and shared weights, its routed experts (8/256 of 466 MiB, about 15 MiB), and attention
  over its KV cache: a qwen3.6 full-attention layer, every fourth layer, holds 2 KiB a token, so
  128 MiB at 64K. Experts only cost the 15 MiB.
- For scale: five qwen3.6 layers cost the CPU about 190 MiB a token today, plus 128–256 MiB of KV
  at 64K, so 10–15 ms; their experts alone cost about 75 MiB, 2.5 ms. Against a 48 ms token
  (ornith's 21 tok/s at 6K on three dies, #609), that is 18–27 % at 64K and about 8 % at a short
  context, before the costs below.

**How it fits ollama37.**

- *Placement:* one new case in the tensor switch (`ml/backend/ggml/ggml.go:381-427`) sends a chosen
  layer's `ffn_*_exps*` tensors to `cpuDeviceBufferType`. `createTensor` charges every tensor to
  its buffer type's `Weights[N]` (`ml/backend/ggml/ggml.go:354-360`), so the memory report needs no
  change.
- *Request:* the chosen layers travel beside `GPULayers` in `LoadRequest` (`llm/server.go:578-595`).
- *Planner:* `buildLayout` sums each layer's weights and cache over every device
  (`llm/server.go:1003-1011`), and `assignLayers` places whole layers. The server can sum each
  layer's expert bytes from the GGUF tensor table, then pick the smallest k for which every layer
  fits with the first k layers' experts on the CPU, and fall back to today's whole layers only if
  no k fits. A model that fits today is unchanged.
- *Decode:* the expert `MUL_MAT_ID`s run on the CPU by their weights (`ggml-backend.cpp:852-865`),
  and the expand passes (`ggml-backend.cpp:1006-1085`) give the ops between them to the CPU too.
  So each such layer runs GPU → CPU → GPU, two hand-offs, the first behind a stream sync
  (`ggml-backend.cpp:1600-1610`). This is read from the code; `GGML_SCHED_DEBUG` confirms it per
  model.
- *Prefill:* from 32 tokens, op offload moves each expert matmul to the first GPU holding layers
  (`ggml-backend.cpp:854-859`) and copies its routed experts every batch; a layer on the other die
  sends its activations there and back.

**Three K80 costs.**

1. *CUDA graphs.* ggml-cuda keeps one graph per die and turns graphs off for good after 4
   consecutive re-captures (`ggml-cuda.cu:3786-3792`). The die that holds the CPU-expert layers
   runs k + 1 GPU splits a token, so it loses its graph, which gave `qwen3.6:35b` and the ornith
   35B models +13 % decode (#577). llama.cpp `b12973`, which upstream ollama builds, caches a graph
   per split for this very case, keyed by the address of the graph's first node
   ([ggml-cuda.cu:877-901](https://github.com/ggml-org/llama.cpp/blob/b12973/ggml/src/ggml-cuda/ggml-cuda.cu#L877-L901),
   [:3132-3134](https://github.com/ggml-org/llama.cpp/blob/b12973/ggml/src/ggml-cuda/ggml-cuda.cu#L3132-L3134), [common.cuh:1458-1466](https://github.com/ggml-org/llama.cpp/blob/b12973/ggml/src/ggml-cuda/common.cuh#L1458-L1466)).
   That key relies on llama.cpp reusing one buffer for graph metadata. ollama37's Go engine
   allocates a fresh ggml context for every forward and frees it after
   (`ml/backend/ggml/ggml.go:800-819`), so its node addresses are not guaranteed to repeat. The
   port should keep a few graphs per die and pick the one whose saved node properties match, as
   today's one-graph check already compares them.
2. *Threads.* Each CPU split creates and frees its own thread pool (#704), so k layers start up to
   7k threads a token. #704's persistent pool removes that.
3. *Prefill copies* come from pageable memory (#706). Pinning the CPU-held experts speeds them.

So step 1 stays **ollama37**, but it pays only together with the per-split graph cache and the
persistent thread pool, and most at long context, where attention leaves the CPU.

## What I did

- Read ollama37's placement, offload, KV and host-table code, and checked the tensor switch
  (`ml/backend/ggml/ggml.go:412-421`), the offload rule (`ggml-backend.cpp:852-865`), the routed-expert copy
  (`ggml-backend.cpp:1540-1560`) and the host-weights note (`ml/device.go:188-193`) by hand.
- Read Strata's `expert_cache.hpp`, `auto_cache.hpp`, `adapt_*`, `foresight_swap.hpp`,
  `router_lookahead_v2.hpp`, `tail_skip_default.hpp`, `kv_lazy.hpp` and `ple_residency.hpp` at
  commit `eb6613f`.
- Read the earlier K80 studies #352, #609 and #628, and the tested-model list in
  [README.md](../../README.md), to find where a model outgrows VRAM.
- In a second pass, read the GGUF headers of six MoE models on the K80 host for their expert and
  attention sizes (file reads only), traced the planner (`llm/server.go:999-1105`), the
  scheduler's expand passes and the CUDA graph give-up rule, and read #577 and the CUDA graph
  patch on `ref/upstream-k80`. The host has 32 GB of RAM, enough for qwen4's 13.4 GiB table beside
  a few GiB of CPU experts.

## What I could not do

- Load a 35B MoE on two dies to see how many layers fall to the CPU and what decode speed it
  keeps: that needs the K80.
- Measure how often each expert is routed on real prompts, which sets the hit rate a VRAM subset
  would reach: that needs the model running on the GPU.
- Time today's whole-layer offload, so the estimates in "Step 1, worked out" are unchecked.

## What still needs doing

1. On two dies (one board), load `ornith-1.5:35b-64k` at an 8K and a 48K+ context, and record the
   layers on the CPU, decode tok/s and prefill tok/s; run `GGML_SCHED_DEBUG` once to see the
   splits. This is the baseline every step below has to beat.
2. Give the vendored ggml-cuda a cache of a few CUDA graphs per die, chosen by matching node
   properties rather than llama.cpp's first-node address, and check that today's models keep their
   decode speed and that lfm2.5 gains (#577).
3. Add the step-1 placement and planner with #704's persistent thread pool, and compare against
   the baseline at both contexts, by [porting-k80.md](../porting-k80.md).
4. Log each layer's routed experts over a few sessions to measure the hit rate a profile-ranked
   VRAM subset would reach. Strata reached 64 % with 4,105 slots on its model.
5. Only if step 4 shows a high hit rate, write the custom `MUL_MAT_ID` op for step 2.
6. For qwen4, measure the KV cache's share of VRAM at long context before porting KV streaming.
   By its GGUF header, its 10 QSA layers hold about 20 KiB of K and V a token (2 KV heads × 256,
   f16) plus the indexer's keys: about 1.3 GiB at 64K and 5 GiB at 256K, an estimate. So streaming
   matters only toward its 1M context, or from about 128K on one board.
