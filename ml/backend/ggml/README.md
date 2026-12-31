# ggml backend, and the custom CUDA/CPU paths in it

This folder holds the Go backend (`ggml.go`) and a vendored copy of ggml (`ggml/`). The
fork tunes this copy for CUDA 11.4 GPUs across Tesla K80 (`sm_37`), Pascal (`sm_61`),
Ampere (`sm_86`), and mixed-GPU rigs. This page maps those changes.
[docs/porting-k80.md](../../../docs/porting-k80.md) states the hardware-first rules for adding one.

Kepler-only quantized GEMV/GEMM kernels (`mmvq-k80.cu`, `mmid-k80.cu`, quantized `mmvq-glu-k80.cu`)
and `clock-k80.cu` apply to Kepler (`cc < 500`) only. Pre-Volta decode attention (`mmvf-k80.cu`, `#784`),
pure-FP32 graph fusions (`hc-combine-k80.cu`, `hc-mix-k80.cu`, `deltanet-k80.cu`, `qsa-k80.cu`,
`inkling2.cu`, `moe-weighted-reduction.cu`, shared-gate add in `mmvq-glu-k80.cu` `#786`), quantized
KV FlashAttention (`#788`), per-split CUDA graphs (`#793`), and dynamic MoE expert caching / streamed
prefill (`#780`, `#787`, `#799`, `#802`) span multiple NVIDIA architectures.

## Custom CUDA kernels, in `ggml/src/ggml-cuda/`

| File | Scope | What it does | Issues |
|---|---|---|---|
| `mmid-k80.cu` | `sm_37` (`cc < 500`) | Mixture-of-experts matmul at prefill: groups the (token, expert) pairs routed to one expert into 16- or 32-slot tiles | #583, #609, #687 |
| `mmvq-k80.cu` | `sm_37` (`cc < 500`) | Matrix-vector product for quantized weights at decode (including `GGML_TYPE_Q2_0`), expert routing for `MUL_MAT_ID`, and optional bias add; for q4_K and q6_K also at 2–4 tokens, reading each weight once for all of them, and at 5–8 tokens in two such passes, so their inputs stay FP32 | #563, #567, #572, #580, #584, #461, #639, #693, #746 |
| `mmvq-glu-k80.cu` | `sm_37` (quantized); all NVIDIA (shared gate+add) | Fused batch-1 `gate+up+GLU` (dense and MoE, separate or concatenated, with optional bias), `MUL_MAT[_ID]+ADD[_ID]` (`cc < 500`), and pure-FP32 shared-expert scalar gate+add (all NVIDIA) | #746, #786 |
| `mmvf-k80.cu` | pre-Volta (`cc < 700`) | Matrix-vector product at decode for F16 matrices with 64, 128, 256 or 512 columns (`K*Q` and `V*P` when FA is off) | #565, #784 |
| `gated-delta.cu` | all NVIDIA | The Gated DeltaNet recurrence as one op, for decode and for a batch of tokens at prefill, with fused K-head broadcast, decay prologue, and in-place state update | #571, #616, #687, #745 |
| `deltanet-k80.cu` | all NVIDIA | Fused DeltaNet SSM-conv history/state/SiLU, GDN prologue/repeat/state-cache, and gated RMSNorm graph matchers and kernels | #745 |
| `hc-combine-k80.cu` | all NVIDIA | qwen4's hyper-connection combine, the sublayer output added to each residual stream with its weight, in one launch where ggml runs five | #662 |
| `hc-mix-k80.cu` | all NVIDIA | qwen4's hyper-connection mix in two launches where ggml runs eight: the down projection's scale, split and SiLU in one, the streams' gated mean in the other | #662, #786 |
| `inkling2.cu` | all NVIDIA | Fused CUDA kernels for Inkling-2 | #686 |
| `moe-weighted-reduction.cu` | all NVIDIA | Fused MoE weighted sum reduction | #686, #687 |
| `norm.cu`, `ssm-conv.cu` | all NVIDIA | Fused `l2_clip` and `ssm-conv` paths | #686, #687 |
| `fwht.cu` | all NVIDIA | Fused sign and normalized Walsh-Hadamard transform (`GGML_OP_FWHT`) for `prism.hadamard` models | #693 |
| `qsa-k80.cu` | all NVIDIA | Qwen4 QSA fused indexer scoring (`GGML_OP_QSA_INDEX_SCORE`), top-k selection/mask scatter (`GGML_OP_QSA_SELECT`), and sparse indexed decode attention (`GGML_OP_QSA_ATTN`) | #744 |
| `clock-k80.cu` | `sm_37` (`cc < 500`) | Keeps an idle K80 die's Autoboost clock up between its turns at decode | #587 |
| `ggml-cuda.cu` | multi-arch | Pre-Volta cuBLAS fallbacks (including >512 MiB F32 dequant chunking and batched F16×F32 attention), K80 q4_K dequantize, per-split `cuda_graphs` map (`#793`), async `#787`/`#802` MoE H2D copy/prefill ring hooks, fusion dispatch, and `GGML_CUDA_LAUNCH_COUNT` | #585, #461, #660, #684, #685, #686, #687, #693, #787, #793, #802 |

## Runtime choices in Go and in ggml's scheduler

| Where | What it does | Issues |
|---|---|---|
| `ggml.go`, `attention` and `chunkedAttention` | Runs attention in query chunks (`OLLAMA_ATTN_CHUNK_MIB`), and groups the query heads that share a key/value head (`groupHeads: allCUDA`) | #612, #615, #752 |
| `ggml.go`, `gatedDeltaStep` and overlap | Enables `gatedDeltaStep` on `allCUDA` and multi-GPU prefill batch overlap (`ggml_backend_sched_set_overlap`) when `hasKepler \|\| len(gpus) > 1` | #571, #617, #752 |
| `ggml.go`, `moe_cache.{h,c,go}` | Dynamic per-expert GPU LRU slab (`#780`), async H2D SharedMLP overlap + Pass-2 slab growth (`#787`), Kepler-only auto-disable policy (`#799`), and idle-slab double-buffered GPU prefill ring (`#802`) | #780, #787, #799, #802 |
| `ggml.go`, `threadpool.go`, `CMakeLists.txt` | Persistent `ggml_threadpool` per CPU backend (`#793`), `-Bsymbolic` dynamic backend linking, pinned `CUDA_Host` CPU sched buffer, and AVX2 `q6_K` GEMV (`#795`) | #793, #795 |
| `ggml.go`, checkpoint D2H | Copies recurrent checkpoints asynchronously into pinned host RAM on each GPU's stream so multi-die prefill stays overlapped | #684 |
| `hadamard.go` | Reads `prism.hadamard` metadata, caches forward/inverse FWHT transforms, and permutes GDN V-heads | #693 |
| `ggml/src/ggml-backend.cpp`, `ggml-alloc.c` | Lets multi-GPU dies work on consecutive prefill batches | #617 |
| `ggml/src/ggml-cpu/ops.cpp`, `gated_delta_step`, `fwht` | The CPU references for `gated-delta.cu` and `fwht.cu` | #571, #616, #693 |
| [`ml/device.go`](../../device.go), `FlashAttentionSupported` | Keeps default `f16` flash attention off on pre-Volta while unlocking opt-in `q8_0`/`q4_0` KV FA on `sm_37`/`sm_61` | #347, #385, #788 |

## Tests

`attention_chunk_test.go`, `gated_delta_test.go` and `hadamard_test.go` run on the CPU. CI's `models` and
`throughput` tests run the K80 kernels on a K80, and its `launches` test fails a model whose
GPU launches per decoded token grow, as they do when an edit turns a fused kernel off (see
[cicd/README.md](../../../cicd/README.md)).
