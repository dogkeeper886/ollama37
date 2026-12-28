# ggml backend, and the K80 code in it

This folder holds the Go backend (`ggml.go`) and a vendored copy of ggml (`ggml/`). The
fork changes the copy to run on the Tesla K80 (Kepler, `sm_37`). This page maps those
changes. [docs/porting-k80.md](../../../docs/porting-k80.md) states the rules for adding one.

The kernels and the scheduler change apply to Kepler only (compute capability below 5.0).
Two changes reach further: the cuBLAS fallback covers every NVIDIA GPU before Volta, and
attention in query chunks runs wherever flash attention is off.

## K80 kernels, in `ggml/src/ggml-cuda/`

| File | What it does | Issues |
|---|---|---|
| `mmid-k80.cu` | Mixture-of-experts matmul at prefill: groups the (token, expert) pairs routed to one expert into 16- or 32-slot tiles | #583, #609, #687 |
| `mmvq-k80.cu` | Matrix-vector product for quantized weights at decode (including `GGML_TYPE_Q2_0`), expert routing for `MUL_MAT_ID`, and optional bias add; for q4_K and q6_K also at 2–4 tokens, reading each weight once for all of them, and at 5–8 tokens in two such passes, so their inputs stay FP32 | #563, #567, #572, #580, #584, #461, #639, #693, #746 |
| `mmvq-glu-k80.cu` | Fused batch-1 K80 `gate+up+GLU` (dense and MoE, separate or concatenated, with optional bias), `MUL_MAT[_ID]+ADD[_ID]`, and shared-expert scalar gate+add | #746 |
| `mmvf-k80.cu` | Matrix-vector product at decode for F16 matrices with 64, 128, 256 or 512 columns, such as the cache's keys | #565 |
| `gated-delta.cu` | The Gated DeltaNet recurrence as one op, for decode and for a batch of tokens at prefill, with fused K-head broadcast, decay prologue, and in-place state update | #571, #616, #687, #745 |
| `deltanet-k80.cu` | Fused DeltaNet SSM-conv history/state/SiLU, GDN prologue/repeat/state-cache, and gated RMSNorm graph matchers and kernels | #745 |
| `hc-combine-k80.cu` | qwen4's hyper-connection combine, the sublayer output added to each residual stream with its weight, in one launch where ggml runs five | #662 |
| `hc-mix-k80.cu` | qwen4's hyper-connection mix in two launches where ggml runs eight: the down projection's scale, split and SiLU in one, the streams' gated mean in the other | #662 |
| `inkling2.cu` | Fused CUDA kernels for Inkling-2 | #686 |
| `moe-weighted-reduction.cu` | Fused MoE weighted sum reduction | #686, #687 |
| `norm.cu`, `ssm-conv.cu` | Fused `l2_clip` and K80 `ssm-conv` paths | #686, #687 |
| `fwht.cu` | Fused sign and normalized Walsh-Hadamard transform (`GGML_OP_FWHT`) for `prism.hadamard` models | #693 |
| `qsa-k80.cu` | Qwen4 QSA fused indexer scoring (`GGML_OP_QSA_INDEX_SCORE`), top-k selection/mask scatter (`GGML_OP_QSA_SELECT`), and sparse indexed decode attention (`GGML_OP_QSA_ATTN`) | #744 |
| `clock-k80.cu` | Keeps an idle die's clock up between its turns at decode | #587 |
| `ggml-cuda.cu` | cuBLAS fallbacks (including >512 MiB F32 dequant chunking and batched F16×F32 attention) for GPUs before Volta, a faster K80 q4_K dequantize, attention for 2–4 query tokens through the 1-token kernels, pattern matchers and calls to the kernels above, and a count of the launches it dispatches, for CI's launch check (`GGML_CUDA_LAUNCH_COUNT`) | #585, #461, #660, #684, #685, #686, #687, #693 |

## K80 choices in Go and in ggml's scheduler

| Where | What it does | Issues |
|---|---|---|
| `ggml.go`, `attention` and `chunkedAttention` | Runs attention in query chunks (`OLLAMA_ATTN_CHUNK_MIB`), and groups the query heads that share a key/value head | #612, #615 |
| `ggml.go`, `keplerOnly` | Turns `groupHeads`, `gatedDeltaStep` and the dies overlap on when every GPU is Kepler | #571, #615, #617 |
| `ggml.go`, checkpoint D2H | Copies recurrent checkpoints asynchronously into pinned host RAM on each GPU's stream so multi-die prefill stays overlapped | #684 |
| `hadamard.go` | Reads `prism.hadamard` metadata, caches forward/inverse FWHT transforms, and permutes GDN V-heads | #693 |
| `ggml/src/ggml-backend.cpp`, `ggml-alloc.c` | Lets the dies work on consecutive prefill batches | #617 |
| `ggml/src/ggml-cpu/ops.cpp`, `gated_delta_step`, `fwht` | The CPU references for `gated-delta.cu` and `fwht.cu` | #571, #616, #693 |
| [`ml/device.go`](../../device.go), `FlashAttentionSupported` | Keeps flash attention off on the K80 | #347, #385 |

## Tests

`attention_chunk_test.go`, `gated_delta_test.go` and `hadamard_test.go` run on the CPU. CI's `models` and
`throughput` tests run the K80 kernels on a K80, and its `launches` test fails a model whose
GPU launches per decoded token grow, as they do when an edit turns a fused kernel off (see
[cicd/README.md](../../../cicd/README.md)).
