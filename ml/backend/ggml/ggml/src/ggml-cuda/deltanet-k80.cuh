#pragma once
#include "common.cuh"

// Fused DeltaNet / SSM-conv graph matchers and kernels for K80 (#745):
//   1. SSM-conv history + state update + conv + SiLU (eliminates CONCAT, CONT, CPY)
//   2. GatedDeltaStep + Repeat4D(q/k) + gate prologue (ADD+SOFTPLUS+MUL) + state CPY (in-place)
//   3. Gated RMSNorm (RMS_NORM + MUL(w) + UNARY(SILU|SIGMOID)(z) + MUL)
int ggml_cuda_try_fuse_deltanet_k80(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);
