#pragma once

#include "common.cuh"

// Pascal (sm_61) dp4a fused batch-1 gate+up+GLU and MUL_MAT[_ID]+ADD[_ID] (#812).
// Returns the node-index delta to add to `i` (> 0 when fused, 0 when not matched).
int ggml_cuda_try_fuse_mmvq_sm61(
    ggml_backend_cuda_context * cuda_ctx,
    ggml_cgraph * cgraph,
    int i);
