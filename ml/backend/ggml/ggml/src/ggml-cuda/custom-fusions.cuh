#pragma once

#include "arch-caps.cuh"

// Try ollama37 custom fused CUDA paths starting at cgraph->nodes[i].
// Returns the node-index delta to add to `i` (> 0 when fused, 0 when not matched).
int ggml_cuda_try_custom_fusions(
    ggml_backend_cuda_context * cuda_ctx,
    ggml_cgraph * cgraph,
    int i,
    const ggml_cuda_arch_caps & caps);
