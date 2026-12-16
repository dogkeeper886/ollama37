#pragma once

#include "common.cuh"

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst);

int ggml_cuda_try_fuse_moe_weighted_reduction(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int node_idx);
