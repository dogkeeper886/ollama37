#pragma once

#include "common.cuh"

// Qwen Sparse Attention (QSA) fused indexer and sparse-KV decode attention (#744).
bool ggml_cuda_qsa_index_score_supported(const ggml_tensor * op);
void ggml_cuda_op_qsa_index_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_qsa_select_supported(const ggml_tensor * op);
void ggml_cuda_op_qsa_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_qsa_attn_supported(const ggml_tensor * op);
void ggml_cuda_op_qsa_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
