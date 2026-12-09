#pragma once

#include "common.cuh"

// qwen4's hyper-connection combine on Kepler (#662): residual + repeat(out) * (scale*sigmoid(inject) + bias) in one
// launch, where ggml runs the repeat, sigmoid, scale, multiply and add as five kernels. Nodes i..i+5 of the graph
// are REPEAT, UNARY (sigmoid), SCALE, RESHAPE, MUL and ADD, as qwen4's hcCombine builds them.
bool ggml_cuda_should_fuse_hc_combine_k80(const ggml_cgraph * cgraph, int i, int cc);

void ggml_cuda_op_hc_combine_k80(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
