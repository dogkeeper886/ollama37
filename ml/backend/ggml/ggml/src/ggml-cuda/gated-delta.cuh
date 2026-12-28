#pragma once
#include "common.cuh"

// Optional overrides when the DeltaNet graph matcher absorbs Repeat4D(q/k),
// the softplus decay gate prologue (ADD+SOFTPLUS+MUL), and/or the trailing state CPY (#745).
struct ggml_cuda_gdn_fused_args {
    const float * q         = nullptr; // [D, hk, T, S] (defaults to step->src[0])
    const float * k         = nullptr; // [D, hk, T, S] (defaults to step->src[1])
    int           hk        = 0;       // K/Q head count (0 -> H)
    bool          reordered = false;   // true: k_head = h % hk, false: k_head = h / (H / hk)

    // When alpha != nullptr, compute g = softplus(alpha + dt) * ssm_a in registers instead of reading step->src[3].
    const float * alpha     = nullptr; // [H, T, S] contiguous F32
    const float * dt        = nullptr; // [H] contiguous F32
    const float * ssm_a     = nullptr; // [H] contiguous F32

    // When state_dst != nullptr, write updated state directly to state_dst (may equal state->data in place).
    float *       state_dst = nullptr;
};

bool ggml_cuda_gated_delta_step_supported(const ggml_tensor * dst);
void ggml_cuda_op_gated_delta_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_gated_delta_step_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gdn_fused_args & fused);
