#pragma once

#include "common.cuh"

// Host-side capability descriptor for ollama37 custom CUDA paths (#810).
// Callers query hardware capabilities instead of scattering raw `cc < 500` checks.
struct ggml_cuda_arch_caps {
    int  cc;
    bool is_nvidia;
    bool is_kepler;            // NVIDIA sm_3x (cc < 500): FP32-only, no __dp4a, no fast FP16
    bool is_pre_volta;         // NVIDIA cc < 700 (Kepler/Maxwell/Pascal): no Tensor Cores
    bool has_dp4a;             // NVIDIA cc >= 610 (sm_61+): 4-way INT8 __dp4a
    bool has_fast_fp16;        // fast FP16 hardware (false on sm_37 and sm_61)
    bool has_tensor_cores;     // NVIDIA cc >= 700 (Volta/Turing/Ampere+)
    bool supports_cuda_graphs; // per-split CUDA graph capture/replay enabled
};

static inline ggml_cuda_arch_caps ggml_cuda_get_arch_caps(const int cc) {
    ggml_cuda_arch_caps caps{};
    caps.cc               = cc;
    caps.is_nvidia        = GGML_CUDA_CC_IS_NVIDIA(cc);
    caps.is_kepler        = caps.is_nvidia && cc < 500;
    caps.is_pre_volta     = caps.is_nvidia && cc < GGML_CUDA_CC_VOLTA;
    caps.has_dp4a         = caps.is_nvidia && cc >= GGML_CUDA_CC_DP4A;
    caps.has_fast_fp16    = fast_fp16_hardware_available(cc);
    caps.has_tensor_cores = caps.is_nvidia && cc >= GGML_CUDA_CC_VOLTA;
    // Behavior-preserving in #810: Kepler (#573), Ampere+, and non-NVIDIA keep CUDA graphs.
    caps.supports_cuda_graphs = !caps.is_nvidia || caps.is_kepler || cc >= GGML_CUDA_CC_AMPERE;
    return caps;
}
