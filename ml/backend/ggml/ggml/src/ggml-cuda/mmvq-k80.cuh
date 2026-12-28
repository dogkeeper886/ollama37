#pragma once
#include "common.cuh"

// IQ4_NL's 16 values (kvalues_iq4nl) plus 128, as the bytes of 4 words. For the 4 indices in the low 16 bits of
// sel, one 4-bit index each, it returns their 4 values plus 128 as bytes: a PRMT selects by the low 3 bits of
// an index, so one looks among values 0..7 and one among 8..15, and a third, on the bits one place down, turns
// bit 3 of each index into a byte mask that picks between them.
static __device__ __forceinline__ uint32_t k80_iq4nl_lookup4(const uint32_t sel) {
    const uint32_t lo = __byte_perm(0x3F2D1801u, 0x766A5D4Fu, sel); // -127 -104 -83 -65 | -49 -35 -22 -10
    const uint32_t hi = __byte_perm(0xA6998D81u, 0xF1D9C5B5u, sel); //    1   13  25  38 |  53  69  89 113
    const uint32_t m  = __byte_perm(0x00000000u, 0xFFFFFFFFu, sel >> 1);
    return (lo & ~m) | (hi & m);
}

// An integer below 2^23 placed in the mantissa of 2^23, minus 2^23: exact, with no int-to-float conversion.
static __device__ __forceinline__ float mmvq_k80_magic(const uint32_t bits) {
    return __int_as_float(0x4B000000u | bits) - 8388608.0f;
}

// Byte k of q placed in the mantissa of 2^23 by one PRMT (bytes: q.k, 0, 0, 0x4B), as a float: 2^23 + byte (#584).
template <int k>
static __device__ __forceinline__ float mmvq_k80_byte(const uint32_t q) {
    return __int_as_float(__byte_perm(q, 0x4B000000u, 0x7440 + k));
}

// The sum of 16 inputs, added in the order mmvq_k80_prep's shuffles add them, so the result is the same (#628).
static __device__ __forceinline__ float mmvq_k80_sum16(const float4 v[4]) {
    const float b0 = (v[0].x + v[2].x) + (v[1].x + v[3].x);
    const float b1 = (v[0].y + v[2].y) + (v[1].y + v[3].y);
    const float b2 = (v[0].z + v[2].z) + (v[1].z + v[3].z);
    const float b3 = (v[0].w + v[2].w) + (v[1].w + v[3].w);
    return (b0 + b2) + (b1 + b3);
}

// 4 bytes from a 2-byte-aligned address.
static __device__ __forceinline__ uint32_t mmvq_k80_ld4(const char * p) {
    const uint16_t * q = (const uint16_t *) p;
    return (uint32_t) __ldg(q) | ((uint32_t) __ldg(q + 1) << 16);
}

// 4 bits spread to bit 4 of 4 bytes: the 5th bit of 4 q5_1 values, placed above their nibbles.
static __device__ __forceinline__ uint32_t mmvq_k80_q5_1_high(const uint32_t bits) {
    return (bits * 0x02040810u) & 0x10101010u;
}

// 48 + v for the 4 MXFP4 values in the low 16 bits of q, as floats, each times its input, added to s.
static __device__ __forceinline__ float mmvq_k80_mxfp4_dot4(const uint32_t q, const float y0, const float y1,
        const float y2, const float y3, float s) {
    const uint32_t m    = __byte_perm(0x4C484440u, 0x70605850u, q);
    const uint32_t neg  = __byte_perm(0x00000000u, 0x7F7F7F7Fu, q >> 1);
    const uint32_t code = (m ^ neg) + (neg & 0x01010101u);
    s = fmaf(__int_as_float(__byte_perm(code, 0x42000000u, 0x7044)), y0, s);
    s = fmaf(__int_as_float(__byte_perm(code, 0x42000000u, 0x7144)), y1, s);
    s = fmaf(__int_as_float(__byte_perm(code, 0x42000000u, 0x7244)), y2, s);
    s = fmaf(__int_as_float(__byte_perm(code, 0x42000000u, 0x7344)), y3, s);
    return s;
}

// Batch-1 q4_K (#563), q6_K (#567), q5_1, q8_0 and MXFP4 (#580), and IQ4_NL mat-vec for Kepler. Kepler has no dp4a and
// converts int to float at 1/6 of its FP32 FMA rate, so this path decodes each quant to FP32 with bit operations
// instead.
bool ggml_cuda_should_use_mmvq_k80(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q_k80(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const float * bias = nullptr, int64_t bias_stride = 0, bool force_stage = false);

// The same kernels over MUL_MAT_ID's selected experts at batch 1 (#572).
bool ggml_cuda_should_use_mmvq_k80_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q_k80_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const float * bias = nullptr, int64_t bias_stride = 0, bool force_stage = false);

// K80 batch-1 fused gate+up+GLU (separate or concatenated, dense or MoE, with optional bias),
// fused MUL_MAT[_ID] + ADD[_ID], and shared-expert scalar gate+add (#746).
int ggml_cuda_try_fuse_mmvq_k80(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// q4_K and q6_K at batch 2-MMVQ_K80_MAX_NY, with the inputs staged in shared memory (#461).
static constexpr int MMVQ_K80_MAX_NY = 4;

// Batches up to ggml's MMVQ_MAX_BATCH_SIZE run as two of those launches. ggml's own mat-vec would take them and
// round the inputs to q8_1, so a few tokens per expert in a prefill would lose precision that 1-4 and 9+ keep.
static constexpr int MMVQ_K80_MAX_NY_SPLIT = 8;

bool ggml_cuda_should_use_mmvq_k80_ny(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q_k80_ny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
