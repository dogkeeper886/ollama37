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

// Batch-1 q4_K (#563), q6_K (#567), q5_1, q8_0 and MXFP4 (#580), and IQ4_NL mat-vec for Kepler. Kepler has no dp4a and
// converts int to float at 1/6 of its FP32 FMA rate, so this path decodes each quant to FP32 with bit operations
// instead. q5_1, q8_0, MXFP4 and IQ4_NL also take 2-8 tokens here, up to 4 per launch (MXFP4: 2), which reads each
// weight once for all of them (#664).
bool ggml_cuda_should_use_mmvq_k80(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q_k80(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// The same kernels over MUL_MAT_ID's selected experts at batch 1 (#572).
bool ggml_cuda_should_use_mmvq_k80_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q_k80_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

// q4_K and q6_K at batch 2-MMVQ_K80_MAX_NY, with the inputs staged in shared memory (#461).
static constexpr int MMVQ_K80_MAX_NY = 4;

// Batches up to ggml's MMVQ_MAX_BATCH_SIZE run as two of those launches. ggml's own mat-vec would take them and
// round the inputs to q8_1, so a few tokens per expert in a prefill would lose precision that 1-4 and 9+ keep.
static constexpr int MMVQ_K80_MAX_NY_SPLIT = 8;

bool ggml_cuda_should_use_mmvq_k80_ny(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q_k80_ny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
