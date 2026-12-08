#include "common.cuh"

// Batch-1 q4_K (#563), q6_K (#567), and q5_1, q8_0 and MXFP4 (#580) mat-vec for Kepler. Kepler has no dp4a and
// converts int to float at 1/6 of its FP32 FMA rate, so this path decodes each quant to FP32 with bit operations
// instead.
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
