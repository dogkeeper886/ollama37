#include "mmvq-glu-sm61.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

// Pascal (sm_61) dp4a fused batch-1 kernels (#812):
//   - Pattern A: separate MUL_MAT[_ID] (+ opt bias) x2 + GLU -> 1 quantize + 1 fused dp4a kernel
//   - Pattern B: concatenated gate_up MUL_MAT[_ID] (+ [VIEW, VIEW]) + GLU -> 1 quantize + 1 fused dp4a kernel
//   - Pattern C: standalone MUL_MAT + ADD or MUL_MAT_ID + ADD_ID -> 1 quantize + 1 fused dp4a kernel
// Reuses vecdotq.cuh __dp4a dot products and quantizes shared src1 to q8_1 once,
// eliminating duplicate src1 quantization, intermediate gate/up VRAM writes/reads, and 1-3 launches per FFN.

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
typedef float (*sm61_vec_dot_q_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ sm61_vec_dot_q_t sm61_get_vec_dot_q(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:   return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:   return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:   return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:   return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:   return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:  return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_Q2_K:   return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:   return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:   return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:   return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:   return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ4_NL: return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS: return vec_dot_iq4_xs_q8_1;
        default:               return nullptr;
    }
}

static constexpr __device__ int sm61_get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:   return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:   return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:   return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:   return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:   return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:  return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:   return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:   return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:   return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:   return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:   return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL: return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS: return VDR_IQ4_XS_Q8_1_MMVQ;
        default:               return 1;
    }
}
#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A

static inline bool sm61_supported_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
static __device__ __forceinline__ float sm61_glu_apply(
        const int glu_op, const float g, const float u, const float alpha, const float limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:
            return (g / (1.0f + expf(-g))) * u;
        case GGML_GLU_OP_GEGLU:
            return (0.5f * g * (1.0f + tanhf(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g)))) * u;
        case GGML_GLU_OP_GEGLU_ERF:
            return (0.5f * g * (1.0f + erff(g * 0.70710678118654752440f))) * u;
        case GGML_GLU_OP_GEGLU_QUICK:
            return (g * (1.0f / (1.0f + expf(-1.702f * g)))) * u;
        case GGML_GLU_OP_REGLU:
            return fmaxf(g, 0.0f) * u;
        case GGML_GLU_OP_SWIGLU_OAI: {
            const float xi = fminf(g, limit);
            const float gi = fmaxf(fminf(u, limit), -limit);
            return (xi / (1.0f + expf(-xi * alpha))) * (1.0f + gi);
        }
        default:
            return 0.0f;
    }
}
#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A

struct sm61_glu_params {
    const int32_t * ids;
    size_t          stride_channel_x_bytes;
    int             ny;
    int64_t         stride_channel_y;
    int64_t         stride_channel_dst;
    const float *   bias_g;
    int64_t         stride_bias_g;
    const float *   bias_u;
    int64_t         stride_bias_u;
    int             glu_op;
    float           alpha;
    float           limit;
};

static constexpr int SM61_MMVQ_NWARPS = 4;

template <ggml_type type>
__launch_bounds__(SM61_MMVQ_NWARPS * WARP_SIZE, 1)
static __global__ void mul_mat_vec_q_glu_sm61(
        const void * __restrict__ vx_g,
        const void * __restrict__ vx_u,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols_x,
        const int stride_row_x,
        const sm61_glu_params p) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = sm61_get_vdr_mmvq(type);
    constexpr sm61_vec_dot_q_t vec_dot_q_cuda = sm61_get_vec_dot_q(type);

    const int tid  = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int row0 = blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * SM61_MMVQ_NWARPS * WARP_SIZE / qi;

    const int channel_dst = blockIdx.y;
    const int channel_x   = p.ids ? p.ids[channel_dst] : 0;
    if (channel_x < 0) {
        return;
    }
    const int channel_y   = (p.ids && p.ny > 1) ? (channel_dst % p.ny) : 0;

    const char * xg_e = (const char *) vx_g + (size_t) channel_x * p.stride_channel_x_bytes;
    const char * xu_e = (const char *) vx_u + (size_t) channel_x * p.stride_channel_x_bytes;
    const block_q8_1 * y = ((const block_q8_1 *) vy) + (size_t) channel_y * p.stride_channel_y;
    const int kbx_offset = row0 * stride_row_x;

    float tmp_g = 0.0f;
    float tmp_u = 0.0f;

    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
        const block_q8_1 * y_blk = &y[kby];

        tmp_g += vec_dot_q_cuda(xg_e, y_blk, kbx_offset + kbx, kqs);
        tmp_u += vec_dot_q_cuda(xu_e, y_blk, kbx_offset + kbx, kqs);
    }

    __shared__ float tmp_shared[SM61_MMVQ_NWARPS - 1][2][WARP_SIZE];
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][0][threadIdx.x] = tmp_g;
        tmp_shared[threadIdx.y - 1][1][threadIdx.x] = tmp_u;
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

#pragma unroll
    for (int l = 0; l < SM61_MMVQ_NWARPS - 1; ++l) {
        tmp_g += tmp_shared[l][0][threadIdx.x];
        tmp_u += tmp_shared[l][1][threadIdx.x];
    }
    tmp_g = warp_reduce_sum<WARP_SIZE>(tmp_g);
    tmp_u = warp_reduce_sum<WARP_SIZE>(tmp_u);

    if (threadIdx.x == 0) {
        if (p.bias_g) {
            tmp_g += p.bias_g[(size_t) channel_x * p.stride_bias_g + row0];
        }
        if (p.bias_u) {
            tmp_u += p.bias_u[(size_t) channel_x * p.stride_bias_u + row0];
        }
        dst[(size_t) channel_dst * p.stride_channel_dst + row0] =
            sm61_glu_apply(p.glu_op, tmp_g, tmp_u, p.alpha, p.limit);
    }
#else
    GGML_UNUSED_VARS(vx_g, vx_u, vy, dst, ncols_x, stride_row_x, p);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type>
__launch_bounds__(SM61_MMVQ_NWARPS * WARP_SIZE, 1)
static __global__ void mul_mat_vec_q_bias_sm61(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ bias,
        float * __restrict__ dst,
        const int ncols_x,
        const int stride_row_x,
        const size_t stride_channel_x_bytes,
        const int ny,
        const int64_t stride_channel_y,
        const int64_t stride_bias,
        const int64_t stride_channel_dst) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = sm61_get_vdr_mmvq(type);
    constexpr sm61_vec_dot_q_t vec_dot_q_cuda = sm61_get_vec_dot_q(type);

    const int tid  = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int row0 = blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * SM61_MMVQ_NWARPS * WARP_SIZE / qi;

    const int channel_dst = blockIdx.y;
    const int channel_x   = ids ? ids[channel_dst] : 0;
    if (channel_x < 0) {
        return;
    }
    const int channel_y   = (ids && ny > 1) ? (channel_dst % ny) : 0;

    const char * x_e = (const char *) vx + (size_t) channel_x * stride_channel_x_bytes;
    const block_q8_1 * y = ((const block_q8_1 *) vy) + (size_t) channel_y * stride_channel_y;
    const int kbx_offset = row0 * stride_row_x;

    float tmp = 0.0f;

    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
        tmp += vec_dot_q_cuda(x_e, &y[kby], kbx_offset + kbx, kqs);
    }

    __shared__ float tmp_shared[SM61_MMVQ_NWARPS - 1][WARP_SIZE];
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

#pragma unroll
    for (int l = 0; l < SM61_MMVQ_NWARPS - 1; ++l) {
        tmp += tmp_shared[l][threadIdx.x];
    }
    tmp = warp_reduce_sum<WARP_SIZE>(tmp);

    if (threadIdx.x == 0) {
        dst[(size_t) channel_dst * stride_channel_dst + row0] =
            tmp + bias[(size_t) channel_x * stride_bias + row0];
    }
#else
    GGML_UNUSED_VARS(vx, vy, ids, bias, dst, ncols_x, stride_row_x,
        stride_channel_x_bytes, ny, stride_channel_y, stride_bias, stride_channel_dst);
    NO_DEVICE_CODE;
#endif
}

static void sm61_launch_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_type type,
        const void * vx_g,
        const void * vx_u,
        const ggml_tensor * src1,
        float * dst,
        const int ncols_x,
        const int nrows,
        const int stride_row_x,
        const int nslots,
        sm61_glu_params p) {
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ncols_x, MATRIX_ROW_PADDING);
    const int64_t s11_q8      = ne10_padded / QK8_1;
    p.stride_channel_y        = s11_q8;

    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), (size_t) p.ny * (size_t) s11_q8 * sizeof(block_q8_1));
    {
        const size_t ts1  = sizeof(float);
        const int64_t s11 = src1->nb[1] / ts1;
        const int64_t s12 = src1->nb[2] / ts1;
        const int64_t s13 = src1->nb[3] / ts1;
        quantize_row_q8_1_cuda(
            (const float *) src1->data, nullptr, src1_q8_1.get(), type,
            ncols_x, s11, s12, s13, ne10_padded, p.ny, 1, 1, stream);
    }

    const dim3 block_nums(nrows, nslots, 1);
    const dim3 block_dims(WARP_SIZE, SM61_MMVQ_NWARPS, 1);

    switch (type) {
        case GGML_TYPE_Q4_0:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q4_0>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_Q4_1:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q4_1>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_Q5_0:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q5_0>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_Q5_1:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q5_1>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_Q8_0:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q8_0>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_MXFP4:  mul_mat_vec_q_glu_sm61<GGML_TYPE_MXFP4> <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_Q2_K:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q2_K>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_Q3_K:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q3_K>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_Q4_K:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q4_K>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_Q5_K:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q5_K>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_Q6_K:   mul_mat_vec_q_glu_sm61<GGML_TYPE_Q6_K>  <<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_IQ4_NL: mul_mat_vec_q_glu_sm61<GGML_TYPE_IQ4_NL><<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        case GGML_TYPE_IQ4_XS: mul_mat_vec_q_glu_sm61<GGML_TYPE_IQ4_XS><<<block_nums, block_dims, 0, stream>>>(vx_g, vx_u, src1_q8_1.get(), dst, ncols_x, stride_row_x, p); break;
        default: GGML_ABORT("unsupported type in sm61_launch_glu");
    }
    CUDA_CHECK(cudaGetLastError());
}

static void sm61_launch_bias(
        ggml_backend_cuda_context & ctx,
        const ggml_type type,
        const void * vx,
        const ggml_tensor * src1,
        const int32_t * ids,
        const float * bias,
        float * dst,
        const int ncols_x,
        const int nrows,
        const int stride_row_x,
        const size_t stride_channel_x_bytes,
        const int ny,
        const int nslots,
        const int64_t stride_bias,
        const int64_t stride_channel_dst) {
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ncols_x, MATRIX_ROW_PADDING);
    const int64_t s11_q8      = ne10_padded / QK8_1;

    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), (size_t) ny * (size_t) s11_q8 * sizeof(block_q8_1));
    {
        const size_t ts1  = sizeof(float);
        const int64_t s11 = src1->nb[1] / ts1;
        const int64_t s12 = src1->nb[2] / ts1;
        const int64_t s13 = src1->nb[3] / ts1;
        quantize_row_q8_1_cuda(
            (const float *) src1->data, nullptr, src1_q8_1.get(), type,
            ncols_x, s11, s12, s13, ne10_padded, ny, 1, 1, stream);
    }

    const dim3 block_nums(nrows, nslots, 1);
    const dim3 block_dims(WARP_SIZE, SM61_MMVQ_NWARPS, 1);

    switch (type) {
        case GGML_TYPE_Q4_0:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q4_0>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_Q4_1:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q4_1>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_Q5_0:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q5_0>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_Q5_1:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q5_1>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_Q8_0:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q8_0>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_MXFP4:  mul_mat_vec_q_bias_sm61<GGML_TYPE_MXFP4> <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_Q2_K:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q2_K>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_Q3_K:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q3_K>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_Q4_K:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q4_K>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_Q5_K:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q5_K>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_Q6_K:   mul_mat_vec_q_bias_sm61<GGML_TYPE_Q6_K>  <<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_IQ4_NL: mul_mat_vec_q_bias_sm61<GGML_TYPE_IQ4_NL><<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        case GGML_TYPE_IQ4_XS: mul_mat_vec_q_bias_sm61<GGML_TYPE_IQ4_XS><<<block_nums, block_dims, 0, stream>>>(vx, src1_q8_1.get(), ids, bias, dst, ncols_x, stride_row_x, stride_channel_x_bytes, ny, s11_q8, stride_bias, stride_channel_dst); break;
        default: GGML_ABORT("unsupported type in sm61_launch_bias");
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Graph Matchers
// ============================================================================

static inline bool s61_is_meta(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE
        || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

static inline int s61_next_real(const ggml_cgraph * cgraph, int k) {
    while (k < cgraph->n_nodes && s61_is_meta(cgraph->nodes[k])) {
        ++k;
    }
    return k;
}

static inline int s61_uses(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t h = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (!ggml_bitset_get(cgraph->visited_hash_set.used, h)) {
        return -1;
    }
    return cgraph->use_counts[h];
}

static inline size_t s61_span_bytes(const ggml_tensor * t) {
    size_t span = ggml_nbytes(t);
    size_t ext  = ggml_type_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            ext += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return std::max(span, ext);
}

static inline bool s61_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + s61_span_bytes(b) && b0 < a0 + s61_span_bytes(a);
}

static inline bool s61_is_device_buft(const ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * t) {
    return t && t->buffer && t->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device);
}

static inline bool s61_supported_glu(const ggml_tensor * glu) {
    if (glu->op != GGML_OP_GLU || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_REGLU:
        case GGML_GLU_OP_GEGLU:
        case GGML_GLU_OP_GEGLU_ERF:
        case GGML_GLU_OP_SWIGLU:
        case GGML_GLU_OP_SWIGLU_OAI:
        case GGML_GLU_OP_GEGLU_QUICK:
            return true;
        default:
            return false;
    }
}

static bool s61_can_mmvq(const ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * mm, const bool is_id) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (!src0 || !src1 || !s61_is_device_buft(cuda_ctx, src0) || !sm61_supported_type(src0->type)) {
        return false;
    }
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) {
        return false;
    }
    const size_t ts0 = ggml_type_size(src0->type);
    if (src0->nb[0] != ts0 || src0->nb[1] % ts0 != 0
        || src1->nb[0] != sizeof(float) || mm->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[0] != src1->ne[0]
        || src0->ne[0] % ggml_blck_size(src0->type) != 0 || src0->ne[0] % QK8_1 != 0) {
        return false;
    }
    if (src0->ne[1] <= 0 || src0->ne[1] != mm->ne[0]) {
        return false;
    }
    if (is_id) {
        const ggml_tensor * ids = mm->src[2];
        if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)
            || ids->ne[0] <= 0 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
            return false;
        }
        if (src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1
            || mm->ne[1] != ids->ne[0] || mm->ne[2] != 1 || mm->ne[3] != 1) {
            return false;
        }
        if (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) {
            return false;
        }
        return true;
    } else {
        return src0->ne[2] == 1 && src0->ne[3] == 1
            && src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1
            && mm->ne[1] == 1 && mm->ne[2] == 1 && mm->ne[3] == 1;
    }
}

static bool s61_match_bias(
        const ggml_cgraph * cgraph, const ggml_tensor * mm, bool is_id, int k_next,
        const ggml_tensor * & out_node, const ggml_tensor * & bias_t, int & k_out) {
    if (k_next >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * bnode = cgraph->nodes[k_next];
    if (is_id) {
        if (bnode->op != GGML_OP_ADD_ID || bnode->src[0] != mm || bnode->src[2] != mm->src[2]) {
            return false;
        }
        const ggml_tensor * b = bnode->src[1];
        if (!b || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || b->ne[0] != mm->ne[0]
            || b->ne[2] != 1 || b->ne[3] != 1 || bnode->type != GGML_TYPE_F32 || !ggml_is_contiguous(bnode)) {
            return false;
        }
        out_node = bnode;
        bias_t   = b;
        k_out    = k_next;
        return true;
    } else {
        if (bnode->op != GGML_OP_ADD || (bnode->src[0] != mm && bnode->src[1] != mm)) {
            return false;
        }
        const ggml_tensor * b = (bnode->src[0] == mm) ? bnode->src[1] : bnode->src[0];
        if (!b || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || b->ne[0] != mm->ne[0]
            || ggml_nelements(b) != mm->ne[0] || bnode->type != GGML_TYPE_F32 || !ggml_is_contiguous(bnode)
            || !ggml_are_same_shape(bnode, mm)) {
            return false;
        }
        out_node = bnode;
        bias_t   = b;
        k_out    = k_next;
        return true;
    }
}

static int s61_try_fuse_gate_up_glu(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mm0 = cgraph->nodes[i];
    const bool is_id = (mm0->op == GGML_OP_MUL_MAT_ID);
    if (!is_id && mm0->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    if ((mm0->flags & GGML_TENSOR_FLAG_OUTPUT) || !s61_can_mmvq(cuda_ctx, mm0, is_id)) {
        return 0;
    }

    const int u0 = s61_uses(cgraph, mm0);

    // --- Pattern B: concatenated gate_up (single MUL_MAT[_ID] + [VIEW, VIEW] + GLU) ---
    if (u0 == 1 || u0 == 2) {
        const int k_glu = s61_next_real(cgraph, i + 1);
        if (k_glu < cgraph->n_nodes && s61_supported_glu(cgraph->nodes[k_glu])) {
            ggml_tensor * glu = cgraph->nodes[k_glu];
            const int64_t n_ff = mm0->ne[0] / 2;
            if (mm0->ne[0] % 2 == 0 && n_ff > 0 && glu->ne[0] == n_ff && glu->ne[1] == mm0->ne[1]
                && glu->ne[2] == mm0->ne[2] && glu->ne[3] == 1) {
                bool matched_concat = false;
                bool swapped = false;
                if (u0 == 1 && glu->src[0] == mm0 && glu->src[1] == nullptr) {
                    matched_concat = true;
                    swapped = ggml_get_op_params_i32(glu, 1) != 0;
                } else if (u0 == 2 && glu->src[0] && glu->src[1]
                        && glu->src[0]->op == GGML_OP_VIEW && glu->src[1]->op == GGML_OP_VIEW
                        && glu->src[0]->view_src == mm0 && glu->src[1]->view_src == mm0
                        && s61_uses(cgraph, glu->src[0]) == 1 && s61_uses(cgraph, glu->src[1]) == 1
                        && glu->src[0]->ne[0] == n_ff && glu->src[1]->ne[0] == n_ff
                        && glu->src[0]->ne[1] == mm0->ne[1] && glu->src[1]->ne[1] == mm0->ne[1]) {
                    const size_t half_bytes = (size_t) n_ff * sizeof(float);
                    if (glu->src[0]->view_offs == 0 && glu->src[1]->view_offs == half_bytes) {
                        matched_concat = true;
                        swapped = false;
                    } else if (glu->src[0]->view_offs == half_bytes && glu->src[1]->view_offs == 0) {
                        matched_concat = true;
                        swapped = true;
                    }
                }
                if (matched_concat) {
                    const ggml_tensor * w    = mm0->src[0];
                    const ggml_tensor * src1 = mm0->src[1];
                    const ggml_tensor * ids  = is_id ? mm0->src[2] : nullptr;
                    if (ids && s61_overlap(glu, ids)) {
                        return 0;
                    }
                    const char * base = (const char *) w->data;
                    const size_t half_row_bytes = (size_t) n_ff * w->nb[1];
                    const void * vx_g = swapped ? (base + half_row_bytes) : base;
                    const void * vx_u = swapped ? base : (base + half_row_bytes);

                    sm61_glu_params p = {};
                    p.ids                    = ids ? (const int32_t *) ids->data : nullptr;
                    p.stride_channel_x_bytes = is_id ? w->nb[2] : 0;
                    p.ny                     = is_id ? (int) src1->ne[1] : 1;
                    p.stride_channel_dst     = is_id ? (int64_t) (glu->nb[1] / sizeof(float)) : 0;
                    p.glu_op                 = ggml_get_glu_op(glu);
                    if (p.glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                        p.alpha = ggml_get_op_params_f32(glu, 2);
                        p.limit = ggml_get_op_params_f32(glu, 3);
                    }
                    const int nslots       = is_id ? (int) ids->ne[0] : 1;
                    const int stride_row_x = (int) (w->nb[1] / ggml_type_size(w->type));
                    sm61_launch_glu(*cuda_ctx, w->type, vx_g, vx_u, src1, (float *) glu->data,
                        (int) w->ne[0], (int) n_ff, stride_row_x, nslots, p);
                    return k_glu - i;
                }
            }
        }
    }

    // --- Pattern A: separate mm0 (+ opt bias0) -> mm1 (+ opt bias1) -> GLU ---
    if (u0 != 1) {
        return 0;
    }
    const ggml_tensor * res0  = mm0;
    const ggml_tensor * bias0 = nullptr;
    int k_after0 = i;
    const int k_b0 = s61_next_real(cgraph, i + 1);
    if (s61_match_bias(cgraph, mm0, is_id, k_b0, res0, bias0, k_after0)) {
        if ((res0->flags & GGML_TENSOR_FLAG_OUTPUT) || s61_uses(cgraph, res0) != 1) {
            return 0;
        }
    }

    const int k_mm1 = s61_next_real(cgraph, k_after0 + 1);
    if (k_mm1 >= cgraph->n_nodes || cgraph->nodes[k_mm1]->op != mm0->op) {
        return 0;
    }
    const ggml_tensor * mm1 = cgraph->nodes[k_mm1];
    if ((mm1->flags & GGML_TENSOR_FLAG_OUTPUT) || s61_uses(cgraph, mm1) != 1 || !s61_can_mmvq(cuda_ctx, mm1, is_id)) {
        return 0;
    }
    if (mm1->src[0]->type != mm0->src[0]->type || mm1->src[1] != mm0->src[1]
        || !ggml_are_same_shape(mm1->src[0], mm0->src[0]) || !ggml_are_same_shape(mm1, mm0)
        || mm1->src[0]->nb[1] != mm0->src[0]->nb[1]
        || (is_id && (mm1->src[2] != mm0->src[2] || mm1->src[0]->nb[2] != mm0->src[0]->nb[2]))) {
        return 0;
    }

    const ggml_tensor * res1  = mm1;
    const ggml_tensor * bias1 = nullptr;
    int k_after1 = k_mm1;
    const int k_b1 = s61_next_real(cgraph, k_mm1 + 1);
    if (s61_match_bias(cgraph, mm1, is_id, k_b1, res1, bias1, k_after1)) {
        if ((res1->flags & GGML_TENSOR_FLAG_OUTPUT) || s61_uses(cgraph, res1) != 1) {
            return 0;
        }
    }

    const int k_glu = s61_next_real(cgraph, k_after1 + 1);
    if (k_glu >= cgraph->n_nodes || !s61_supported_glu(cgraph->nodes[k_glu])) {
        return 0;
    }
    ggml_tensor * glu = cgraph->nodes[k_glu];
    if (!glu->src[0] || !glu->src[1] || !ggml_are_same_shape(glu, mm0)) {
        return 0;
    }

    const ggml_tensor * wg = nullptr;
    const ggml_tensor * wu = nullptr;
    const ggml_tensor * bg = nullptr;
    const ggml_tensor * bu = nullptr;
    if (glu->src[0] == res0 && glu->src[1] == res1) {
        wg = mm0->src[0]; wu = mm1->src[0];
        bg = bias0;       bu = bias1;
    } else if (glu->src[0] == res1 && glu->src[1] == res0) {
        wg = mm1->src[0]; wu = mm0->src[0];
        bg = bias1;       bu = bias0;
    } else {
        return 0;
    }

    const ggml_tensor * src1 = mm0->src[1];
    const ggml_tensor * ids  = is_id ? mm0->src[2] : nullptr;
    if ((ids && s61_overlap(glu, ids)) || (bg && s61_overlap(glu, bg)) || (bu && s61_overlap(glu, bu))) {
        return 0;
    }

    sm61_glu_params p = {};
    p.ids                    = ids ? (const int32_t *) ids->data : nullptr;
    p.stride_channel_x_bytes = is_id ? wg->nb[2] : 0;
    p.ny                     = is_id ? (int) src1->ne[1] : 1;
    p.stride_channel_dst     = is_id ? (int64_t) (glu->nb[1] / sizeof(float)) : 0;
    p.bias_g                 = bg ? (const float *) bg->data : nullptr;
    p.stride_bias_g          = (bg && is_id) ? (int64_t) (bg->nb[1] / sizeof(float)) : 0;
    p.bias_u                 = bu ? (const float *) bu->data : nullptr;
    p.stride_bias_u          = (bu && is_id) ? (int64_t) (bu->nb[1] / sizeof(float)) : 0;
    p.glu_op                 = ggml_get_glu_op(glu);
    if (p.glu_op == GGML_GLU_OP_SWIGLU_OAI) {
        p.alpha = ggml_get_op_params_f32(glu, 2);
        p.limit = ggml_get_op_params_f32(glu, 3);
    }

    const int nslots       = is_id ? (int) ids->ne[0] : 1;
    const int stride_row_x = (int) (wg->nb[1] / ggml_type_size(wg->type));
    sm61_launch_glu(*cuda_ctx, wg->type, wg->data, wu->data, src1, (float *) glu->data,
        (int) wg->ne[0], (int) wg->ne[1], stride_row_x, nslots, p);
    return k_glu - i;
}

static int s61_try_fuse_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    const bool is_id = (mm->op == GGML_OP_MUL_MAT_ID);
    if (!is_id && mm->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || s61_uses(cgraph, mm) != 1 || !s61_can_mmvq(cuda_ctx, mm, is_id)) {
        return 0;
    }

    const ggml_tensor * out_node = nullptr;
    const ggml_tensor * bias_t   = nullptr;
    int k_out = i;
    if (!s61_match_bias(cgraph, mm, is_id, s61_next_real(cgraph, i + 1), out_node, bias_t, k_out)) {
        return 0;
    }

    ggml_tensor * dst       = cgraph->nodes[k_out];
    const ggml_tensor * ids = is_id ? mm->src[2] : nullptr;
    if (ids && s61_overlap(dst, ids)) {
        return 0;
    }
    // Exact in-place dense residual add (dst->data == bias_t->data) is safe because each block
    // reads and writes the same row0; reject any partial overlap or MoE bias overlap.
    const bool same_inplace_dense = (!is_id && dst->data == bias_t->data);
    if (!same_inplace_dense && s61_overlap(dst, bias_t)) {
        return 0;
    }

    const ggml_tensor * w    = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int nslots         = is_id ? (int) ids->ne[0] : 1;
    const int ny             = is_id ? (int) src1->ne[1] : 1;
    const int stride_row_x   = (int) (w->nb[1] / ggml_type_size(w->type));
    const size_t stride_cx   = is_id ? w->nb[2] : 0;
    const int64_t stride_b   = is_id ? (int64_t) (bias_t->nb[1] / sizeof(float)) : 0;
    const int64_t stride_dst = is_id ? (int64_t) (dst->nb[1] / sizeof(float)) : 0;

    sm61_launch_bias(*cuda_ctx, w->type, w->data, src1,
        ids ? (const int32_t *) ids->data : nullptr,
        (const float *) bias_t->data, (float *) dst->data,
        (int) w->ne[0], (int) w->ne[1], stride_row_x, stride_cx, ny, nslots, stride_b, stride_dst);
    return k_out - i;
}

int ggml_cuda_try_fuse_mmvq_sm61(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op op = cgraph->nodes[i]->op;
    if (op != GGML_OP_MUL_MAT && op != GGML_OP_MUL_MAT_ID) {
        return 0;
    }
    if (int delta = s61_try_fuse_gate_up_glu(cuda_ctx, cgraph, i)) {
        return delta;
    }
    return s61_try_fuse_bias(cuda_ctx, cgraph, i);
}
