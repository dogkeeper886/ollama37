#include "qsa-k80.cuh"
#include "convert.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// ============================================================================
// 1. QSA Indexer Scoring:
//    score[p, t] = (sum_{h=0..H-1} max(0, dot(held[:, slots[p]], q[:, h, t]))) * inv_sqrt_d + mask[p, t]
// ============================================================================

static constexpr int QSA_IDX_THREADS = 128;

// Decode fast path (numTokens == 1, F16 held, dim == 64/128/256, heads <= 8):
// reads held[:, slots[p]] directly as F16 (uint4), computes all head dots in registers,
// applies ReLU + sum + scale + mask in one launch with zero F32 pooled buffer.
template <int DIM>
static __global__ void __launch_bounds__(QSA_IDX_THREADS) qsa_index_score_decode_f16_k80(
        const half * __restrict__ held, const int32_t * __restrict__ slots,
        const float * __restrict__ q, const float * __restrict__ mask,
        float * __restrict__ dst,
        const int num_pools, const int heads, const int64_t stride_held, const float inv_sqrt_d) {
    constexpr int L   = DIM / 16;         // lanes per pool row (8 for dim=128)
    constexpr int CPW = WARP_SIZE / L;    // pool rows per warp (4 for dim=128)
    extern __shared__ float qs[];         // [heads][DIM]

    for (int i = threadIdx.x; i < heads * DIM; i += blockDim.x) {
        qs[i] = q[i];
    }
    __syncthreads();

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int nw   = blockDim.x / WARP_SIZE;
    const int sub  = lane % L;
    const int rw   = lane / L;

    for (int p0 = (blockIdx.x * nw + warp) * CPW; p0 < num_pools; p0 += gridDim.x * nw * CPW) {
        const int p = p0 + rw;
        if (p >= num_pools) {
            continue;
        }
        const float m = __ldg(mask + p);
        if (isinf(m) && m < 0.0f) {
            if (sub == 0) {
                dst[p] = m;
            }
            continue;
        }
        const int slot = __ldg(slots + p);
        const uint4 * ptr = (const uint4 *) (held + (int64_t) slot * stride_held + sub * 16);
        const uint4 a = __ldg(ptr);
        const uint4 b = __ldg(ptr + 1);
        const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        float kf[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __half22float2(*(const half2 *) &w[i]);
            kf[2*i + 0] = f.x;
            kf[2*i + 1] = f.y;
        }

        float total = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const float4 * q4 = (const float4 *) (qs + h * DIM + sub * 16);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = q4[i];
                dot = fmaf(kf[4*i + 0], v.x, dot);
                dot = fmaf(kf[4*i + 1], v.y, dot);
                dot = fmaf(kf[4*i + 2], v.z, dot);
                dot = fmaf(kf[4*i + 3], v.w, dot);
            }
#pragma unroll
            for (int o = L / 2; o > 0; o >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFF, dot, o, L);
            }
            total += fmaxf(dot, 0.0f);
        }
        if (sub == 0) {
            dst[p] = total * inv_sqrt_d + m;
        }
    }
}

// Gather pooled F16/F32 rows into contiguous F32 [dim, num_pools] for cuBLAS prefill SGEMM.
template <typename T>
static __global__ void qsa_gather_pooled_f32(
        const T * __restrict__ held, const int32_t * __restrict__ slots,
        float * __restrict__ dst, const int dim, const int num_pools, const int64_t stride_held) {
    const int64_t total = (int64_t) dim * num_pools;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int p = (int) (idx / dim);
        const int d = (int) (idx - (int64_t) p * dim);
        const int slot = __ldg(slots + p);
        const T v = __ldg(held + (int64_t) slot * stride_held + d);
        dst[idx] = ggml_cuda_cast<float>(v);
    }
}

// Prefill epilogue: raw [num_pools, heads, num_tokens] -> score [num_pools, num_tokens].
static __global__ void qsa_relu_sum_mask_f32(
        const float * __restrict__ raw, const float * __restrict__ mask,
        float * __restrict__ dst,
        const int num_pools, const int heads, const int num_tokens, const float inv_sqrt_d) {
    const int64_t total = (int64_t) num_pools * num_tokens;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / num_pools);
        const int p = (int) (idx - (int64_t) t * num_pools);
        const float m = mask[idx];
        if (isinf(m) && m < 0.0f) {
            dst[idx] = m;
            continue;
        }
        const float * base = raw + (int64_t) t * heads * num_pools + p;
        float sum = 0.0f;
        for (int h = 0; h < heads; ++h) {
            sum += fmaxf(base[(int64_t) h * num_pools], 0.0f);
        }
        dst[idx] = sum * inv_sqrt_d + m;
    }
}

bool ggml_cuda_qsa_index_score_supported(const ggml_tensor * op) {
    const ggml_tensor * held  = op->src[0];
    const ggml_tensor * slots = op->src[1];
    const ggml_tensor * q     = op->src[2];
    const ggml_tensor * mask  = op->src[3];
    return (held->type == GGML_TYPE_F16 || held->type == GGML_TYPE_F32)
        && slots->type == GGML_TYPE_I32 && q->type == GGML_TYPE_F32 && mask->type == GGML_TYPE_F32
        && op->type == GGML_TYPE_F32
        && held->nb[0] == ggml_type_size(held->type)
        && ggml_is_contiguous(slots) && ggml_is_contiguous(q) && ggml_is_contiguous(mask) && ggml_is_contiguous(op);
}

void ggml_cuda_op_qsa_index_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * held  = dst->src[0];
    const ggml_tensor * slots = dst->src[1];
    const ggml_tensor * q     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];

    const int dim        = (int) held->ne[0];
    const int num_pools  = (int) slots->ne[0];
    const int heads      = (int) q->ne[1];
    const int num_tokens = (int) q->ne[2];
    const float inv_sqrt_d = 1.0f / sqrtf((float) dim);
    const int64_t stride_held = held->nb[1] / ggml_type_size(held->type);
    cudaStream_t stream = ctx.stream();

    const bool decode_f16_fast = num_tokens == 1 && held->type == GGML_TYPE_F16
        && (dim == 64 || dim == 128 || dim == 256) && heads <= 8
        && ((uintptr_t) held->data % 16 == 0) && (held->nb[1] % 16 == 0);

    if (decode_f16_fast) {
        const size_t smem = (size_t) heads * dim * sizeof(float);
        const int blocks = std::max(1, std::min((num_pools + 15) / 16, 256));
        if (dim == 64) {
            qsa_index_score_decode_f16_k80<64><<<blocks, QSA_IDX_THREADS, smem, stream>>>(
                (const half *) held->data, (const int32_t *) slots->data, (const float *) q->data,
                (const float *) mask->data, (float *) dst->data, num_pools, heads, stride_held, inv_sqrt_d);
        } else if (dim == 128) {
            qsa_index_score_decode_f16_k80<128><<<blocks, QSA_IDX_THREADS, smem, stream>>>(
                (const half *) held->data, (const int32_t *) slots->data, (const float *) q->data,
                (const float *) mask->data, (float *) dst->data, num_pools, heads, stride_held, inv_sqrt_d);
        } else {
            qsa_index_score_decode_f16_k80<256><<<blocks, QSA_IDX_THREADS, smem, stream>>>(
                (const half *) held->data, (const int32_t *) slots->data, (const float *) q->data,
                (const float *) mask->data, (float *) dst->data, num_pools, heads, stride_held, inv_sqrt_d);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // General / prefill path: gather pooled keys to F32, cuBLAS SGEMM, fused ReLU+sum+scale+mask epilogue.
    ggml_cuda_pool_alloc<float> pooled(ctx.pool(), (size_t) dim * num_pools);
    {
        const int64_t total = (int64_t) dim * num_pools;
        const int blocks = (int) std::min<int64_t>((total + 255) / 256, 65535);
        if (held->type == GGML_TYPE_F16) {
            qsa_gather_pooled_f32<half><<<blocks, 256, 0, stream>>>(
                (const half *) held->data, (const int32_t *) slots->data, pooled.get(), dim, num_pools, stride_held);
        } else {
            qsa_gather_pooled_f32<float><<<blocks, 256, 0, stream>>>(
                (const float *) held->data, (const int32_t *) slots->data, pooled.get(), dim, num_pools, stride_held);
        }
    }

    const int64_t n_q = (int64_t) heads * num_tokens;
    ggml_cuda_pool_alloc<float> raw(ctx.pool(), (size_t) num_pools * n_q);
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cublasHandle_t handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
        num_pools, (int) n_q, dim,
        &alpha, pooled.get(), dim,
                (const float *) q->data, dim,
        &beta,  raw.get(), num_pools));

    const int64_t out_n = (int64_t) num_pools * num_tokens;
    const int blocks = (int) std::min<int64_t>((out_n + 255) / 256, 65535);
    qsa_relu_sum_mask_f32<<<blocks, 256, 0, stream>>>(
        raw.get(), (const float *) mask->data, (float *) dst->data, num_pools, heads, num_tokens, inv_sqrt_d);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 2. QSA Selection:
//    mode mask_len == 0 -> I32 idx [kpool*num_top + kpool - 1, num_tokens]
//    mode mask_len >  0 -> F16 mask [mask_len, num_tokens] (-inf everywhere, 0 at selected cells)
// ============================================================================

static __global__ void qsa_select_idx_i32(
        const int32_t * __restrict__ top, const float * __restrict__ score,
        const int32_t * __restrict__ cells, const int32_t * __restrict__ tail,
        int32_t * __restrict__ dst,
        const int num_top, const int num_pools, const int kpool, const int num_tokens,
        const int64_t top_stride) {
    const int n_sel = kpool * num_top + (kpool - 1);
    const int64_t total = (int64_t) n_sel * num_tokens;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int t = (int) (idx / n_sel);
    const int o = (int) (idx - (int64_t) t * n_sel);
    if (o < kpool * num_top) {
        const int j = o / kpool;
        const int k = o - j * kpool;
        const int p = top[(int64_t) t * top_stride + j];
        int32_t cell = -1;
        if (p >= 0 && p < num_pools) {
            const float s = score[(int64_t) t * num_pools + p];
            if (!isinf(s) && !isnan(s)) {
                cell = cells[(int64_t) p * kpool + k];
            }
        }
        dst[idx] = cell;
    } else {
        const int tk = o - kpool * num_top;
        dst[idx] = tail[(int64_t) t * (kpool - 1) + tk];
    }
}

static __global__ void qsa_fill_f16_neginf(half * __restrict__ dst, const int64_t n) {
    const half neginf = __float2half(-INFINITY);
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = neginf;
    }
}

static __global__ void qsa_scatter_mask_f16(
        const int32_t * __restrict__ top, const float * __restrict__ score,
        const int32_t * __restrict__ cells, const int32_t * __restrict__ tail,
        half * __restrict__ mask,
        const int num_top, const int num_pools, const int kpool, const int mask_len, const int num_tokens,
        const int64_t top_stride) {
    const int n_work = num_top + (kpool - 1);
    const int64_t total = (int64_t) n_work * num_tokens;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int t = (int) (idx / n_work);
    const int w = (int) (idx - (int64_t) t * n_work);
    half * row = mask + (int64_t) t * mask_len;
    const half zero = __float2half(0.0f);
    if (w < num_top) {
        const int p = top[(int64_t) t * top_stride + w];
        if (p >= 0 && p < num_pools) {
            const float s = score[(int64_t) t * num_pools + p];
            if (!isinf(s) && !isnan(s)) {
                const int32_t * pc = cells + (int64_t) p * kpool;
                for (int k = 0; k < kpool; ++k) {
                    const int c = pc[k];
                    if (c >= 0 && c < mask_len) {
                        row[c] = zero;
                    }
                }
            }
        }
    } else {
        const int tk = w - num_top;
        const int c = tail[(int64_t) t * (kpool - 1) + tk];
        if (c >= 0 && c < mask_len) {
            row[c] = zero;
        }
    }
}

bool ggml_cuda_qsa_select_supported(const ggml_tensor * op) {
    const ggml_tensor * top   = op->src[0];
    const ggml_tensor * score = op->src[1];
    const ggml_tensor * cells = op->src[2];
    const ggml_tensor * tail  = op->src[3];
    return top->type == GGML_TYPE_I32 && top->nb[0] == sizeof(int32_t)
        && score->type == GGML_TYPE_F32 && ggml_is_contiguous(score)
        && cells->type == GGML_TYPE_I32 && ggml_is_contiguous(cells)
        && tail->type == GGML_TYPE_I32 && ggml_is_contiguous(tail)
        && (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16) && ggml_is_contiguous(op);
}

void ggml_cuda_op_qsa_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top   = dst->src[0];
    const ggml_tensor * score = dst->src[1];
    const ggml_tensor * cells = dst->src[2];
    const ggml_tensor * tail  = dst->src[3];

    const int num_top    = (int) top->ne[0];
    const int num_tokens = (int) top->ne[1];
    const int num_pools  = (int) score->ne[0];
    const int kpool      = (int) cells->ne[0];
    const int64_t top_stride = top->nb[1] / sizeof(int32_t);
    const int32_t mask_len   = ggml_get_op_params_i32(dst, 0);
    cudaStream_t stream = ctx.stream();

    if (mask_len == 0) {
        const int64_t total = ggml_nelements(dst);
        qsa_select_idx_i32<<<(total + 255) / 256, 256, 0, stream>>>(
            (const int32_t *) top->data, (const float *) score->data,
            (const int32_t *) cells->data, (const int32_t *) tail->data,
            (int32_t *) dst->data, num_top, num_pools, kpool, num_tokens, top_stride);
    } else {
        const int64_t total_mask = (int64_t) mask_len * num_tokens;
        qsa_fill_f16_neginf<<<(total_mask + 255) / 256, 256, 0, stream>>>((half *) dst->data, total_mask);
        const int64_t total_work = (int64_t) (num_top + (kpool - 1)) * num_tokens;
        qsa_scatter_mask_f16<<<(total_work + 255) / 256, 256, 0, stream>>>(
            (const int32_t *) top->data, (const float *) score->data,
            (const int32_t *) cells->data, (const int32_t *) tail->data,
            (half *) dst->data, num_top, num_pools, kpool, mask_len, num_tokens, top_stride);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 3. QSA Sparse Indexed Decode Attention (numTokens == 1):
//    Q [D, 1, H], K [D, n_kv, H_kv] F16, V [n_kv, D, H_kv] or [D, n_kv, H_kv] F16,
//    idx [n_sel, 1] I32 -> out [D, H, 1] F32.
// ============================================================================

static constexpr int QSA_MMVF_THREADS = 128;
static constexpr int QSA_MMVF_STEPS   = 4;

template <int DIM>
static __global__ void __launch_bounds__(QSA_MMVF_THREADS) qsa_kq_f16_k80(
        const half * __restrict__ k_ptr, const float * __restrict__ q_ptr,
        const int32_t * __restrict__ idx, float * __restrict__ kq_out,
        const int n_sel, const int r2, const int gc, const float scale,
        const int64_t stride_row, const int64_t stride_ch_k, const int64_t stride_ch_q) {
    constexpr int L   = DIM / 16;
    constexpr int CPW = WARP_SIZE / L;
    extern __shared__ float ys[]; // [gn][DIM]

    const int i02 = blockIdx.y;
    const int g0  = blockIdx.z * gc;
    const int gn  = min(gc, r2 - g0);
    for (int i = threadIdx.x; i < gn * DIM; i += blockDim.x) {
        ys[i] = q_ptr[(int64_t) (i02 * r2 + g0 + i / DIM) * stride_ch_q + i % DIM];
    }
    __syncthreads();

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int nw   = blockDim.x / WARP_SIZE;
    const int sub  = lane % L;
    const int rw   = lane / L;
    const half * xc = k_ptr + (int64_t) i02 * stride_ch_k + sub * 16;

    for (int row0 = (blockIdx.x * nw + warp) * CPW; row0 < n_sel; row0 += gridDim.x * nw * CPW) {
        const int row = row0 + rw;
        const int cell = row < n_sel ? __ldg(idx + row) : -1;
        if (cell < 0) {
            if (sub == 0 && row < n_sel) {
                for (int g = 0; g < gn; ++g) {
                    kq_out[(int64_t) (i02 * r2 + g0 + g) * n_sel + row] = -INFINITY;
                }
            }
            continue;
        }
        const uint4 * p = (const uint4 *) (xc + (int64_t) cell * stride_row);
        const uint4 a = __ldg(p);
        const uint4 b = __ldg(p + 1);
        const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        float xf[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __half22float2(*(const half2 *) &w[i]);
            xf[2*i + 0] = f.x;
            xf[2*i + 1] = f.y;
        }
        for (int g = 0; g < gn; ++g) {
            const float4 * y4 = (const float4 *) (ys + g * DIM + sub * 16);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = y4[i];
                s = fmaf(xf[4*i + 0], v.x, s);
                s = fmaf(xf[4*i + 1], v.y, s);
                s = fmaf(xf[4*i + 2], v.z, s);
                s = fmaf(xf[4*i + 3], v.w, s);
            }
#pragma unroll
            for (int o = L / 2; o > 0; o >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFF, s, o, L);
            }
            if (sub == 0) {
                kq_out[(int64_t) (i02 * r2 + g0 + g) * n_sel + row] = s * scale;
            }
        }
    }
}

static __global__ void __launch_bounds__(256) qsa_softmax_inplace_k80(
        float * __restrict__ kq, const int n_sel) {
    const int h = blockIdx.x;
    float * row = kq + (int64_t) h * n_sel;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    __shared__ float smem[8];

    float tmax = -INFINITY;
    for (int i = tid; i < n_sel; i += blockDim.x) {
        tmax = fmaxf(tmax, row[i]);
    }
#pragma unroll
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFF, tmax, o, WARP_SIZE));
    }
    if (lane == 0) {
        smem[warp] = tmax;
    }
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? smem[lane] : -INFINITY;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFF, v, o, WARP_SIZE));
        }
        if (lane == 0) {
            smem[0] = v;
        }
    }
    __syncthreads();
    const float max_val = smem[0];

    float tsum = 0.0f;
    for (int i = tid; i < n_sel; i += blockDim.x) {
        const float v = row[i];
        const float e = (isinf(v) && v < 0.0f) ? 0.0f : expf(v - max_val);
        row[i] = e;
        tsum += e;
    }
    tsum = warp_reduce_sum(tsum);
    if (lane == 0) {
        smem[warp] = tsum;
    }
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? smem[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFF, v, o, WARP_SIZE);
        }
        if (lane == 0) {
            smem[0] = v;
        }
    }
    __syncthreads();
    const float inv_sum = smem[0] > 0.0f ? (1.0f / smem[0]) : 0.0f;

    for (int i = tid; i < n_sel; i += blockDim.x) {
        row[i] *= inv_sum;
    }
}

static constexpr int QSA_KQV_WARPS = 4;
static constexpr int QSA_KQV_ROWS  = 8;
static constexpr int QSA_KQV_TILE  = 256;

// Sparse PermutedV KQV: V [n_kv, D, H_kv] F16, probs [n_sel, H] F32, idx [n_sel] I32.
// Uses coalesced half2 loads whenever two consecutive selected cells are an aligned contiguous pair
// (true for all normal kpool=4 blocks), falling back cleanly to scalar __ldg half loads otherwise.
template <int G>
static __global__ void __launch_bounds__(WARP_SIZE * QSA_KQV_WARPS) qsa_kqv_permuted_k80(
        const half * __restrict__ x, const float * __restrict__ y, const int32_t * __restrict__ idx,
        float * __restrict__ dst,
        const int n_sel, const int nrows, const int keys_per_split, const int r2, const int ng,
        const int64_t stride_row, const int64_t stride_ch_x, const int64_t stride_ch_dst, const int64_t stride_split_dst) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int i02  = blockIdx.y / ng;
    const int g0   = (blockIdx.y % ng) * G;
    const int row0 = (blockIdx.x * QSA_KQV_WARPS + warp) * QSA_KQV_ROWS;
    const int k0   = blockIdx.z * keys_per_split;
    const int k1   = min(k0 + keys_per_split, n_sel);

    x += (int64_t) i02 * stride_ch_x;
    y += (int64_t) (i02 * r2 + g0) * n_sel;

    float acc[QSA_KQV_ROWS][G] = {};
#pragma unroll 2
    for (int k = k0 + 2 * lane; k < k1; k += 2 * WARP_SIZE) {
        const int c0 = __ldg(idx + k);
        const int c1 = (k + 1 < k1) ? __ldg(idx + k + 1) : -1;
        if (c0 < 0 && c1 < 0) {
            continue;
        }
        float2 s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            s[g] = make_float2(
                c0 >= 0 ? __ldg(y + (int64_t) g * n_sel + k) : 0.0f,
                c1 >= 0 ? __ldg(y + (int64_t) g * n_sel + k + 1) : 0.0f);
        }
        const bool fast_pair = (c0 >= 0) && (c1 == c0 + 1) && ((c0 & 1) == 0);
#pragma unroll
        for (int r = 0; r < QSA_KQV_ROWS; ++r) {
            const half * xr = x + (int64_t) min(row0 + r, nrows - 1) * stride_row;
            float2 v;
            if (fast_pair) {
                v = __half22float2(*(const half2 *) (xr + c0));
            } else {
                v = make_float2(
                    c0 >= 0 ? __half2float(__ldg(xr + c0)) : 0.0f,
                    c1 >= 0 ? __half2float(__ldg(xr + c1)) : 0.0f);
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[r][g] = fmaf(v.x, s[g].x, fmaf(v.y, s[g].y, acc[r][g]));
            }
        }
    }

#pragma unroll
    for (int r = 0; r < QSA_KQV_ROWS; ++r) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float v = warp_reduce_sum(acc[r][g]);
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) blockIdx.z * stride_split_dst + (int64_t) (i02 * r2 + g0 + g) * stride_ch_dst + row0 + r] = v;
            }
        }
    }
}

// Sparse unpermuted V KQV fallback: V [D, kvHeads, n_kv] F16 -> out [D, H, 1] F32.
static __global__ void qsa_kqv_unpermuted_k80(
        const half * __restrict__ v_ptr, const float * __restrict__ probs,
        const int32_t * __restrict__ idx, float * __restrict__ dst,
        const int dim, const int n_sel, const int r2,
        const int64_t stride_ch_v, const int64_t stride_cell_v) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    if (d >= dim) {
        return;
    }
    const int kv_h = h / r2;
    const half * vb = v_ptr + (int64_t) kv_h * stride_ch_v + d;
    const float * pb = probs + (int64_t) h * n_sel;
    float sum = 0.0f;
    for (int k = 0; k < n_sel; ++k) {
        const int c = __ldg(idx + k);
        if (c >= 0) {
            sum = fmaf(__half2float(__ldg(vb + (int64_t) c * stride_cell_v)), pb[k], sum);
        }
    }
    dst[(int64_t) h * dim + d] = sum;
}

static __global__ void qsa_kqv_reduce(
        const float * __restrict__ partial, float * __restrict__ dst,
        const int nrows, const int nchannels, const int nsplits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows * nchannels) {
        return;
    }
    float s = 0.0f;
    for (int z = 0; z < nsplits; ++z) {
        s += partial[(int64_t) z * nrows * nchannels + i];
    }
    dst[i] = s;
}

template <int G>
static void launch_qsa_kqv_permuted(
        ggml_backend_cuda_context & ctx, const ggml_tensor * v, const float * probs,
        const int32_t * idx, float * dst, const int n_sel, const int nrows, const int nchannels, const int r2) {
    const int ng = r2 / G;
    const int rows_per_block = QSA_KQV_ROWS * QSA_KQV_WARPS;
    const int blocks_xy = ((nrows + rows_per_block - 1) / rows_per_block) * (int) v->ne[2] * ng;
    const int nsplits = std::max(1, std::min((256 + blocks_xy - 1) / blocks_xy, (n_sel + QSA_KQV_TILE - 1) / QSA_KQV_TILE));
    const int keys_per_split = ((n_sel + nsplits * QSA_KQV_TILE - 1) / (nsplits * QSA_KQV_TILE)) * QSA_KQV_TILE;

    ggml_cuda_pool_alloc<float> partial(ctx.pool());
    float * out = dst;
    int64_t out_split = 0;
    if (nsplits > 1) {
        partial.alloc((size_t) nsplits * nchannels * nrows);
        out = partial.get();
        out_split = (int64_t) nchannels * nrows;
    }
    const dim3 grid((nrows + rows_per_block - 1) / rows_per_block, (int) v->ne[2] * ng, (n_sel + keys_per_split - 1) / keys_per_split);
    qsa_kqv_permuted_k80<G><<<grid, WARP_SIZE * QSA_KQV_WARPS, 0, ctx.stream()>>>(
        (const half *) v->data, probs, idx, out, n_sel, nrows, keys_per_split, r2, ng,
        v->nb[1] / sizeof(half), v->nb[2] / sizeof(half), nrows, out_split);
    if (nsplits > 1) {
        qsa_kqv_reduce<<<(nrows * nchannels + 255) / 256, 256, 0, ctx.stream()>>>(
            partial.get(), dst, nrows, nchannels, grid.z);
    }
}

bool ggml_cuda_qsa_attn_supported(const ggml_tensor * op) {
    const ggml_tensor * q   = op->src[0];
    const ggml_tensor * k   = op->src[1];
    const ggml_tensor * v   = op->src[2];
    const ggml_tensor * idx = op->src[3];
    const int64_t dim = q->ne[0];
    const int64_t kv_heads = k->ne[2];
    if (kv_heads <= 0 || q->ne[2] % kv_heads != 0) {
        return false;
    }
    const int64_t r2 = q->ne[2] / kv_heads;
    const int32_t permuted_v = ggml_get_op_params_i32(op, 1);
    return q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16
        && idx->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32
        && q->ne[1] == 1 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1
        && (dim == 64 || dim == 128 || dim == 256 || dim == 512)
        && k->ne[0] == dim && k->nb[0] == sizeof(half)
        && ((uintptr_t) k->data % 16 == 0) && (k->nb[1] % 16 == 0) && (k->nb[2] % 16 == 0)
        && q->nb[0] == sizeof(float) && ggml_is_contiguous(idx) && ggml_is_contiguous(op)
        && (permuted_v == 0 || (v->nb[0] == sizeof(half) && ((uintptr_t) v->data % 4 == 0)
            && (v->nb[1] % 4 == 0) && (v->nb[2] % 4 == 0)
            && (r2 == 1 || r2 == 2 || r2 == 4 || r2 == 8 || (r2 > 8 && r2 % 8 == 0))));
}

template <int D>
static void launch_qsa_kq_f16(
        const ggml_tensor * k, const ggml_tensor * q, const ggml_tensor * idx, float * kq_buf,
        const int n_sel, const int kv_heads, const int r2, const int gc, const float scale, cudaStream_t stream) {
    constexpr int rows_per_step = (QSA_MMVF_THREADS / WARP_SIZE) * (WARP_SIZE / (D / 16));
    const dim3 grid((n_sel + rows_per_step * QSA_MMVF_STEPS - 1) / (rows_per_step * QSA_MMVF_STEPS), kv_heads, (r2 + gc - 1) / gc);
    qsa_kq_f16_k80<D><<<grid, QSA_MMVF_THREADS, (size_t) gc * D * sizeof(float), stream>>>(
        (const half *) k->data, (const float *) q->data, (const int32_t *) idx->data, kq_buf,
        n_sel, r2, gc, scale, k->nb[1] / sizeof(half), k->nb[2] / sizeof(half), q->nb[2] / sizeof(float));
}

void ggml_cuda_op_qsa_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q   = dst->src[0];
    const ggml_tensor * k   = dst->src[1];
    const ggml_tensor * v   = dst->src[2];
    const ggml_tensor * idx = dst->src[3];

    const int dim       = (int) q->ne[0];
    const int n_heads   = (int) q->ne[2];
    const int kv_heads  = (int) k->ne[2];
    const int r2        = n_heads / kv_heads;
    const int n_sel     = (int) idx->ne[0];
    const float scale   = ggml_get_op_params_f32(dst, 0);
    const int32_t permuted_v = ggml_get_op_params_i32(dst, 1);
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float> kq_buf(ctx.pool(), (size_t) n_sel * n_heads);
    const int gc = kv_heads >= 4 ? r2 : std::min(r2, 4);

    switch (dim) {
        case 64:  launch_qsa_kq_f16<64>(k, q, idx, kq_buf.get(), n_sel, kv_heads, r2, gc, scale, stream);  break;
        case 128: launch_qsa_kq_f16<128>(k, q, idx, kq_buf.get(), n_sel, kv_heads, r2, gc, scale, stream); break;
        case 256: launch_qsa_kq_f16<256>(k, q, idx, kq_buf.get(), n_sel, kv_heads, r2, gc, scale, stream); break;
        case 512: launch_qsa_kq_f16<512>(k, q, idx, kq_buf.get(), n_sel, kv_heads, r2, gc, scale, stream); break;
        default:  GGML_ABORT("unsupported QSA head dim");
    }

    qsa_softmax_inplace_k80<<<n_heads, 256, 0, stream>>>(kq_buf.get(), n_sel);

    if (permuted_v) {
        if (r2 >= 8 && r2 % 8 == 0) {
            launch_qsa_kqv_permuted<8>(ctx, v, kq_buf.get(), (const int32_t *) idx->data, (float *) dst->data, n_sel, dim, n_heads, r2);
        } else if (r2 == 4) {
            launch_qsa_kqv_permuted<4>(ctx, v, kq_buf.get(), (const int32_t *) idx->data, (float *) dst->data, n_sel, dim, n_heads, r2);
        } else if (r2 == 2) {
            launch_qsa_kqv_permuted<2>(ctx, v, kq_buf.get(), (const int32_t *) idx->data, (float *) dst->data, n_sel, dim, n_heads, r2);
        } else {
            launch_qsa_kqv_permuted<1>(ctx, v, kq_buf.get(), (const int32_t *) idx->data, (float *) dst->data, n_sel, dim, n_heads, r2);
        }
    } else {
        const dim3 grid((dim + 255) / 256, n_heads);
        qsa_kqv_unpermuted_k80<<<grid, 256, 0, stream>>>(
            (const half *) v->data, kq_buf.get(), (const int32_t *) idx->data, (float *) dst->data,
            dim, n_sel, r2, v->nb[1] / sizeof(half), v->nb[2] / sizeof(half));
    }
    CUDA_CHECK(cudaGetLastError());
}
