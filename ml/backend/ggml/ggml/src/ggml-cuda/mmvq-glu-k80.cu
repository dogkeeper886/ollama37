#include "mmvq-k80.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// K80 batch-1 split-warp fused gate+up+GLU kernels (#746): warps 0..1 compute gate rows and
// warps 2..3 compute the matching up rows using the exact same ROWS/warp and contiguous DRAM
// stream per warp as mmvq-k80.cu, exchanging reduced gate scalars through 16-64 bytes of shared
// memory before applying GLU. Keeps register footprint identical to mmvq-k80.cu while eliminating
// intermediate gate/up VRAM writes/reads and 2-4 kernel launches per FFN. Also fuses standalone
// MUL_MAT[_ID]+ADD[_ID] biases/residuals and shared-expert scalar gate+add.

static constexpr int MMVQ_GLU_WARPS = 4; // 2 gate warps + 2 up warps per block

struct mmvq_glu_channels {
    const int32_t * ids;
    size_t  x_stride;      // bytes between experts
    int     ny;            // prepared inputs; 1 when every slot shares one
    int64_t y_stride;      // floats between prepared inputs
    int64_t dst_stride;    // floats between dst slots
    const float * bias_g;  // optional per-row or per-expert gate bias
    int64_t bias_g_stride;
    const float * bias_u;  // optional per-row or per-expert up bias
    int64_t bias_u_stride;
    int     glu_op;        // enum ggml_glu_op
    float   alpha;         // SWIGLU_OAI alpha
    float   limit;         // SWIGLU_OAI limit
};

static __device__ __forceinline__ float mmvq_glu_apply(
        const int glu_op, float g, float u, const float alpha, const float limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:
            return (g / (1.0f + expf(-g))) * u;
        case GGML_GLU_OP_GEGLU:
            return (0.5f * g * (1.0f + tanhf(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g)))) * u;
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

static __global__ void mmvq_glu_prep(const float * __restrict__ y, const int64_t y_stride, float * __restrict__ ys,
        float * __restrict__ ysum16, const int k) {
    const int c = blockIdx.y;
    y  += c * y_stride;
    ys += (int64_t) c * k;
    if (ysum16) {
        ysum16 += (int64_t) c * (k / 16);
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < k ? y[i] : 0.0f;
    if (i < k) {
        ys[i] = v;
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFF, v, o, 16);
    }
    if (ysum16 && (i & 15) == 0 && i < k) {
        ysum16[i >> 4] = v;
    }
}

// ============================================================================
// 1. Q4_K split-warp fused gate+up+GLU: 4 rows/warp (8 output rows/block)
// ============================================================================

static constexpr int MMVQ_GLU_Q4_K_ROWS = 4;

static __global__ void __launch_bounds__(WARP_SIZE * MMVQ_GLU_WARPS) mmvq_k80_glu_q4_K(
        const char * __restrict__ xg, const char * __restrict__ xu, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_glu_channels ch) {
    __shared__ float g_buf[2][MMVQ_GLU_Q4_K_ROWS];
    const int c     = blockIdx.y;
    const int e_id  = ch.ids ? ch.ids[c] : 0;
    const int is_up = threadIdx.y >> 1;
    const int wid   = threadIdx.y & 1;
    const char * x  = (is_up ? xu : xg) + (size_t) e_id * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const float * bias = is_up
        ? (ch.bias_u ? ch.bias_u + (size_t) e_id * ch.bias_u_stride : nullptr)
        : (ch.bias_g ? ch.bias_g + (size_t) e_id * ch.bias_g_stride : nullptr);

    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x * 2 + wid) * MMVQ_GLU_Q4_K_ROWS;
    float acc[MMVQ_GLU_Q4_K_ROWS] = {};

    if (row0 < nrows) {
        const int nb   = ncols / QK_K;
        const int bo   = lane >> 3;
        const int j    = (lane & 7) >> 1;
        const int l    = (lane & 1) * 16;
        const int qoff = offsetof(block_q4_K, qs) + 32 * j + l;
        const bool upper = j >= 2;
        const int  sh    = 16 * (j & 1);

        for (int b0 = 0; b0 < nb; b0 += 4) {
            const int b = b0 + bo;
            if (b >= nb) {
                break;
            }
            const int e = b * QK_K + 64 * j + l;
            float4 yl[4], yh[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                yl[w] = __ldg((const float4 *) (ys + e) + w);
                yh[w] = __ldg((const float4 *) (ys + e + 32) + w);
            }
            const float sl     = mmvq_k80_sum16(yl);
            const float sh_sum = mmvq_k80_sum16(yh);

            uint4 hd[MMVQ_GLU_Q4_K_ROWS], qv[MMVQ_GLU_Q4_K_ROWS];
#pragma unroll
            for (int r = 0; r < MMVQ_GLU_Q4_K_ROWS; ++r) {
                const char * bp = x + (size_t) min(row0 + r, nrows - 1) * row_bytes + (size_t) b * sizeof(block_q4_K);
                hd[r] = __ldg((const uint4 *) bp);
                qv[r] = __ldg((const uint4 *) (bp + qoff));
            }
#pragma unroll
            for (int r = 0; r < MMVQ_GLU_Q4_K_ROWS; ++r) {
                const float d    = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF)));
                const float dmin = __half2float(__ushort_as_half((unsigned short) (hd[r].x >> 16)));
                const uint32_t a = hd[r].y >> sh, m = hd[r].z >> sh, cv = hd[r].w >> sh;
                const uint32_t scw = upper ? (cv & 0x0F0Fu) | ((a >> 2) & 0x3030u) : a & 0x3F3Fu;
                const uint32_t mw  = upper ? ((cv >> 4) & 0x0F0Fu) | ((m >> 2) & 0x3030u) : m & 0x3F3Fu;

                const uint32_t q[4] = { qv[r].x, qv[r].y, qv[r].z, qv[r].w };
                float al = 0.0f, ah = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t lo = q[w] & 0x0F0F0F0Fu, hi = (q[w] >> 4) & 0x0F0F0F0Fu;
                    al = fmaf(mmvq_k80_byte<0>(lo) - 8388608.0f, yl[w].x, al);
                    al = fmaf(mmvq_k80_byte<1>(lo) - 8388608.0f, yl[w].y, al);
                    al = fmaf(mmvq_k80_byte<2>(lo) - 8388608.0f, yl[w].z, al);
                    al = fmaf(mmvq_k80_byte<3>(lo) - 8388608.0f, yl[w].w, al);
                    ah = fmaf(mmvq_k80_byte<0>(hi) - 8388608.0f, yh[w].x, ah);
                    ah = fmaf(mmvq_k80_byte<1>(hi) - 8388608.0f, yh[w].y, ah);
                    ah = fmaf(mmvq_k80_byte<2>(hi) - 8388608.0f, yh[w].z, ah);
                    ah = fmaf(mmvq_k80_byte<3>(hi) - 8388608.0f, yh[w].w, ah);
                }
                const float dot  = mmvq_k80_magic(scw & 0xFFu) * al + mmvq_k80_magic(scw >> 8) * ah;
                const float mins = mmvq_k80_magic(mw  & 0xFFu) * sl + mmvq_k80_magic(mw  >> 8) * sh_sum;
                acc[r] += d * dot - dmin * mins;
            }
        }

#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q4_K_ROWS; ++r) {
            float v = warp_reduce_sum(acc[r]);
            if (lane == 0 && row0 + r < nrows) {
                if (bias) {
                    v += bias[row0 + r];
                }
                if (!is_up) {
                    g_buf[wid][r] = v;
                } else {
                    acc[r] = v;
                }
            }
        }
    }
    __syncthreads();
    if (is_up && lane == 0 && row0 < nrows) {
#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q4_K_ROWS; ++r) {
            if (row0 + r < nrows) {
                dst[row0 + r] = mmvq_glu_apply(ch.glu_op, g_buf[wid][r], acc[r], ch.alpha, ch.limit);
            }
        }
    }
}

// ============================================================================
// 2. Q6_K split-warp fused gate+up+GLU: 2 rows/warp (4 output rows/block)
// ============================================================================

static constexpr int MMVQ_GLU_Q6_K_ROWS = 2;

static __global__ void __launch_bounds__(WARP_SIZE * MMVQ_GLU_WARPS) mmvq_k80_glu_q6_K(
        const char * __restrict__ xg, const char * __restrict__ xu, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_glu_channels ch) {
    __shared__ float g_buf[2][MMVQ_GLU_Q6_K_ROWS];
    const int c     = blockIdx.y;
    const int e_id  = ch.ids ? ch.ids[c] : 0;
    const int is_up = threadIdx.y >> 1;
    const int wid   = threadIdx.y & 1;
    const char * x  = (is_up ? xu : xg) + (size_t) e_id * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const float * bias = is_up
        ? (ch.bias_u ? ch.bias_u + (size_t) e_id * ch.bias_u_stride : nullptr)
        : (ch.bias_g ? ch.bias_g + (size_t) e_id * ch.bias_g_stride : nullptr);

    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x * 2 + wid) * MMVQ_GLU_Q6_K_ROWS;
    float acc[MMVQ_GLU_Q6_K_ROWS] = {};

    if (row0 < nrows) {
        const int nb = ncols / QK_K;
        const int bo = lane >> 4;
        const int h  = (lane >> 3) & 1;
        const int l0 = 4 * (lane & 7);
        const int is = l0 >> 4;
        const int ql_off = offsetof(block_q6_K, ql) + 64 * h + l0;
        const int qh_off = offsetof(block_q6_K, qh) + 32 * h + l0;
        const int sc_off = offsetof(block_q6_K, scales) + 8 * h + is;

        for (int b0 = 0; b0 < nb; b0 += 2) {
            const int b = b0 + bo;
            if (b >= nb) {
                break;
            }
            float4 yv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                yv[g] = __ldg((const float4 *) (ys + b * QK_K + 128 * h + 32 * g + l0));
            }
#pragma unroll
            for (int r = 0; r < MMVQ_GLU_Q6_K_ROWS; ++r) {
                const char * bp = x + (size_t) min(row0 + r, nrows - 1) * row_bytes + (size_t) b * sizeof(block_q6_K);
                const uint32_t qa = mmvq_k80_ld4(bp + ql_off);
                const uint32_t qb = mmvq_k80_ld4(bp + ql_off + 32);
                const uint32_t qh = mmvq_k80_ld4(bp + qh_off);
                const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) (bp + offsetof(block_q6_K, d)))));
                const uint32_t q[4] = {
                    ( qa       & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4),
                    ( qb       & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2),
                    ((qa >> 4) & 0x0F0F0F0Fu) |  (qh & 0x30303030u),
                    ((qb >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u) };
                float s = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float dot = (mmvq_k80_byte<0>(q[g]) - (8388608.0f + 32.0f)) * yv[g].x;
                    dot = fmaf(mmvq_k80_byte<1>(q[g]) - (8388608.0f + 32.0f), yv[g].y, dot);
                    dot = fmaf(mmvq_k80_byte<2>(q[g]) - (8388608.0f + 32.0f), yv[g].z, dot);
                    dot = fmaf(mmvq_k80_byte<3>(q[g]) - (8388608.0f + 32.0f), yv[g].w, dot);
                    const float sc = mmvq_k80_magic((uint32_t) (uint8_t) __ldg(bp + sc_off + 2 * g) ^ 0x80u) - 128.0f;
                    s = fmaf(sc, dot, s);
                }
                acc[r] = fmaf(d, s, acc[r]);
            }
        }

#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q6_K_ROWS; ++r) {
            float v = warp_reduce_sum(acc[r]);
            if (lane == 0 && row0 + r < nrows) {
                if (bias) {
                    v += bias[row0 + r];
                }
                if (!is_up) {
                    g_buf[wid][r] = v;
                } else {
                    acc[r] = v;
                }
            }
        }
    }
    __syncthreads();
    if (is_up && lane == 0 && row0 < nrows) {
#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q6_K_ROWS; ++r) {
            if (row0 + r < nrows) {
                dst[row0 + r] = mmvq_glu_apply(ch.glu_op, g_buf[wid][r], acc[r], ch.alpha, ch.limit);
            }
        }
    }
}

// ============================================================================
// 3. Q8_0 split-warp fused gate+up+GLU: 4 rows/warp (8 output rows/block)
// ============================================================================

static constexpr int MMVQ_GLU_Q8_0_ROWS = 4;

static __global__ void __launch_bounds__(WARP_SIZE * MMVQ_GLU_WARPS) mmvq_k80_glu_q8_0(
        const char * __restrict__ xg, const char * __restrict__ xu, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_glu_channels ch) {
    __shared__ float g_buf[2][MMVQ_GLU_Q8_0_ROWS];
    const int c     = blockIdx.y;
    const int e_id  = ch.ids ? ch.ids[c] : 0;
    const int is_up = threadIdx.y >> 1;
    const int wid   = threadIdx.y & 1;
    const char * x  = (is_up ? xu : xg) + (size_t) e_id * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const float * bias = is_up
        ? (ch.bias_u ? ch.bias_u + (size_t) e_id * ch.bias_u_stride : nullptr)
        : (ch.bias_g ? ch.bias_g + (size_t) e_id * ch.bias_g_stride : nullptr);

    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x * 2 + wid) * MMVQ_GLU_Q8_0_ROWS;
    float acc[MMVQ_GLU_Q8_0_ROWS] = {};

    if (row0 < nrows) {
        const int nb   = ncols / QK8_0;
        const int bo   = lane >> 1;
        const int l    = (lane & 1) * 16;
        const int qoff = offsetof(block_q8_0, qs) + l;

        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bo;
            if (b >= nb) {
                break;
            }
            float4 yv[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                yv[w] = __ldg((const float4 *) (ys + b * QK8_0 + l) + w);
            }
#pragma unroll
            for (int r = 0; r < MMVQ_GLU_Q8_0_ROWS; ++r) {
                const char * bp = x + (size_t) min(row0 + r, nrows - 1) * row_bytes + (size_t) b * sizeof(block_q8_0);
                const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) bp)));
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t q = mmvq_k80_ld4(bp + qoff + 4 * w) ^ 0x80808080u;
                    s = fmaf(mmvq_k80_byte<0>(q) - (8388608.0f + 128.0f), yv[w].x, s);
                    s = fmaf(mmvq_k80_byte<1>(q) - (8388608.0f + 128.0f), yv[w].y, s);
                    s = fmaf(mmvq_k80_byte<2>(q) - (8388608.0f + 128.0f), yv[w].z, s);
                    s = fmaf(mmvq_k80_byte<3>(q) - (8388608.0f + 128.0f), yv[w].w, s);
                }
                acc[r] = fmaf(d, s, acc[r]);
            }
        }

#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q8_0_ROWS; ++r) {
            float v = warp_reduce_sum(acc[r]);
            if (lane == 0 && row0 + r < nrows) {
                if (bias) {
                    v += bias[row0 + r];
                }
                if (!is_up) {
                    g_buf[wid][r] = v;
                } else {
                    acc[r] = v;
                }
            }
        }
    }
    __syncthreads();
    if (is_up && lane == 0 && row0 < nrows) {
#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q8_0_ROWS; ++r) {
            if (row0 + r < nrows) {
                dst[row0 + r] = mmvq_glu_apply(ch.glu_op, g_buf[wid][r], acc[r], ch.alpha, ch.limit);
            }
        }
    }
}

// ============================================================================
// 4. Q5_1 split-warp fused gate+up+GLU: 4 rows/warp (8 output rows/block)
// ============================================================================

static constexpr int MMVQ_GLU_Q5_1_ROWS = 4;

static __global__ void __launch_bounds__(WARP_SIZE * MMVQ_GLU_WARPS) mmvq_k80_glu_q5_1(
        const char * __restrict__ xg, const char * __restrict__ xu, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_glu_channels ch) {
    __shared__ float g_buf[2][MMVQ_GLU_Q5_1_ROWS];
    const int c     = blockIdx.y;
    const int e_id  = ch.ids ? ch.ids[c] : 0;
    const int is_up = threadIdx.y >> 1;
    const int wid   = threadIdx.y & 1;
    const char * x  = (is_up ? xu : xg) + (size_t) e_id * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const float * bias = is_up
        ? (ch.bias_u ? ch.bias_u + (size_t) e_id * ch.bias_u_stride : nullptr)
        : (ch.bias_g ? ch.bias_g + (size_t) e_id * ch.bias_g_stride : nullptr);

    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x * 2 + wid) * MMVQ_GLU_Q5_1_ROWS;
    float acc[MMVQ_GLU_Q5_1_ROWS] = {};

    if (row0 < nrows) {
        const int nb   = ncols / QK5_1;
        const int bo   = lane >> 2;
        const int l    = (lane & 3) * 4;
        const int qoff = offsetof(block_q5_1, qs) + l;

        for (int b0 = 0; b0 < nb; b0 += 8) {
            const int b = b0 + bo;
            if (b >= nb) {
                break;
            }
            const float4 yl = __ldg((const float4 *) (ys + b * QK5_1 + l));
            const float4 yh = __ldg((const float4 *) (ys + b * QK5_1 + QK5_1 / 2 + l));
            const float ysum = ((yl.x + yl.y) + (yl.z + yl.w)) + ((yh.x + yh.y) + (yh.z + yh.w));
#pragma unroll
            for (int r = 0; r < MMVQ_GLU_Q5_1_ROWS; ++r) {
                const char * bp = x + (size_t) min(row0 + r, nrows - 1) * row_bytes + (size_t) b * sizeof(block_q5_1);
                const uint2 hd = __ldg((const uint2 *) bp);
                const uint32_t q = __ldg((const uint32_t *) (bp + qoff));
                const float d = __half2float(__ushort_as_half((unsigned short) (hd.x & 0xFFFF)));
                const float m = __half2float(__ushort_as_half((unsigned short) (hd.x >> 16)));
                const uint32_t lo = ( q       & 0x0F0F0F0Fu) | mmvq_k80_q5_1_high((hd.y >> l) & 0xFu);
                const uint32_t hi = ((q >> 4) & 0x0F0F0F0Fu) | mmvq_k80_q5_1_high((hd.y >> (QK5_1 / 2 + l)) & 0xFu);
                float s = (mmvq_k80_byte<0>(lo) - 8388608.0f) * yl.x;
                s = fmaf(mmvq_k80_byte<1>(lo) - 8388608.0f, yl.y, s);
                s = fmaf(mmvq_k80_byte<2>(lo) - 8388608.0f, yl.z, s);
                s = fmaf(mmvq_k80_byte<3>(lo) - 8388608.0f, yl.w, s);
                s = fmaf(mmvq_k80_byte<0>(hi) - 8388608.0f, yh.x, s);
                s = fmaf(mmvq_k80_byte<1>(hi) - 8388608.0f, yh.y, s);
                s = fmaf(mmvq_k80_byte<2>(hi) - 8388608.0f, yh.z, s);
                s = fmaf(mmvq_k80_byte<3>(hi) - 8388608.0f, yh.w, s);
                acc[r] += d * s + m * ysum;
            }
        }

#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q5_1_ROWS; ++r) {
            float v = warp_reduce_sum(acc[r]);
            if (lane == 0 && row0 + r < nrows) {
                if (bias) {
                    v += bias[row0 + r];
                }
                if (!is_up) {
                    g_buf[wid][r] = v;
                } else {
                    acc[r] = v;
                }
            }
        }
    }
    __syncthreads();
    if (is_up && lane == 0 && row0 < nrows) {
#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q5_1_ROWS; ++r) {
            if (row0 + r < nrows) {
                dst[row0 + r] = mmvq_glu_apply(ch.glu_op, g_buf[wid][r], acc[r], ch.alpha, ch.limit);
            }
        }
    }
}

// ============================================================================
// 5. MXFP4 split-warp fused gate+up+GLU: 4 rows/warp (8 output rows/block)
// ============================================================================

static constexpr int MMVQ_GLU_MXFP4_ROWS = 4;

static __global__ void __launch_bounds__(WARP_SIZE * MMVQ_GLU_WARPS) mmvq_k80_glu_mxfp4(
        const char * __restrict__ xg, const char * __restrict__ xu, const float * __restrict__ ys,
        const float * __restrict__ ysum16, float * __restrict__ dst,
        const int ncols, const int nrows, const size_t row_bytes, const mmvq_glu_channels ch) {
    __shared__ float g_buf[2][MMVQ_GLU_MXFP4_ROWS];
    const int c     = blockIdx.y;
    const int e_id  = ch.ids ? ch.ids[c] : 0;
    const int is_up = threadIdx.y >> 1;
    const int wid   = threadIdx.y & 1;
    const char * x  = (is_up ? xu : xg) + (size_t) e_id * ch.x_stride;
    const int cy = c % ch.ny;
    ys     += cy * ch.y_stride;
    ysum16 += (size_t) cy * (ncols / 16);
    dst    += c * ch.dst_stride;
    const float * bias = is_up
        ? (ch.bias_u ? ch.bias_u + (size_t) e_id * ch.bias_u_stride : nullptr)
        : (ch.bias_g ? ch.bias_g + (size_t) e_id * ch.bias_g_stride : nullptr);

    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x * 2 + wid) * MMVQ_GLU_MXFP4_ROWS;
    float acc[MMVQ_GLU_MXFP4_ROWS] = {};

    if (row0 < nrows) {
        const int nb = ncols / QK_MXFP4;

        for (int b = lane; b < nb; b += WARP_SIZE) {
            float4 yl[4], yh[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                yl[w] = __ldg((const float4 *) (ys + b * QK_MXFP4) + w);
                yh[w] = __ldg((const float4 *) (ys + b * QK_MXFP4 + QK_MXFP4 / 2) + w);
            }
            const float ybias = -48.0f * (__ldg(ysum16 + 2 * b) + __ldg(ysum16 + 2 * b + 1));
#pragma unroll
            for (int r = 0; r < MMVQ_GLU_MXFP4_ROWS; ++r) {
                const uint8_t * bp = (const uint8_t *) x + (size_t) min(row0 + r, nrows - 1) * row_bytes + (size_t) b * sizeof(block_mxfp4);
                const float d = ggml_cuda_e8m0_to_fp32(__ldg(bp)) * 0.5f;
                const uintptr_t  qs = (uintptr_t) bp + offsetof(block_mxfp4, qs);
                const uint32_t * wp = (const uint32_t *) (qs & ~(uintptr_t) 3);
                const int        sh = ((int) qs & 3) * 8;
                uint32_t w[5];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[i] = __ldg(wp + i);
                }
                w[4] = __ldg(wp + (sh ? 4 : 3));

                float s = ybias;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t q = __funnelshift_r(w[i], w[i + 1], sh);
                    s = mmvq_k80_mxfp4_dot4(q,       yl[i].x, yh[i].x, yl[i].y, yh[i].y, s);
                    s = mmvq_k80_mxfp4_dot4(q >> 16, yl[i].z, yh[i].z, yl[i].w, yh[i].w, s);
                }
                acc[r] = fmaf(d, s, acc[r]);
            }
        }

#pragma unroll
        for (int r = 0; r < MMVQ_GLU_MXFP4_ROWS; ++r) {
            float v = warp_reduce_sum(acc[r]);
            if (lane == 0 && row0 + r < nrows) {
                if (bias) {
                    v += bias[row0 + r];
                }
                if (!is_up) {
                    g_buf[wid][r] = v;
                } else {
                    acc[r] = v;
                }
            }
        }
    }
    __syncthreads();
    if (is_up && lane == 0 && row0 < nrows) {
#pragma unroll
        for (int r = 0; r < MMVQ_GLU_MXFP4_ROWS; ++r) {
            if (row0 + r < nrows) {
                dst[row0 + r] = mmvq_glu_apply(ch.glu_op, g_buf[wid][r], acc[r], ch.alpha, ch.limit);
            }
        }
    }
}

// ============================================================================
// 6. IQ4_NL split-warp fused gate+up+GLU: 8 rows/warp (16 output rows/block)
// ============================================================================

static constexpr int MMVQ_GLU_IQ4_NL_ROWS = 8;

static __global__ void __launch_bounds__(WARP_SIZE * MMVQ_GLU_WARPS) mmvq_k80_glu_iq4_nl(
        const char * __restrict__ xg, const char * __restrict__ xu, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_glu_channels ch) {
    __shared__ float g_buf[2][MMVQ_GLU_IQ4_NL_ROWS];
    const int c     = blockIdx.y;
    const int e_id  = ch.ids ? ch.ids[c] : 0;
    const int is_up = threadIdx.y >> 1;
    const int wid   = threadIdx.y & 1;
    const char * x  = (is_up ? xu : xg) + (size_t) e_id * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const float * bias = is_up
        ? (ch.bias_u ? ch.bias_u + (size_t) e_id * ch.bias_u_stride : nullptr)
        : (ch.bias_g ? ch.bias_g + (size_t) e_id * ch.bias_g_stride : nullptr);

    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x * 2 + wid) * MMVQ_GLU_IQ4_NL_ROWS;
    float acc[MMVQ_GLU_IQ4_NL_ROWS] = {};

    if (row0 < nrows) {
        const int nb   = ncols / QK4_NL;
        const int bo   = lane >> 1;
        const int l    = (lane & 1) * 8;
        const int qoff = offsetof(block_iq4_nl, qs) + l;

        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bo;
            if (b >= nb) {
                break;
            }
            float4 yl[2], yh[2];
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                yl[w] = __ldg((const float4 *) (ys + b * QK4_NL + l) + w);
                yh[w] = __ldg((const float4 *) (ys + b * QK4_NL + QK4_NL / 2 + l) + w);
            }
#pragma unroll
            for (int r = 0; r < MMVQ_GLU_IQ4_NL_ROWS; ++r) {
                const char * bp = x + (size_t) min(row0 + r, nrows - 1) * row_bytes + (size_t) b * sizeof(block_iq4_nl);
                const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) bp)));
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const uint32_t q = mmvq_k80_ld4(bp + qoff + 4 * w);
                    const uint32_t a = k80_iq4nl_lookup4(q), e = k80_iq4nl_lookup4(q >> 16);
                    s = fmaf(mmvq_k80_byte<0>(a) - (8388608.0f + 128.0f), yl[w].x, s);
                    s = fmaf(mmvq_k80_byte<1>(a) - (8388608.0f + 128.0f), yh[w].x, s);
                    s = fmaf(mmvq_k80_byte<2>(a) - (8388608.0f + 128.0f), yl[w].y, s);
                    s = fmaf(mmvq_k80_byte<3>(a) - (8388608.0f + 128.0f), yh[w].y, s);
                    s = fmaf(mmvq_k80_byte<0>(e) - (8388608.0f + 128.0f), yl[w].z, s);
                    s = fmaf(mmvq_k80_byte<1>(e) - (8388608.0f + 128.0f), yh[w].z, s);
                    s = fmaf(mmvq_k80_byte<2>(e) - (8388608.0f + 128.0f), yl[w].w, s);
                    s = fmaf(mmvq_k80_byte<3>(e) - (8388608.0f + 128.0f), yh[w].w, s);
                }
                acc[r] = fmaf(d, s, acc[r]);
            }
        }

#pragma unroll
        for (int r = 0; r < MMVQ_GLU_IQ4_NL_ROWS; ++r) {
            float v = warp_reduce_sum(acc[r]);
            if (lane == 0 && row0 + r < nrows) {
                if (bias) {
                    v += bias[row0 + r];
                }
                if (!is_up) {
                    g_buf[wid][r] = v;
                } else {
                    acc[r] = v;
                }
            }
        }
    }
    __syncthreads();
    if (is_up && lane == 0 && row0 < nrows) {
#pragma unroll
        for (int r = 0; r < MMVQ_GLU_IQ4_NL_ROWS; ++r) {
            if (row0 + r < nrows) {
                dst[row0 + r] = mmvq_glu_apply(ch.glu_op, g_buf[wid][r], acc[r], ch.alpha, ch.limit);
            }
        }
    }
}

// ============================================================================
// 7. Q2_0 split-warp fused gate+up+GLU: 8 rows/warp (16 output rows/block)
// ============================================================================

static constexpr int MMVQ_GLU_Q2_0_ROWS = 8;

static __global__ void __launch_bounds__(WARP_SIZE * MMVQ_GLU_WARPS) mmvq_k80_glu_q2_0(
        const char * __restrict__ xg, const char * __restrict__ xu, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_glu_channels ch) {
    __shared__ float g_buf[2][MMVQ_GLU_Q2_0_ROWS];
    const int c     = blockIdx.y;
    const int e_id  = ch.ids ? ch.ids[c] : 0;
    const int is_up = threadIdx.y >> 1;
    const int wid   = threadIdx.y & 1;
    const char * x  = (is_up ? xu : xg) + (size_t) e_id * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const float * bias = is_up
        ? (ch.bias_u ? ch.bias_u + (size_t) e_id * ch.bias_u_stride : nullptr)
        : (ch.bias_g ? ch.bias_g + (size_t) e_id * ch.bias_g_stride : nullptr);

    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x * 2 + wid) * MMVQ_GLU_Q2_0_ROWS;
    float acc[MMVQ_GLU_Q2_0_ROWS] = {};

    if (row0 < nrows) {
        const int nb   = ncols / QK2_0;
        const int bo   = lane >> 2;
        const int j    = lane & 3;
        const int qoff = offsetof(block_q2_0, qs) + 4 * j;

        for (int b0 = 0; b0 < nb; b0 += 8) {
            const int b = b0 + bo;
            if (b >= nb) {
                break;
            }
            float4 yv[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                yv[w] = __ldg((const float4 *) (ys + b * QK2_0 + 16 * j) + w);
            }
#pragma unroll
            for (int r = 0; r < MMVQ_GLU_Q2_0_ROWS; ++r) {
                const char * bp = x + (size_t) min(row0 + r, nrows - 1) * row_bytes + (size_t) b * sizeof(block_q2_0);
                const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) bp)));
                const uint32_t q  = mmvq_k80_ld4(bp + qoff);
                const uint32_t e0 = __byte_perm(0x03020100u, 0x03020100u, q);
                const uint32_t o0 = __byte_perm(0x03020100u, 0x03020100u, q >> 2);
                const uint32_t e1 = __byte_perm(0x03020100u, 0x03020100u, q >> 16);
                const uint32_t o1 = __byte_perm(0x03020100u, 0x03020100u, q >> 18);
                float s = (mmvq_k80_byte<0>(e0) - (8388608.0f + 1.0f)) * yv[0].x;
                s = fmaf(mmvq_k80_byte<0>(o0) - (8388608.0f + 1.0f), yv[0].y, s);
                s = fmaf(mmvq_k80_byte<1>(e0) - (8388608.0f + 1.0f), yv[0].z, s);
                s = fmaf(mmvq_k80_byte<1>(o0) - (8388608.0f + 1.0f), yv[0].w, s);
                s = fmaf(mmvq_k80_byte<2>(e0) - (8388608.0f + 1.0f), yv[1].x, s);
                s = fmaf(mmvq_k80_byte<2>(o0) - (8388608.0f + 1.0f), yv[1].y, s);
                s = fmaf(mmvq_k80_byte<3>(e0) - (8388608.0f + 1.0f), yv[1].z, s);
                s = fmaf(mmvq_k80_byte<3>(o0) - (8388608.0f + 1.0f), yv[1].w, s);
                s = fmaf(mmvq_k80_byte<0>(e1) - (8388608.0f + 1.0f), yv[2].x, s);
                s = fmaf(mmvq_k80_byte<0>(o1) - (8388608.0f + 1.0f), yv[2].y, s);
                s = fmaf(mmvq_k80_byte<1>(e1) - (8388608.0f + 1.0f), yv[2].z, s);
                s = fmaf(mmvq_k80_byte<1>(o1) - (8388608.0f + 1.0f), yv[2].w, s);
                s = fmaf(mmvq_k80_byte<2>(e1) - (8388608.0f + 1.0f), yv[3].x, s);
                s = fmaf(mmvq_k80_byte<2>(o1) - (8388608.0f + 1.0f), yv[3].y, s);
                s = fmaf(mmvq_k80_byte<3>(e1) - (8388608.0f + 1.0f), yv[3].z, s);
                s = fmaf(mmvq_k80_byte<3>(o1) - (8388608.0f + 1.0f), yv[3].w, s);
                acc[r] = fmaf(d, s, acc[r]);
            }
        }

#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q2_0_ROWS; ++r) {
            float v = warp_reduce_sum(acc[r]);
            if (lane == 0 && row0 + r < nrows) {
                if (bias) {
                    v += bias[row0 + r];
                }
                if (!is_up) {
                    g_buf[wid][r] = v;
                } else {
                    acc[r] = v;
                }
            }
        }
    }
    __syncthreads();
    if (is_up && lane == 0 && row0 < nrows) {
#pragma unroll
        for (int r = 0; r < MMVQ_GLU_Q2_0_ROWS; ++r) {
            if (row0 + r < nrows) {
                dst[row0 + r] = mmvq_glu_apply(ch.glu_op, g_buf[wid][r], acc[r], ch.alpha, ch.limit);
            }
        }
    }
}

// ============================================================================
// Launcher for split-warp fused gate+up+GLU
// ============================================================================

static void mmvq_glu_launch(
        ggml_backend_cuda_context & ctx, const ggml_type type,
        const char * xg, const char * xu, const float * src1, const int64_t src1_stride,
        const int ncols, const int nrows, const size_t row_bytes, const int nslots,
        mmvq_glu_channels ch, float * dst, bool force_stage) {
    cudaStream_t stream = ctx.stream();
    const bool in_place = !force_stage && type != GGML_TYPE_MXFP4
        && (uintptr_t) src1 % 16 == 0 && src1_stride % 4 == 0;

    ggml_cuda_pool_alloc<float> ys(ctx.pool());
    ggml_cuda_pool_alloc<float> ysum16(ctx.pool());
    const float * y = src1;
    if (in_place) {
        ch.y_stride = src1_stride;
    } else {
        ys.alloc((size_t) ncols * ch.ny);
        if (type == GGML_TYPE_MXFP4) {
            ysum16.alloc((size_t) (ncols / 16) * ch.ny);
        }
        mmvq_glu_prep<<<dim3((ncols + 255) / 256, ch.ny), 256, 0, stream>>>(src1, src1_stride, ys.get(), ysum16.get(), ncols);
        ch.y_stride = ncols;
        y = ys.get();
    }

    const dim3 block_dims(WARP_SIZE, MMVQ_GLU_WARPS, 1);
    if (type == GGML_TYPE_MXFP4) {
        const int rpb = MMVQ_GLU_MXFP4_ROWS * 2;
        mmvq_k80_glu_mxfp4<<<dim3((nrows + rpb - 1) / rpb, nslots), block_dims, 0, stream>>>(
            xg, xu, y, ysum16.get(), dst, ncols, nrows, row_bytes, ch);
    } else if (type == GGML_TYPE_Q5_1) {
        const int rpb = MMVQ_GLU_Q5_1_ROWS * 2;
        mmvq_k80_glu_q5_1<<<dim3((nrows + rpb - 1) / rpb, nslots), block_dims, 0, stream>>>(
            xg, xu, y, dst, ncols, nrows, row_bytes, ch);
    } else if (type == GGML_TYPE_Q8_0) {
        const int rpb = MMVQ_GLU_Q8_0_ROWS * 2;
        mmvq_k80_glu_q8_0<<<dim3((nrows + rpb - 1) / rpb, nslots), block_dims, 0, stream>>>(
            xg, xu, y, dst, ncols, nrows, row_bytes, ch);
    } else if (type == GGML_TYPE_Q2_0) {
        const int rpb = MMVQ_GLU_Q2_0_ROWS * 2;
        mmvq_k80_glu_q2_0<<<dim3((nrows + rpb - 1) / rpb, nslots), block_dims, 0, stream>>>(
            xg, xu, y, dst, ncols, nrows, row_bytes, ch);
    } else if (type == GGML_TYPE_IQ4_NL) {
        const int rpb = MMVQ_GLU_IQ4_NL_ROWS * 2;
        mmvq_k80_glu_iq4_nl<<<dim3((nrows + rpb - 1) / rpb, nslots), block_dims, 0, stream>>>(
            xg, xu, y, dst, ncols, nrows, row_bytes, ch);
    } else if (type == GGML_TYPE_Q6_K) {
        const int rpb = MMVQ_GLU_Q6_K_ROWS * 2;
        mmvq_k80_glu_q6_K<<<dim3((nrows + rpb - 1) / rpb, nslots), block_dims, 0, stream>>>(
            xg, xu, y, dst, ncols, nrows, row_bytes, ch);
    } else {
        const int rpb = MMVQ_GLU_Q4_K_ROWS * 2;
        mmvq_k80_glu_q4_K<<<dim3((nrows + rpb - 1) / rpb, nslots), block_dims, 0, stream>>>(
            xg, xu, y, dst, ncols, nrows, row_bytes, ch);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Shared-expert scalar gate + add kernel:
//   dst[j] = moe_out[j] + shared_out[j] * sigmoid(s[0])
// ============================================================================

static __global__ void mmvq_k80_shared_gate_add_f32(
        const float * __restrict__ moe_out, const float * __restrict__ shared_out,
        const float * __restrict__ s, float * __restrict__ dst, const int64_t n) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) {
        return;
    }
    const float g = 1.0f / (1.0f + expf(-s[0]));
    dst[j] = __fadd_rn(moe_out[j], __fmul_rn(shared_out[j], g));
}

// ============================================================================
// Graph Matchers
// ============================================================================

static inline bool mg_is_meta(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE
        || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

static inline int mg_next_real(const ggml_cgraph * cgraph, int k) {
    while (k < cgraph->n_nodes && mg_is_meta(cgraph->nodes[k])) {
        ++k;
    }
    return k;
}

static inline int mg_uses(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t h = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (!ggml_bitset_get(cgraph->visited_hash_set.used, h)) {
        return -1;
    }
    return cgraph->use_counts[h];
}

static inline size_t mg_span_bytes(const ggml_tensor * t) {
    size_t span = ggml_nbytes(t);
    size_t ext  = ggml_type_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            ext += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return std::max(span, ext);
}

static inline bool mg_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + mg_span_bytes(b) && b0 < a0 + mg_span_bytes(a);
}

static inline bool mg_supported_glu(const ggml_tensor * glu) {
    if (glu->op != GGML_OP_GLU || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_REGLU:
        case GGML_GLU_OP_GEGLU:
        case GGML_GLU_OP_SWIGLU:
        case GGML_GLU_OP_SWIGLU_OAI:
        case GGML_GLU_OP_GEGLU_QUICK:
            return true;
        default:
            return false;
    }
}

static inline bool mg_is_device_buft(const ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * t) {
    return t && t->buffer && t->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device);
}

// Match optional ADD (for MUL_MAT) or ADD_ID (for MUL_MAT_ID) right after mm.
static bool mg_match_bias(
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

// Pattern A & B: fused gate+up+GLU (separate or concatenated, dense or MoE, with optional biases).
static int mg_try_fuse_gate_up_glu(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int cc) {
    const ggml_tensor * mm0 = cgraph->nodes[i];
    const bool is_id = (mm0->op == GGML_OP_MUL_MAT_ID);
    if (!is_id && mm0->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    if (mm0->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return 0;
    }
    if (!mg_is_device_buft(cuda_ctx, mm0->src[0])) {
        return 0;
    }
    if (is_id) {
        if (!ggml_cuda_should_use_mmvq_k80_id(mm0->src[0], mm0->src[1], mm0->src[2], mm0, cc)) {
            return 0;
        }
    } else {
        if (!ggml_cuda_should_use_mmvq_k80(mm0->src[0], mm0->src[1], mm0, cc)) {
            return 0;
        }
    }

    const int u0 = mg_uses(cgraph, mm0);

    // --- Pattern B: concatenated gate_up (single MUL_MAT[_ID] + [VIEW, VIEW] + GLU) ---
    if (u0 == 1 || u0 == 2) {
        const int k_glu = mg_next_real(cgraph, i + 1);
        if (k_glu < cgraph->n_nodes && mg_supported_glu(cgraph->nodes[k_glu])) {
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
                        && mg_uses(cgraph, glu->src[0]) == 1 && mg_uses(cgraph, glu->src[1]) == 1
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
                    if (ids && mg_overlap(glu, ids)) {
                        return 0;
                    }
                    const char * base = (const char *) w->data;
                    const size_t half_row_bytes = (size_t) n_ff * w->nb[1];
                    const char * xg = swapped ? (base + half_row_bytes) : base;
                    const char * xu = swapped ? base : (base + half_row_bytes);

                    mmvq_glu_channels ch = {};
                    ch.ids        = ids ? (const int32_t *) ids->data : nullptr;
                    ch.x_stride   = is_id ? w->nb[2] : 0;
                    ch.ny         = is_id ? (int) src1->ne[1] : 1;
                    ch.dst_stride = is_id ? (int64_t) (glu->nb[1] / sizeof(float)) : 0;
                    ch.glu_op     = ggml_get_glu_op(glu);
                    if (ch.glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                        ch.alpha = ggml_get_op_params_f32(glu, 2);
                        ch.limit = ggml_get_op_params_f32(glu, 3);
                    }
                    const int nslots = is_id ? (int) ids->ne[0] : 1;
                    const int64_t src1_stride = is_id ? (int64_t) (src1->nb[1] / sizeof(float)) : 0;
                    const bool force_stage = mg_overlap(glu, src1);
                    mmvq_glu_launch(*cuda_ctx, w->type, xg, xu, (const float *) src1->data, src1_stride,
                        (int) w->ne[0], (int) n_ff, w->nb[1], nslots, ch, (float *) glu->data, force_stage);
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
    const int k_b0 = mg_next_real(cgraph, i + 1);
    if (mg_match_bias(cgraph, mm0, is_id, k_b0, res0, bias0, k_after0)) {
        if ((res0->flags & GGML_TENSOR_FLAG_OUTPUT) || mg_uses(cgraph, res0) != 1) {
            return 0;
        }
    }

    const int k_mm1 = mg_next_real(cgraph, k_after0 + 1);
    if (k_mm1 >= cgraph->n_nodes || cgraph->nodes[k_mm1]->op != mm0->op) {
        return 0;
    }
    const ggml_tensor * mm1 = cgraph->nodes[k_mm1];
    if ((mm1->flags & GGML_TENSOR_FLAG_OUTPUT) || mg_uses(cgraph, mm1) != 1 || !mg_is_device_buft(cuda_ctx, mm1->src[0])) {
        return 0;
    }
    if (mm1->src[0]->type != mm0->src[0]->type || mm1->src[1] != mm0->src[1]
        || !ggml_are_same_shape(mm1->src[0], mm0->src[0]) || !ggml_are_same_shape(mm1, mm0)) {
        return 0;
    }
    if (is_id) {
        if (mm1->src[2] != mm0->src[2] || !ggml_cuda_should_use_mmvq_k80_id(mm1->src[0], mm1->src[1], mm1->src[2], mm1, cc)) {
            return 0;
        }
    } else {
        if (!ggml_cuda_should_use_mmvq_k80(mm1->src[0], mm1->src[1], mm1, cc)) {
            return 0;
        }
    }

    const ggml_tensor * res1  = mm1;
    const ggml_tensor * bias1 = nullptr;
    int k_after1 = k_mm1;
    const int k_b1 = mg_next_real(cgraph, k_mm1 + 1);
    if (mg_match_bias(cgraph, mm1, is_id, k_b1, res1, bias1, k_after1)) {
        if ((res1->flags & GGML_TENSOR_FLAG_OUTPUT) || mg_uses(cgraph, res1) != 1) {
            return 0;
        }
    }

    const int k_glu = mg_next_real(cgraph, k_after1 + 1);
    if (k_glu >= cgraph->n_nodes || !mg_supported_glu(cgraph->nodes[k_glu])) {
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
    if ((ids && mg_overlap(glu, ids)) || (bg && mg_overlap(glu, bg)) || (bu && mg_overlap(glu, bu))) {
        return 0;
    }

    mmvq_glu_channels ch = {};
    ch.ids           = ids ? (const int32_t *) ids->data : nullptr;
    ch.x_stride      = is_id ? wg->nb[2] : 0;
    ch.ny            = is_id ? (int) src1->ne[1] : 1;
    ch.dst_stride    = is_id ? (int64_t) (glu->nb[1] / sizeof(float)) : 0;
    ch.bias_g        = bg ? (const float *) bg->data : nullptr;
    ch.bias_g_stride = (bg && is_id) ? (int64_t) (bg->nb[1] / sizeof(float)) : 0;
    ch.bias_u        = bu ? (const float *) bu->data : nullptr;
    ch.bias_u_stride = (bu && is_id) ? (int64_t) (bu->nb[1] / sizeof(float)) : 0;
    ch.glu_op        = ggml_get_glu_op(glu);
    if (ch.glu_op == GGML_GLU_OP_SWIGLU_OAI) {
        ch.alpha = ggml_get_op_params_f32(glu, 2);
        ch.limit = ggml_get_op_params_f32(glu, 3);
    }

    const int nslots = is_id ? (int) ids->ne[0] : 1;
    const int64_t src1_stride = is_id ? (int64_t) (src1->nb[1] / sizeof(float)) : 0;
    const bool force_stage = mg_overlap(glu, src1);
    mmvq_glu_launch(*cuda_ctx, wg->type, (const char *) wg->data, (const char *) wu->data,
        (const float *) src1->data, src1_stride,
        (int) wg->ne[0], (int) wg->ne[1], wg->nb[1], nslots, ch, (float *) glu->data, force_stage);
    return k_glu - i;
}

// Pattern C: standalone MUL_MAT + ADD or MUL_MAT_ID + ADD_ID (e.g. gpt-oss:20b ffn_down_exps or residual add).
static int mg_try_fuse_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int cc) {
    const ggml_tensor * mm = cgraph->nodes[i];
    const bool is_id = (mm->op == GGML_OP_MUL_MAT_ID);
    if (!is_id && mm->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || mg_uses(cgraph, mm) != 1 || !mg_is_device_buft(cuda_ctx, mm->src[0])) {
        return 0;
    }
    if (is_id) {
        if (!ggml_cuda_should_use_mmvq_k80_id(mm->src[0], mm->src[1], mm->src[2], mm, cc)) {
            return 0;
        }
    } else {
        if (!ggml_cuda_should_use_mmvq_k80(mm->src[0], mm->src[1], mm, cc)) {
            return 0;
        }
    }

    const ggml_tensor * out_node = nullptr;
    const ggml_tensor * bias_t   = nullptr;
    int k_out = i;
    if (!mg_match_bias(cgraph, mm, is_id, mg_next_real(cgraph, i + 1), out_node, bias_t, k_out)) {
        return 0;
    }
    ggml_tensor * dst = cgraph->nodes[k_out];
    const ggml_tensor * ids = is_id ? mm->src[2] : nullptr;
    if ((ids && mg_overlap(dst, ids)) || mg_overlap(dst, bias_t)) {
        return 0;
    }
    const bool force_stage = mg_overlap(dst, mm->src[1]);
    if (is_id) {
        ggml_cuda_mul_mat_vec_q_k80_id(*cuda_ctx, mm->src[0], mm->src[1], mm->src[2], dst,
            (const float *) bias_t->data, (int64_t) (bias_t->nb[1] / sizeof(float)), force_stage);
    } else {
        ggml_cuda_mul_mat_vec_q_k80(*cuda_ctx, mm->src[0], mm->src[1], dst,
            (const float *) bias_t->data, 0, force_stage);
    }
    return k_out - i;
}

// Pattern D: shared-expert scalar gate + add: UNARY(SIGMOID) + REPEAT + MUL + ADD -> 1 launch.
static int mg_try_fuse_shared_gate_add(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * sig = cgraph->nodes[i];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID
        || sig->type != GGML_TYPE_F32 || (sig->flags & GGML_TENSOR_FLAG_OUTPUT) || mg_uses(cgraph, sig) != 1) {
        return 0;
    }
    const ggml_tensor * s = sig->src[0];
    if (!s || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || ggml_nelements(s) != 1) {
        return 0;
    }

    const int k_rep = mg_next_real(cgraph, i + 1);
    if (k_rep >= cgraph->n_nodes || cgraph->nodes[k_rep]->op != GGML_OP_REPEAT) {
        return 0;
    }
    const ggml_tensor * rep = cgraph->nodes[k_rep];
    if (rep->src[0] != sig || rep->type != GGML_TYPE_F32 || !ggml_is_contiguous(rep)
        || (rep->flags & GGML_TENSOR_FLAG_OUTPUT) || mg_uses(cgraph, rep) != 1
        || rep->ne[1] != 1 || rep->ne[2] != 1 || rep->ne[3] != 1) {
        return 0;
    }

    const int k_mul = mg_next_real(cgraph, k_rep + 1);
    if (k_mul >= cgraph->n_nodes || cgraph->nodes[k_mul]->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[k_mul];
    if (mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)
        || mg_uses(cgraph, mul) != 1 || (mul->src[0] != rep && mul->src[1] != rep)) {
        return 0;
    }
    const ggml_tensor * shared_out = (mul->src[0] == rep) ? mul->src[1] : mul->src[0];
    if (!shared_out || shared_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(shared_out)
        || !ggml_are_same_shape(shared_out, rep)) {
        return 0;
    }

    const int k_add = mg_next_real(cgraph, k_mul + 1);
    if (k_add >= cgraph->n_nodes || cgraph->nodes[k_add]->op != GGML_OP_ADD) {
        return 0;
    }
    ggml_tensor * add = cgraph->nodes[k_add];
    if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add)
        || (add->src[0] != mul && add->src[1] != mul)) {
        return 0;
    }
    const ggml_tensor * moe_out = (add->src[0] == mul) ? add->src[1] : add->src[0];
    if (!moe_out || moe_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe_out)
        || !ggml_are_same_shape(moe_out, rep) || !ggml_are_same_shape(add, rep)) {
        return 0;
    }

    if (mg_overlap(add, s)
        || (add->data != moe_out->data && mg_overlap(add, moe_out))
        || (add->data != shared_out->data && mg_overlap(add, shared_out))) {
        return 0;
    }

    const int64_t n = ggml_nelements(add);
    mmvq_k80_shared_gate_add_f32<<<(n + 255) / 256, 256, 0, cuda_ctx->stream()>>>(
        (const float *) moe_out->data, (const float *) shared_out->data, (const float *) s->data,
        (float *) add->data, n);
    CUDA_CHECK(cudaGetLastError());
    return k_add - i;
}

int ggml_cuda_try_fuse_mmvq_k80(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return 0;
    }
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            // Quantized mmvq-k80 kernels are Kepler-specific; sm_61+ uses dp4a mmvq.
            if (cc >= 500) {
                return 0;
            }
            if (int n = mg_try_fuse_gate_up_glu(cuda_ctx, cgraph, i, cc)) {
                return n;
            }
            return mg_try_fuse_bias(cuda_ctx, cgraph, i, cc);
        case GGML_OP_UNARY:
            // Pure FP32 shared-expert scalar gate + add fusion benefits all NVIDIA GPUs (#786).
            return mg_try_fuse_shared_gate_add(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}
