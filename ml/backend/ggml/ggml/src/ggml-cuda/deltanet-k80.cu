#include "deltanet-k80.cuh"
#include "gated-delta.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// ============================================================================
// Helpers
// ============================================================================

static inline bool dn_is_meta(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE
        || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

static inline int dn_next_real(const ggml_cgraph * cgraph, int k) {
    while (k < cgraph->n_nodes && dn_is_meta(cgraph->nodes[k])) {
        ++k;
    }
    return k;
}

static inline int dn_uses(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t h = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (!ggml_bitset_get(cgraph->visited_hash_set.used, h)) {
        return -1;
    }
    return cgraph->use_counts[h];
}

static inline size_t dn_span_bytes(const ggml_tensor * t) {
    size_t span = ggml_nbytes(t);
    size_t ext  = ggml_type_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            ext += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return std::max(span, ext);
}

static inline bool dn_overlap_range(const void * a, size_t as, const void * b, size_t bs) {
    const char * a0 = (const char *) a;
    const char * b0 = (const char *) b;
    return a0 < b0 + bs && b0 < a0 + as;
}

static inline bool dn_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    return dn_overlap_range(a->data, dn_span_bytes(a), b->data, dn_span_bytes(b));
}

static inline void dn_advance_cpy_indirection(ggml_backend_cuda_context * cuda_ctx) {
#if defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS) || defined(GGML_MUSA_GRAPHS)
    if (cuda_ctx->cuda_graph && cuda_ctx->cuda_graph->use_cpy_indirection) {
        cuda_ctx->cuda_graph->graph_cpynode_index++;
    }
#else
    GGML_UNUSED(cuda_ctx);
#endif
}

// ============================================================================
// 1. SSM-Conv History + State Update + Conv + SiLU
//    Replaces CONCAT + CONT + CPY + SSM_CONV + SILU (4 launches -> 1 on T<=32,
//    and eliminates CONCAT + CONT on T>32 prefill).
// ============================================================================

static __device__ __forceinline__ float dn_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float dn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float dn_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

template <int K>
static __global__ void __launch_bounds__(128) ssm_conv_hist_state_silu_f32(
        const float * __restrict__ past, const int64_t past_s2,
        const float * __restrict__ cur,  const int64_t cur_s1, const int64_t cur_s2,
        const float * __restrict__ w_ptr, const int64_t w_s1,
        float * __restrict__ state_dst, const int64_t st_s2,
        float * __restrict__ conv_dst,  const int64_t dst_s1, const int64_t dst_s2,
        const int C, const int T) {
    constexpr int K1 = K - 1;
    const int s = blockIdx.x;
    const int c = blockIdx.y * 128 + threadIdx.x;
    if (c >= C) {
        return;
    }

    const float * wc = w_ptr + (int64_t) c * w_s1;
    float w[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        w[j] = wc[j];
    }

    const float * pc = past + (int64_t) s * past_s2 + (int64_t) c * K1;
    float h[K1];
#pragma unroll
    for (int j = 0; j < K1; ++j) {
        h[j] = pc[j];
    }

    const float * xc = cur + (int64_t) s * cur_s2 + c;
    float *       yc = conv_dst + (int64_t) s * dst_s2 + c;

    for (int t = 0; t < T; ++t) {
        const float xt = xc[(int64_t) t * cur_s1];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < K1; ++j) {
            sum += h[j] * w[j];
        }
        sum += xt * w[K1];
        yc[(int64_t) t * dst_s1] = dn_silu(sum);

#pragma unroll
        for (int j = 0; j < K1 - 1; ++j) {
            h[j] = h[j + 1];
        }
        h[K1 - 1] = xt;
    }

    float * sc = state_dst + (int64_t) s * st_s2 + (int64_t) c * K1;
#pragma unroll
    for (int j = 0; j < K1; ++j) {
        sc[j] = h[j];
    }
}

// Long-token prefill (T > 32): reads past (for t < K-1) and cur directly without CONCAT.
template <int K, int SPLIT_T>
static __global__ void __launch_bounds__(128) ssm_conv_hist_long_silu_f32(
        const float * __restrict__ past, const int64_t past_s2,
        const float * __restrict__ cur,  const int64_t cur_s1, const int64_t cur_s2,
        const float * __restrict__ w_ptr, const int64_t w_s1,
        float * __restrict__ conv_dst,   const int64_t dst_s1, const int64_t dst_s2,
        const int C, const int T) {
    constexpr int K1 = K - 1;
    const int s  = blockIdx.x;
    const int c  = blockIdx.y * 128 + threadIdx.x;
    const int t0 = blockIdx.z * SPLIT_T;
    if (c >= C || t0 >= T) {
        return;
    }
    const int t1 = min(t0 + SPLIT_T, T);

    const float * wc = w_ptr + (int64_t) c * w_s1;
    float w[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        w[j] = wc[j];
    }

    const float * pc = past + (int64_t) s * past_s2 + (int64_t) c * K1;
    const float * xc = cur + (int64_t) s * cur_s2 + c;
    float *       yc = conv_dst + (int64_t) s * dst_s2 + c;

    float h[K1];
#pragma unroll
    for (int j = 0; j < K1; ++j) {
        const int idx = t0 + j - K1;
        h[j] = (idx < 0) ? pc[idx + K1] : xc[(int64_t) idx * cur_s1];
    }

    for (int t = t0; t < t1; ++t) {
        const float xt = xc[(int64_t) t * cur_s1];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < K1; ++j) {
            sum += h[j] * w[j];
        }
        sum += xt * w[K1];
        yc[(int64_t) t * dst_s1] = dn_silu(sum);

#pragma unroll
        for (int j = 0; j < K1 - 1; ++j) {
            h[j] = h[j + 1];
        }
        h[K1 - 1] = xt;
    }
}

// Companion state write for T > 32 (T >= K-1): copies last K-1 tokens of cur to state_dst.
template <int K>
static __global__ void __launch_bounds__(128) ssm_conv_write_state_f32(
        const float * __restrict__ cur, const int64_t cur_s1, const int64_t cur_s2,
        float * __restrict__ state_dst, const int64_t st_s2,
        const int C, const int T) {
    constexpr int K1 = K - 1;
    const int s = blockIdx.x;
    const int c = blockIdx.y * 128 + threadIdx.x;
    if (c >= C) {
        return;
    }
    const float * xc = cur + (int64_t) s * cur_s2 + c;
    float *       sc = state_dst + (int64_t) s * st_s2 + (int64_t) c * K1;
    const int base_t = T - K1;
#pragma unroll
    for (int j = 0; j < K1; ++j) {
        sc[j] = xc[(int64_t) (base_t + j) * cur_s1];
    }
}

template <int K>
static void launch_ssm_conv_hist_state_silu(
        const float * past, int64_t past_s2,
        const float * cur,  int64_t cur_s1, int64_t cur_s2,
        const float * w,    int64_t w_s1,
        float * state_dst,  int64_t st_s2,
        float * conv_dst,   int64_t dst_s1, int64_t dst_s2,
        int C, int T, int S, bool cur_in_place, cudaStream_t stream) {
    const int cy = (C + 127) / 128;
    if (T <= 32 || cur_in_place) {
        ssm_conv_hist_state_silu_f32<K><<<dim3(S, cy, 1), 128, 0, stream>>>(
            past, past_s2, cur, cur_s1, cur_s2, w, w_s1, state_dst, st_s2, conv_dst, dst_s1, dst_s2, C, T);
    } else {
        constexpr int SPLIT_T = 32;
        const int tz = (T + SPLIT_T - 1) / SPLIT_T;
        ssm_conv_hist_long_silu_f32<K, SPLIT_T><<<dim3(S, cy, tz), 128, 0, stream>>>(
            past, past_s2, cur, cur_s1, cur_s2, w, w_s1, conv_dst, dst_s1, dst_s2, C, T);
        ssm_conv_write_state_f32<K><<<dim3(S, cy, 1), 128, 0, stream>>>(
            cur, cur_s1, cur_s2, state_dst, st_s2, C, T);
    }
}

static int dn_try_fuse_ssm_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * concat = cgraph->nodes[i];
    if (concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 0) {
        return 0;
    }
    if (concat->type != GGML_TYPE_F32 || concat->ne[3] != 1 || (concat->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    if (dn_uses(cgraph, concat) != 2) {
        return 0;
    }

    const ggml_tensor * past = concat->src[0];
    const ggml_tensor * qkvp = concat->src[1];
    if (!past || !qkvp || past->type != GGML_TYPE_F32 || qkvp->type != GGML_TYPE_F32) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t K  = K1 + 1;
    const int64_t C  = past->ne[1];
    const int64_t S  = past->ne[2];
    const int64_t T  = qkvp->ne[0];
    if (K != 2 && K != 3 && K != 4 && K != 5 && K != 7 && K != 9 && K != 15) {
        return 0;
    }
    if (C <= 0 || T <= 0 || S <= 0 || past->ne[3] != 1 || qkvp->ne[1] != C || qkvp->ne[2] != S || qkvp->ne[3] != 1) {
        return 0;
    }
    // past is [K-1, C, S] contiguous within each sequence; qkvp is [T, C, S] with channel-major stride nb[1]==4.
    if (past->nb[0] != sizeof(float) || past->nb[1] != (size_t) K1 * sizeof(float) || qkvp->nb[1] != sizeof(float)) {
        return 0;
    }
    if (qkvp->nb[0] % sizeof(float) != 0 || qkvp->nb[2] % sizeof(float) != 0 || past->nb[2] % sizeof(float) != 0) {
        return 0;
    }

    // Walk: CONT -> CPY -> SSM_CONV -> UNARY(SILU)
    const int k_cont = dn_next_real(cgraph, i + 1);
    if (k_cont >= cgraph->n_nodes || cgraph->nodes[k_cont]->op != GGML_OP_CONT) {
        return 0;
    }
    const ggml_tensor * cont = cgraph->nodes[k_cont];
    if (cont->type != GGML_TYPE_F32 || (cont->flags & GGML_TENSOR_FLAG_OUTPUT) || dn_uses(cgraph, cont) != 1) {
        return 0;
    }
    const ggml_tensor * sv = cont->src[0];
    if (!sv || sv->op != GGML_OP_VIEW || sv->view_src != concat || sv->view_offs != (size_t) T * sizeof(float)
        || sv->ne[0] != K1 || sv->ne[1] != C || sv->ne[2] != S || sv->ne[3] != 1 || dn_uses(cgraph, sv) != 1) {
        return 0;
    }

    const int k_cpy = dn_next_real(cgraph, k_cont + 1);
    if (k_cpy >= cgraph->n_nodes || cgraph->nodes[k_cpy]->op != GGML_OP_CPY) {
        return 0;
    }
    const ggml_tensor * cpy = cgraph->nodes[k_cpy];
    if (cpy->type != GGML_TYPE_F32 || dn_uses(cgraph, cpy) != 0) {
        return 0;
    }
    const ggml_tensor * cpy_src = cpy->src[0];
    if (cpy_src != cont) {
        if (!cpy_src || cpy_src->op != GGML_OP_RESHAPE || cpy_src->src[0] != cont || dn_uses(cgraph, cpy_src) != 1) {
            return 0;
        }
    }
    const ggml_tensor * state_dst = cpy->src[1];
    if (!state_dst || state_dst->type != GGML_TYPE_F32 || state_dst->nb[0] != sizeof(float)
        || state_dst->ne[0] != K1 * C || state_dst->ne[1] != S || state_dst->ne[2] != 1 || state_dst->ne[3] != 1
        || state_dst->nb[1] % sizeof(float) != 0) {
        return 0;
    }

    const int k_conv = dn_next_real(cgraph, k_cpy + 1);
    if (k_conv >= cgraph->n_nodes || cgraph->nodes[k_conv]->op != GGML_OP_SSM_CONV) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k_conv];
    if (conv->src[0] != concat || conv->type != GGML_TYPE_F32 || (conv->flags & GGML_TENSOR_FLAG_OUTPUT)
        || dn_uses(cgraph, conv) != 1) {
        return 0;
    }
    const ggml_tensor * weight = conv->src[1];
    if (!weight || weight->type != GGML_TYPE_F32 || weight->ne[0] != K || weight->ne[1] != C
        || weight->nb[0] != sizeof(float) || weight->nb[1] % sizeof(float) != 0) {
        return 0;
    }

    const int k_silu = dn_next_real(cgraph, k_conv + 1);
    if (k_silu >= cgraph->n_nodes || cgraph->nodes[k_silu]->op != GGML_OP_UNARY) {
        return 0;
    }
    ggml_tensor * silu = cgraph->nodes[k_silu];
    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || silu->type != GGML_TYPE_F32
        || silu->ne[0] != C || silu->ne[1] != T || silu->ne[2] != S || silu->ne[3] != 1
        || silu->nb[0] != sizeof(float) || silu->nb[1] % sizeof(float) != 0 || silu->nb[2] % sizeof(float) != 0) {
        return 0;
    }

    // Memory alias / overlap safety: state_dst may alias past in place, and silu may alias qkvp in place
    // (each thread owns channel c sequentially over t = 0..T-1 when cur_in_place is true).
    const int64_t past_s2 = past->nb[2] / sizeof(float);
    const int64_t st_s2   = state_dst->nb[1] / sizeof(float);
    const int64_t cur_s1  = qkvp->nb[0] / sizeof(float);
    const int64_t cur_s2  = qkvp->nb[2] / sizeof(float);
    const int64_t w_s1    = weight->nb[1] / sizeof(float);
    const int64_t dst_s1  = silu->nb[1] / sizeof(float);
    const int64_t dst_s2  = silu->nb[2] / sizeof(float);

    const bool exact_state_in_place = (state_dst->data == past->data && st_s2 == past_s2);
    const bool exact_cur_in_place   = (silu->data == qkvp->data && dst_s1 == cur_s1 && dst_s2 == cur_s2);
    if (!exact_state_in_place && dn_overlap(state_dst, past)) {
        return 0;
    }
    if (dn_overlap(state_dst, qkvp) || dn_overlap(state_dst, weight) || dn_overlap(state_dst, silu)) {
        return 0;
    }
    if (dn_overlap(silu, past) || (!exact_cur_in_place && dn_overlap(silu, qkvp)) || dn_overlap(silu, weight)) {
        return 0;
    }

    cudaStream_t stream = cuda_ctx->stream();

    switch (K) {
        case 2:  launch_ssm_conv_hist_state_silu<2 >((const float *) past->data, past_s2, (const float *) qkvp->data, cur_s1, cur_s2, (const float *) weight->data, w_s1, (float *) state_dst->data, st_s2, (float *) silu->data, dst_s1, dst_s2, (int) C, (int) T, (int) S, exact_cur_in_place, stream); break;
        case 3:  launch_ssm_conv_hist_state_silu<3 >((const float *) past->data, past_s2, (const float *) qkvp->data, cur_s1, cur_s2, (const float *) weight->data, w_s1, (float *) state_dst->data, st_s2, (float *) silu->data, dst_s1, dst_s2, (int) C, (int) T, (int) S, exact_cur_in_place, stream); break;
        case 4:  launch_ssm_conv_hist_state_silu<4 >((const float *) past->data, past_s2, (const float *) qkvp->data, cur_s1, cur_s2, (const float *) weight->data, w_s1, (float *) state_dst->data, st_s2, (float *) silu->data, dst_s1, dst_s2, (int) C, (int) T, (int) S, exact_cur_in_place, stream); break;
        case 5:  launch_ssm_conv_hist_state_silu<5 >((const float *) past->data, past_s2, (const float *) qkvp->data, cur_s1, cur_s2, (const float *) weight->data, w_s1, (float *) state_dst->data, st_s2, (float *) silu->data, dst_s1, dst_s2, (int) C, (int) T, (int) S, exact_cur_in_place, stream); break;
        case 7:  launch_ssm_conv_hist_state_silu<7 >((const float *) past->data, past_s2, (const float *) qkvp->data, cur_s1, cur_s2, (const float *) weight->data, w_s1, (float *) state_dst->data, st_s2, (float *) silu->data, dst_s1, dst_s2, (int) C, (int) T, (int) S, exact_cur_in_place, stream); break;
        case 9:  launch_ssm_conv_hist_state_silu<9 >((const float *) past->data, past_s2, (const float *) qkvp->data, cur_s1, cur_s2, (const float *) weight->data, w_s1, (float *) state_dst->data, st_s2, (float *) silu->data, dst_s1, dst_s2, (int) C, (int) T, (int) S, exact_cur_in_place, stream); break;
        case 15: launch_ssm_conv_hist_state_silu<15>((const float *) past->data, past_s2, (const float *) qkvp->data, cur_s1, cur_s2, (const float *) weight->data, w_s1, (float *) state_dst->data, st_s2, (float *) silu->data, dst_s1, dst_s2, (int) C, (int) T, (int) S, exact_cur_in_place, stream); break;
        default: return 0;
    }
    CUDA_CHECK(cudaGetLastError());
    dn_advance_cpy_indirection(cuda_ctx);
    return k_silu - i;
}

// ============================================================================
// 2. GatedDeltaStep Super-Fusion:
//    [REPEAT(q) + REPEAT(k)] + [ADD(alpha, dt) + SOFTPLUS + MUL(ssm_a)]
//    + GATED_DELTA_STEP + [CPY(state_out -> recurrentBuffer)] -> 1 launch.
//    Also provides standalone ADD+SOFTPLUS+MUL -> 1 launch fallback.
// ============================================================================

static __global__ void gdn_gate_prologue_f32(
        const float * __restrict__ alpha, const float * __restrict__ dt, const float * __restrict__ ssm_a,
        float * __restrict__ dst, const int H, const int64_t total) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int h = (int) (idx % H);
    dst[idx] = dn_softplus(alpha[idx] + dt[h]) * ssm_a[h];
}

static inline const ggml_tensor * dn_unwrap_single_reshape(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    while (t && t->op == GGML_OP_RESHAPE && dn_uses(cgraph, t) == 1) {
        t = t->src[0];
    }
    return t;
}

static bool dn_match_gate_prologue(
        const ggml_cgraph * cgraph, int k_add,
        const ggml_tensor * & alpha, const ggml_tensor * & dt, const ggml_tensor * & ssm_a,
        ggml_tensor * & mul_out, int & k_mul) {
    if (k_add >= cgraph->n_nodes || cgraph->nodes[k_add]->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * add = cgraph->nodes[k_add];
    if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || (add->flags & GGML_TENSOR_FLAG_OUTPUT)
        || dn_uses(cgraph, add) != 1) {
        return false;
    }

    const int k_sp = dn_next_real(cgraph, k_add + 1);
    if (k_sp >= cgraph->n_nodes || cgraph->nodes[k_sp]->op != GGML_OP_UNARY) {
        return false;
    }
    const ggml_tensor * sp = cgraph->nodes[k_sp];
    if (ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add || sp->type != GGML_TYPE_F32
        || !ggml_is_contiguous(sp) || (sp->flags & GGML_TENSOR_FLAG_OUTPUT) || dn_uses(cgraph, sp) != 1) {
        return false;
    }

    k_mul = dn_next_real(cgraph, k_sp + 1);
    if (k_mul >= cgraph->n_nodes || cgraph->nodes[k_mul]->op != GGML_OP_MUL) {
        return false;
    }
    mul_out = cgraph->nodes[k_mul];
    if (mul_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_out)
        || (mul_out->src[0] != sp && mul_out->src[1] != sp)) {
        return false;
    }

    const int64_t H = add->ne[0];
    const ggml_tensor * a0 = add->src[0];
    const ggml_tensor * a1 = add->src[1];
    if (!a0 || !a1 || a0->type != GGML_TYPE_F32 || a1->type != GGML_TYPE_F32
        || !ggml_is_contiguous(a0) || !ggml_is_contiguous(a1)) {
        return false;
    }
    if (ggml_are_same_shape(a0, add) && a1->ne[0] == H && ggml_nelements(a1) == H) {
        alpha = a0;
        dt    = a1;
    } else if (ggml_are_same_shape(a1, add) && a0->ne[0] == H && ggml_nelements(a0) == H) {
        alpha = a1;
        dt    = a0;
    } else {
        return false;
    }

    ssm_a = (mul_out->src[0] == sp) ? mul_out->src[1] : mul_out->src[0];
    if (!ssm_a || ssm_a->type != GGML_TYPE_F32 || !ggml_is_contiguous(ssm_a)
        || ssm_a->ne[0] != H || ggml_nelements(ssm_a) != H) {
        return false;
    }
    if (!ggml_are_same_shape(mul_out, add)) {
        return false;
    }
    return true;
}

static int dn_try_fuse_gdn(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    int k = i;

    // Stage A: optional REPEAT(q) + REPEAT(k)
    bool has_rep = false;
    const ggml_tensor * rep_q = nullptr;
    const ggml_tensor * rep_k = nullptr;
    bool rep_reordered = false;
    if (cgraph->nodes[k]->op == GGML_OP_REPEAT) {
        const ggml_tensor * rq = cgraph->nodes[k];
        const int k2 = dn_next_real(cgraph, k + 1);
        if (k2 < cgraph->n_nodes && cgraph->nodes[k2]->op == GGML_OP_REPEAT) {
            const ggml_tensor * rk = cgraph->nodes[k2];
            if (rq->type == GGML_TYPE_F32 && rk->type == GGML_TYPE_F32
                && ggml_is_contiguous(rq) && ggml_is_contiguous(rk)
                && rq->src[0] && rk->src[0]
                && rq->src[0]->type == GGML_TYPE_F32 && rk->src[0]->type == GGML_TYPE_F32
                && ggml_is_contiguous(rq->src[0]) && ggml_is_contiguous(rk->src[0])
                && ggml_are_same_shape(rq, rk) && ggml_are_same_shape(rq->src[0], rk->src[0])
                && !(rq->flags & GGML_TENSOR_FLAG_OUTPUT) && !(rk->flags & GGML_TENSOR_FLAG_OUTPUT)
                && dn_uses(cgraph, rq) == 1 && dn_uses(cgraph, rk) == 1) {
                if (rq->src[0]->ne[1] == 1 && rq->ne[1] > 1 && rq->ne[3] == 1 && rq->src[0]->ne[2] == rq->ne[2]) {
                    has_rep = true;
                    rep_q = rq;
                    rep_k = rk;
                    rep_reordered = false;
                    k = dn_next_real(cgraph, k2 + 1);
                } else if (rq->src[0]->ne[1] > 1 && rq->ne[1] > rq->src[0]->ne[1] && rq->ne[1] % rq->src[0]->ne[1] == 0
                        && rq->src[0]->ne[2] == rq->ne[2] && rq->src[0]->ne[3] == rq->ne[3]) {
                    has_rep = true;
                    rep_q = rq;
                    rep_k = rk;
                    rep_reordered = true;
                    k = dn_next_real(cgraph, k2 + 1);
                }
            }
        }
        if (!has_rep) {
            return 0;
        }
    }

    // Stage B: optional ADD(alpha, dt) + SOFTPLUS + MUL(ssm_a)
    bool has_gate = false;
    const ggml_tensor * alpha = nullptr;
    const ggml_tensor * dt    = nullptr;
    const ggml_tensor * ssm_a = nullptr;
    ggml_tensor * mul_out     = nullptr;
    int k_mul = -1;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD) {
        if (dn_match_gate_prologue(cgraph, k, alpha, dt, ssm_a, mul_out, k_mul)) {
            has_gate = true;
            k = dn_next_real(cgraph, k_mul + 1);
        } else if (!has_rep) {
            return 0;
        }
    }

    // Stage C: GATED_DELTA_STEP
    const bool has_step = k < cgraph->n_nodes
        && cgraph->nodes[k]->op == GGML_OP_GATED_DELTA_STEP
        && ggml_cuda_gated_delta_step_supported(cgraph->nodes[k]);

    if (!has_step) {
        // Standalone gate prologue fallback (e.g., chunked path when GatedDeltaStep is disabled).
        if (!has_rep && has_gate) {
            if ((mul_out->data != alpha->data && dn_overlap(mul_out, alpha))
                || dn_overlap(mul_out, dt) || dn_overlap(mul_out, ssm_a)) {
                return 0;
            }
            const int64_t total = ggml_nelements(mul_out);
            gdn_gate_prologue_f32<<<(total + 255) / 256, 256, 0, cuda_ctx->stream()>>>(
                (const float *) alpha->data, (const float *) dt->data, (const float *) ssm_a->data,
                (float *) mul_out->data, (int) mul_out->ne[0], total);
            CUDA_CHECK(cudaGetLastError());
            return k_mul - i;
        }
        return 0;
    }

    ggml_tensor * step = cgraph->nodes[k];
    const ggml_tensor * v     = step->src[2];
    const ggml_tensor * beta  = step->src[4];
    const ggml_tensor * state = step->src[5];
    const int64_t D = v->ne[0];
    const int64_t H = v->ne[1];
    const int64_t T = v->ne[2];
    const int64_t S = v->ne[3];
    const size_t out_bytes   = (size_t) D * H * T * S * sizeof(float);
    const size_t state_bytes = (size_t) D * D * H * S * sizeof(float);

    ggml_cuda_gdn_fused_args fused = {};

    // Probe Stage D (optional trailing CPY) first so we know whether step writes only out_bytes
    // or the full (out_bytes + state_bytes) buffer when checking input overlap.
    int end_idx = k;
    bool has_cpy = false;
    const ggml_tensor * state_dst_cand = nullptr;
    const int k_cpy = dn_next_real(cgraph, k + 1);
    if (k_cpy < cgraph->n_nodes && cgraph->nodes[k_cpy]->op == GGML_OP_CPY
        && !(step->flags & GGML_TENSOR_FLAG_OUTPUT) && dn_uses(cgraph, step) == 2) {
        const ggml_tensor * cpy = cgraph->nodes[k_cpy];
        const ggml_tensor * state_dst = cpy->src[1];
        const ggml_tensor * sv = dn_unwrap_single_reshape(cgraph, cpy->src[0]);
        if (cpy->type == GGML_TYPE_F32 && ggml_is_contiguous(cpy) && dn_uses(cgraph, cpy) == 0
            && state_dst && state_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(state_dst)
            && ggml_nelements(state_dst) == (int64_t) D * D * H * S
            && sv && sv->op == GGML_OP_VIEW && sv->view_src == step && sv->view_offs == out_bytes
            && ggml_nelements(sv) == (int64_t) D * D * H * S && dn_uses(cgraph, sv) == 1) {
            state_dst_cand = state_dst;
        }
    }
    const size_t step_write_bytes = state_dst_cand ? out_bytes : (out_bytes + state_bytes);

    if (has_rep) {
        if (dn_unwrap_single_reshape(cgraph, step->src[0]) != rep_q
            || dn_unwrap_single_reshape(cgraph, step->src[1]) != rep_k) {
            return 0;
        }
        int64_t hk = 0;
        if (rep_reordered) {
            hk = rep_q->src[0]->ne[1];
            if (rep_q->ne[0] != D || rep_q->ne[1] != H || rep_q->ne[2] != T || rep_q->ne[3] != S) {
                return 0;
            }
        } else {
            const int64_t rf = rep_q->ne[1];
            if (rep_q->ne[0] != D || H % rf != 0 || rep_q->ne[2] != (H / rf) * T * S) {
                return 0;
            }
            hk = H / rf;
        }
        if (dn_overlap_range(step->data, step_write_bytes, rep_q->src[0]->data, dn_span_bytes(rep_q->src[0]))
            || dn_overlap_range(step->data, step_write_bytes, rep_k->src[0]->data, dn_span_bytes(rep_k->src[0]))) {
            return 0;
        }
        fused.q         = (const float *) rep_q->src[0]->data;
        fused.k         = (const float *) rep_k->src[0]->data;
        fused.hk        = (int) hk;
        fused.reordered = rep_reordered;
    }

    if (has_gate) {
        if ((mul_out->flags & GGML_TENSOR_FLAG_OUTPUT) || dn_uses(cgraph, mul_out) != 1
            || dn_unwrap_single_reshape(cgraph, step->src[3]) != mul_out
            || mul_out->ne[0] != H || ggml_nelements(mul_out) != H * T * S) {
            if (!has_rep) {
                // Still fuse the standalone gate prologue rather than bailing completely.
                if ((mul_out->data != alpha->data && dn_overlap(mul_out, alpha))
                    || dn_overlap(mul_out, dt) || dn_overlap(mul_out, ssm_a)) {
                    return 0;
                }
                const int64_t total = ggml_nelements(mul_out);
                gdn_gate_prologue_f32<<<(total + 255) / 256, 256, 0, cuda_ctx->stream()>>>(
                    (const float *) alpha->data, (const float *) dt->data, (const float *) ssm_a->data,
                    (float *) mul_out->data, (int) mul_out->ne[0], total);
                CUDA_CHECK(cudaGetLastError());
                return k_mul - i;
            }
            return 0;
        }
        if (dn_overlap_range(step->data, step_write_bytes, alpha->data, dn_span_bytes(alpha))
            || dn_overlap_range(step->data, step_write_bytes, dt->data, dn_span_bytes(dt))
            || dn_overlap_range(step->data, step_write_bytes, ssm_a->data, dn_span_bytes(ssm_a))) {
            return 0;
        }
        fused.alpha = (const float *) alpha->data;
        fused.dt    = (const float *) dt->data;
        fused.ssm_a = (const float *) ssm_a->data;
    }

    if (state_dst_cand) {
        const bool exact_in_place = (state_dst_cand->data == state->data);
        const ggml_tensor * q_in = has_rep ? rep_q->src[0] : step->src[0];
        const ggml_tensor * k_in = has_rep ? rep_k->src[0] : step->src[1];
        bool safe = exact_in_place || !dn_overlap_range(state_dst_cand->data, state_bytes, state->data, state_bytes);
        safe = safe && !dn_overlap_range(state_dst_cand->data, state_bytes, step->data, out_bytes);
        safe = safe && !dn_overlap(state_dst_cand, q_in) && !dn_overlap(state_dst_cand, k_in)
                    && !dn_overlap(state_dst_cand, v) && !dn_overlap(state_dst_cand, beta);
        if (has_gate) {
            safe = safe && !dn_overlap(state_dst_cand, alpha) && !dn_overlap(state_dst_cand, dt) && !dn_overlap(state_dst_cand, ssm_a);
        } else {
            safe = safe && !dn_overlap(state_dst_cand, step->src[3]);
        }
        if (safe) {
            fused.state_dst = (float *) state_dst_cand->data;
            end_idx = k_cpy;
            has_cpy = true;
        } else {
            // state_dst_cand couldn't be fused, so step writes full out+state; re-check input overlap against full step.
            if (has_rep && (dn_overlap(step, rep_q->src[0]) || dn_overlap(step, rep_k->src[0]))) {
                return 0;
            }
            if (has_gate && (dn_overlap(step, alpha) || dn_overlap(step, dt) || dn_overlap(step, ssm_a))) {
                return 0;
            }
        }
    }

    if (!has_rep && !has_gate && !has_cpy) {
        return 0;
    }

    ggml_cuda_op_gated_delta_step_fused(*cuda_ctx, step, fused);
    if (has_cpy) {
        dn_advance_cpy_indirection(cuda_ctx);
    }
    return end_idx - i;
}

// ============================================================================
// 3. Gated RMSNorm: RMS_NORM(x, eps) * w * (silu(z) | sigmoid(z))
//    Fuses 2-3 launches into 1 launch with zero intermediate writes.
// ============================================================================

template <int BLOCK_SIZE, bool IS_SIGMOID>
static __global__ void __launch_bounds__(BLOCK_SIZE) rms_norm_mul_gate_f32(
        const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ z,
        float * __restrict__ dst, const int ncols, const int64_t x_s1, const float eps) {
    constexpr int NW = BLOCK_SIZE / WARP_SIZE;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * xr = x + (int64_t) row * x_s1;
    const float * zr = z + (int64_t) row * ncols;
    float *       dr = dst + (int64_t) row * ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += BLOCK_SIZE) {
        const float xi = xr[col];
        tmp += xi * xi;
    }
    tmp = warp_reduce_sum(tmp);
    __shared__ float s_sum[NW];
    if (lane == 0) {
        s_sum[warp] = tmp;
    }
    __syncthreads();
    tmp = (lane < NW) ? s_sum[lane] : 0.0f;
    tmp = warp_reduce_sum(tmp);

    const float scale = rsqrtf(tmp / ncols + eps);
    for (int col = tid; col < ncols; col += BLOCK_SIZE) {
        const float normed = scale * xr[col] * w[col];
        const float g = IS_SIGMOID ? dn_sigmoid(zr[col]) : dn_silu(zr[col]);
        dr[col] = normed * g;
    }
}

static int dn_try_fuse_gated_rms_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * norm = cgraph->nodes[i];
    if (norm->op != GGML_OP_RMS_NORM || norm->type != GGML_TYPE_F32 || (norm->flags & GGML_TENSOR_FLAG_OUTPUT)
        || dn_uses(cgraph, norm) != 1) {
        return 0;
    }
    const ggml_tensor * x = norm->src[0];
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(x) || x->ne[2] != 1 || x->ne[3] != 1) {
        return 0;
    }

    const int k_mulw = dn_next_real(cgraph, i + 1);
    if (k_mulw >= cgraph->n_nodes || cgraph->nodes[k_mulw]->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * mul_w = cgraph->nodes[k_mulw];
    if (mul_w->type != GGML_TYPE_F32 || (mul_w->flags & GGML_TENSOR_FLAG_OUTPUT) || dn_uses(cgraph, mul_w) != 1
        || (mul_w->src[0] != norm && mul_w->src[1] != norm)) {
        return 0;
    }
    const ggml_tensor * w = (mul_w->src[0] == norm) ? mul_w->src[1] : mul_w->src[0];
    const int64_t ncols = x->ne[0];
    if (!w || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != ncols || ggml_nelements(w) != ncols) {
        return 0;
    }

    const int k_act = dn_next_real(cgraph, k_mulw + 1);
    if (k_act >= cgraph->n_nodes || cgraph->nodes[k_act]->op != GGML_OP_UNARY) {
        return 0;
    }
    const ggml_tensor * act = cgraph->nodes[k_act];
    const enum ggml_unary_op uop = ggml_get_unary_op(act);
    if ((uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID)
        || act->type != GGML_TYPE_F32 || (act->flags & GGML_TENSOR_FLAG_OUTPUT) || dn_uses(cgraph, act) != 1) {
        return 0;
    }
    const ggml_tensor * z = act->src[0];
    if (!z || z->type != GGML_TYPE_F32 || !ggml_is_contiguous(z) || !ggml_are_same_shape(z, x)) {
        return 0;
    }

    const int k_mulg = dn_next_real(cgraph, k_act + 1);
    if (k_mulg >= cgraph->n_nodes || cgraph->nodes[k_mulg]->op != GGML_OP_MUL) {
        return 0;
    }
    ggml_tensor * dst = cgraph->nodes[k_mulg];
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || !ggml_are_same_shape(dst, x)) {
        return 0;
    }
    if (!((dst->src[0] == mul_w && dst->src[1] == act) || (dst->src[0] == act && dst->src[1] == mul_w))) {
        return 0;
    }

    // Overlap check: exact in-place dst==x or dst==z is safe per row (each row reads x before writing dst);
    // partial overlap is rejected.
    if (dn_overlap(dst, w)) {
        return 0;
    }
    if (dst->data != x->data && dn_overlap(dst, x)) {
        return 0;
    }
    if (dst->data != z->data && dn_overlap(dst, z)) {
        return 0;
    }

    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    const int64_t nrows = ggml_nrows(x);
    if (nrows <= 0 || nrows > 65535) {
        return 0;
    }
    const int64_t x_s1 = x->nb[1] / sizeof(float);
    cudaStream_t stream = cuda_ctx->stream();

    if (ncols <= 128) {
        if (uop == GGML_UNARY_OP_SIGMOID) {
            rms_norm_mul_gate_f32<128, true><<<(unsigned int) nrows, 128, 0, stream>>>(
                (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, (int) ncols, x_s1, eps);
        } else {
            rms_norm_mul_gate_f32<128, false><<<(unsigned int) nrows, 128, 0, stream>>>(
                (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, (int) ncols, x_s1, eps);
        }
    } else {
        if (uop == GGML_UNARY_OP_SIGMOID) {
            rms_norm_mul_gate_f32<256, true><<<(unsigned int) nrows, 256, 0, stream>>>(
                (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, (int) ncols, x_s1, eps);
        } else {
            rms_norm_mul_gate_f32<256, false><<<(unsigned int) nrows, 256, 0, stream>>>(
                (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, (int) ncols, x_s1, eps);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return k_mulg - i;
}

// ============================================================================
// Top-level entry
// ============================================================================

int ggml_cuda_try_fuse_deltanet_k80(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            return dn_try_fuse_ssm_conv(cuda_ctx, cgraph, i);
        case GGML_OP_REPEAT:
        case GGML_OP_ADD:
        case GGML_OP_GATED_DELTA_STEP:
            return dn_try_fuse_gdn(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return dn_try_fuse_gated_rms_norm(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}
