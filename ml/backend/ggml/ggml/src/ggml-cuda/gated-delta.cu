#include "gated-delta.cuh"

static __device__ __forceinline__ float gdn_decay_gate(
        const float * __restrict__ g, const float * __restrict__ alpha,
        const float * __restrict__ dt, const float * __restrict__ ssm_a,
        const size_t idx, const int h) {
    if (alpha != nullptr) {
        const float x  = alpha[idx] + dt[h];
        const float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
        return expf(sp * ssm_a[h]);
    }
    return expf(g[idx]);
}

// Block (h, seq), thread d0. State layout is S[d1][d0] with d0 fastest, so for each d1 the block's threads read
// one contiguous row; for multi-token prefill (T > 1) each thread keeps its column of D values in registers for
// all T tokens, avoiding per-token cross-warp reductions (#571, #616):
//   S = g*S;  kv = S k;  delta = beta*(v - kv);  S = S + delta k^T;  out = S q
// Reading all D rows into col[] before updating state_out also makes state_out == state race-free (#745).
template <int D>
static __global__ void __launch_bounds__(D) gated_delta_step_f32(
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ state,
        const float * __restrict__ alpha, const float * __restrict__ dt, const float * __restrict__ ssm_a,
        float * __restrict__ out, float * __restrict__ state_out,
        const int H, const int HK, const bool reordered, const int T, const float eps, const float scale) {
    constexpr int NW = D / WARP_SIZE;
    const int h  = blockIdx.x;
    const int s  = blockIdx.y; // sequence
    const int d0 = threadIdx.x;
    const int b  = s*H + h; // (seq, head)
    const int kh = reordered ? (h % HK) : (h / (H / HK));

    __shared__ float qs[D];
    __shared__ float ks[D];
    __shared__ float red[2][NW];

    float col[D];
    const float * S = state + (size_t) b*D*D;
#pragma unroll
    for (int d1 = 0; d1 < D; ++d1) {
        col[d1] = S[d1*D + d0];
    }

    for (int t = 0; t < T; ++t) {
        const size_t idx  = ((size_t) s*T + t)*H + h;
        const size_t qidx = ((size_t) s*T + t)*HK + kh;

        // L2-normalize q and k per head, as ggml_l2_norm does, and scale q
        const float qv  = q[qidx*D + d0];
        const float kv0 = k[qidx*D + d0];
        float sq = warp_reduce_sum(qv*qv);
        float sk = warp_reduce_sum(kv0*kv0);
        if (d0 % WARP_SIZE == 0) {
            red[0][d0 / WARP_SIZE] = sq;
            red[1][d0 / WARP_SIZE] = sk;
        }
        __syncthreads();
        sq = 0.0f;
        sk = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            sq += red[0][w];
            sk += red[1][w];
        }
        qs[d0] = qv  / fmaxf(sqrtf(sq), eps) * scale;
        ks[d0] = kv0 / fmaxf(sqrtf(sk), eps);
        __syncthreads();

        const float gh = gdn_decay_gate(g, alpha, dt, ssm_a, idx, h);
        const float bh = 1.0f / (1.0f + expf(-beta[idx]));

        // four partial sums each: a dependent sum of D would wait D FMA latencies
        float kv[4] = {};
#pragma unroll
        for (int d1 = 0; d1 < D; ++d1) {
            col[d1] *= gh;
            kv[d1 % 4] = fmaf(col[d1], ks[d1], kv[d1 % 4]);
        }
        const float delta = bh * (v[idx*D + d0] - (kv[0] + kv[1] + (kv[2] + kv[3])));
        float o[4] = {};
#pragma unroll
        for (int d1 = 0; d1 < D; ++d1) {
            col[d1] = fmaf(delta, ks[d1], col[d1]);
            o[d1 % 4] = fmaf(col[d1], qs[d1], o[d1 % 4]);
        }
        out[idx*D + d0] = o[0] + o[1] + (o[2] + o[3]);
        __syncthreads(); // the next token overwrites qs, ks and red
    }

    float * N = state_out + (size_t) b*D*D;
#pragma unroll
    for (int d1 = 0; d1 < D; ++d1) {
        N[d1*D + d0] = col[d1];
    }
}

// Single-token decode (T == 1): state bandwidth dominates, so shard the D rows across SY warps
// (s_shard[16], matching llama.cpp b12973's register sharding without changing S[d1][d0] layout, #687)
// and split columns into 32-column tiles for 100% coalesced reads/writes and higher K80 SM occupancy.
// Each thread owns disjoint state elements, so state_out == state in place is race-free (#745).
template <int D, int SY>
static __global__ void __launch_bounds__(WARP_SIZE * SY) gated_delta_step_decode_sharded_f32(
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ state,
        const float * __restrict__ alpha, const float * __restrict__ dt, const float * __restrict__ ssm_a,
        float * __restrict__ out, float * __restrict__ state_out,
        const int H, const int HK, const bool reordered, const float eps, const float scale) {
    static_assert(D % WARP_SIZE == 0 && D % SY == 0 && (D / SY) % 2 == 0, "D must be divisible by WARP_SIZE and 2*SY");
    constexpr int R  = D / SY;
    constexpr int NW = D / WARP_SIZE;

    const int h   = blockIdx.x;
    const int s   = blockIdx.y;
    const int lx  = threadIdx.x;
    const int ly  = threadIdx.y;
    const int tid = ly * WARP_SIZE + lx;
    const int d0  = blockIdx.z * WARP_SIZE + lx;
    const int b   = s * H + h;
    const int kh  = reordered ? (h % HK) : (h / (H / HK));

    __shared__ float qs[D];
    __shared__ float ks[D];
    __shared__ float red[2][NW];
    __shared__ float smem_kv[SY][WARP_SIZE];
    __shared__ float smem_o[SY][WARP_SIZE];

    float s_shard[R];
    const float * S = state + (size_t) b * D * D + d0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        s_shard[r] = S[(size_t) (r * SY + ly) * D];
    }

    const size_t idx  = (size_t) b; // T == 1
    const size_t qidx = (size_t) s * HK + kh;

    float qv = 0.0f, kv0 = 0.0f;
    if (ly < NW) {
        qv  = q[qidx * D + tid];
        kv0 = k[qidx * D + tid];
        const float sq = warp_reduce_sum(qv * qv);
        const float sk = warp_reduce_sum(kv0 * kv0);
        if (lx == 0) {
            red[0][ly] = sq;
            red[1][ly] = sk;
        }
    }
    __syncthreads();
    if (ly < NW) {
        float sq = 0.0f, sk = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            sq += red[0][w];
            sk += red[1][w];
        }
        qs[tid] = qv  / fmaxf(sqrtf(sq), eps) * scale;
        ks[tid] = kv0 / fmaxf(sqrtf(sk), eps);
    }
    __syncthreads();

    const float gh = gdn_decay_gate(g, alpha, dt, ssm_a, idx, h);
    const float bh = 1.0f / (1.0f + expf(-beta[idx]));

    float kv_p0 = 0.0f, kv_p1 = 0.0f;
#pragma unroll
    for (int r = 0; r < R; r += 2) {
        s_shard[r]     *= gh;
        s_shard[r + 1] *= gh;
        kv_p0 = fmaf(s_shard[r],     ks[r * SY + ly],       kv_p0);
        kv_p1 = fmaf(s_shard[r + 1], ks[(r + 1) * SY + ly], kv_p1);
    }
    smem_kv[ly][lx] = kv_p0 + kv_p1;
    __syncthreads();

    float kv_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < SY; ++w) {
        kv_sum += smem_kv[w][lx];
    }
    const float delta = bh * (v[idx * D + d0] - kv_sum);

    float o_p0 = 0.0f, o_p1 = 0.0f;
#pragma unroll
    for (int r = 0; r < R; r += 2) {
        s_shard[r]     = fmaf(delta, ks[r * SY + ly],       s_shard[r]);
        s_shard[r + 1] = fmaf(delta, ks[(r + 1) * SY + ly], s_shard[r + 1]);
        o_p0 = fmaf(s_shard[r],     qs[r * SY + ly],       o_p0);
        o_p1 = fmaf(s_shard[r + 1], qs[(r + 1) * SY + ly], o_p1);
    }
    smem_o[ly][lx] = o_p0 + o_p1;
    __syncthreads();

    if (ly == 0) {
        float o_sum = 0.0f;
#pragma unroll
        for (int w = 0; w < SY; ++w) {
            o_sum += smem_o[w][lx];
        }
        out[idx * D + d0] = o_sum;
    }

    float * N = state_out + (size_t) b * D * D + d0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        N[(size_t) (r * SY + ly) * D] = s_shard[r];
    }
}

bool ggml_cuda_gated_delta_step_supported(const ggml_tensor * dst) {
    const int64_t D = dst->src[2]->ne[0];
    return D == 64 || D == 128;
}

void ggml_cuda_op_gated_delta_step_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gdn_fused_args & fused) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int D      = v->ne[0];
    const int H      = v->ne[1];
    const int T      = v->ne[2];
    const int n_seqs = v->ne[3];
    const int HK     = fused.hk > 0 ? fused.hk : H;
    GGML_ASSERT(H % HK == 0);

    float eps;
    float scale;
    memcpy(&eps,   (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&scale, (const float *) dst->op_params + 1, sizeof(float));

    const float * q_d     = fused.q ? fused.q : (const float *) q->data;
    const float * k_d     = fused.k ? fused.k : (const float *) k->data;
    const float * g_d     = (const float *) g->data;
    float * out           = (float *) dst->data;
    float * state_out     = fused.state_dst ? fused.state_dst : (out + (size_t) D*H*T*n_seqs);
    cudaStream_t stream   = ctx.stream();

    if (T == 1) {
        switch (D) {
            case 64: {
                const dim3 grid(H, n_seqs, 64 / WARP_SIZE);
                const dim3 block(WARP_SIZE, 4, 1);
                gated_delta_step_decode_sharded_f32<64, 4><<<grid, block, 0, stream>>>(
                    q_d, k_d, (const float *) v->data, g_d, (const float *) beta->data, (const float *) state->data,
                    fused.alpha, fused.dt, fused.ssm_a, out, state_out, H, HK, fused.reordered, eps, scale);
                break;
            }
            case 128: {
                const dim3 grid(H, n_seqs, 128 / WARP_SIZE);
                const dim3 block(WARP_SIZE, 8, 1);
                gated_delta_step_decode_sharded_f32<128, 8><<<grid, block, 0, stream>>>(
                    q_d, k_d, (const float *) v->data, g_d, (const float *) beta->data, (const float *) state->data,
                    fused.alpha, fused.dt, fused.ssm_a, out, state_out, H, HK, fused.reordered, eps, scale);
                break;
            }
            default:
                GGML_ABORT("unsupported head dim");
        }
    } else {
        const dim3 grid(H, n_seqs, 1);
        switch (D) {
            case 64:
                gated_delta_step_f32<64><<<grid, 64, 0, stream>>>(
                    q_d, k_d, (const float *) v->data, g_d, (const float *) beta->data, (const float *) state->data,
                    fused.alpha, fused.dt, fused.ssm_a, out, state_out, H, HK, fused.reordered, T, eps, scale);
                break;
            case 128:
                gated_delta_step_f32<128><<<grid, 128, 0, stream>>>(
                    q_d, k_d, (const float *) v->data, g_d, (const float *) beta->data, (const float *) state->data,
                    fused.alpha, fused.dt, fused.ssm_a, out, state_out, H, HK, fused.reordered, T, eps, scale);
                break;
            default:
                GGML_ABORT("unsupported head dim");
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_gated_delta_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_gdn_fused_args defaults = {};
    ggml_cuda_op_gated_delta_step_fused(ctx, dst, defaults);
}
