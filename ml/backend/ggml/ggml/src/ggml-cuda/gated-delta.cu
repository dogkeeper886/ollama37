#include "gated-delta.cuh"

// Block (h, seq), thread d0. The state is S[d1][d0] with d0 fastest, so for each d1 the block's threads read
// one contiguous row; each thread keeps its column of D values in registers for all T tokens, and reads and
// writes it once (#571, #616):
//   S = g*S;  kv = S k;  delta = beta*(v - kv);  S = S + delta k^T;  out = S q
template <int D>
static __global__ void __launch_bounds__(D) gated_delta_step_f32(
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ state,
        float * __restrict__ out, float * __restrict__ state_out, const int H, const int T, const float eps, const float scale) {
    constexpr int NW = D / WARP_SIZE;
    const int h  = blockIdx.x;
    const int s  = blockIdx.y; // sequence
    const int d0 = threadIdx.x;
    const int b  = s*H + h; // (seq, head)

    __shared__ float qs[D];
    __shared__ float ks[D];
    __shared__ float red[2][NW];

    float col[D];
    const float * S = state     + (size_t) b*D*D;
#pragma unroll
    for (int d1 = 0; d1 < D; ++d1) {
        col[d1] = S[d1*D + d0];
    }

    for (int t = 0; t < T; ++t) {
        const size_t idx = ((size_t) s*T + t)*H + h;

        // L2-normalize q and k per head, as ggml_l2_norm does, and scale q
        const float qv  = q[idx*D + d0];
        const float kv0 = k[idx*D + d0];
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

        const float gh = expf(g[idx]);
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

bool ggml_cuda_gated_delta_step_supported(const ggml_tensor * dst) {
    const int64_t D = dst->src[2]->ne[0];
    return D == 64 || D == 128;
}

void ggml_cuda_op_gated_delta_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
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

    float eps;
    float scale;
    memcpy(&eps,   (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&scale, (const float *) dst->op_params + 1, sizeof(float));

    float * out       = (float *) dst->data;
    float * state_out = out + (size_t) D*H*T*n_seqs;
    cudaStream_t stream = ctx.stream();

    const dim3 grid(H, n_seqs, 1);
    switch (D) {
        case 64:
            gated_delta_step_f32<64><<<grid, 64, 0, stream>>>(
                (const float *) q->data, (const float *) k->data, (const float *) v->data, (const float *) g->data,
                (const float *) beta->data, (const float *) state->data, out, state_out, H, T, eps, scale);
            break;
        case 128:
            gated_delta_step_f32<128><<<grid, 128, 0, stream>>>(
                (const float *) q->data, (const float *) k->data, (const float *) v->data, (const float *) g->data,
                (const float *) beta->data, (const float *) state->data, out, state_out, H, T, eps, scale);
            break;
        default:
            GGML_ABORT("unsupported head dim");
    }
    CUDA_CHECK(cudaGetLastError());
}
