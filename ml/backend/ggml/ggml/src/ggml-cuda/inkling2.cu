#include "inkling2.cuh"
#include "norm.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>

// Fused kernels and graph matchers for Inkling 2, ported from llama.cpp b12973
// ggml-cuda/inkling2.cu and fusion.cu for CUDA 11.4 / sm_37 (#686).
// __fmul_rn/__fadd_rn/__fsub_rn keep the operation order of the unfused graph.

static __global__ void situ_f32(
        const float * gate, const float * up, float * dst, const int ne0, const int ne1, const int ne2, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3, const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const float s0, const float b0, const float s1, const float b1, const float s2, const float b2, const float s3, const float b3) {
    const int i0 = blockIdx.x*blockDim.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / ((int64_t) ne1*ne2);

        const float g = gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0];
        const float u = up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0];

        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;

        dst[row*ne0 + i0] = __fmul_rn(__fmul_rn(act, sig), lin);
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));

    const int64_t ne0   = gate->ne[0];
    const int64_t nrows = ggml_nrows(gate);

    const int  block_size = 256;
    const dim3 grid((unsigned int) ((ne0 + block_size - 1)/block_size), (unsigned int) std::min<int64_t>(nrows, 65535), 1);

    situ_f32<<<grid, dim3(block_size, 1, 1), 0, ctx.stream()>>>(
            (const float *) gate->data, (const float *) up->data, (float *) dst->data, (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (gate->nb[2]/sizeof(float)), (int64_t) (gate->nb[3]/sizeof(float)),
            (int64_t) (up->nb[1]/sizeof(float)), (int64_t) (up->nb[2]/sizeof(float)), (int64_t) (up->nb[3]/sizeof(float)),
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
}

template <bool has_dyn, bool has_res>
static __global__ void short_conv_f32(const ggml_cuda_short_conv_args a) {
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K  = a.K;
    const int K1 = K - 1;
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;

    if (c >= a.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.w[c*K + m - (M - K)] : 0.0f;
    }

    const int n_runs = (a.Ts + a.run - 1)/a.run;
    for (int r = blockIdx.y; r < a.S*n_runs; r += gridDim.y) {
        const int s  = r / n_runs;
        const int t0 = (r - s*n_runs)*a.run;
        const int t1 = min(t0 + a.run, a.Ts);

        const float * pc = a.past + c*a.past_s1 + s*a.past_s2;
        const float * xc = a.cur + (int64_t) s*a.Ts*a.C + c;

        // x[M - K + k] is column ts + k of [past; cur^T]
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1)*a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s*a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts*a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t*a.dyn_s1 + (c / (a.C / a.n_heads))*K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                    }
                }
            }

            float o = a.scale*__fadd_rn(x[M - 1], y) + a.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.res[t*a.C + c], o);
            }
            a.dst[t*a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            // x now holds the K - 1 columns that end at token ts
            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (a.Ts - 1 - ts)*a.state_slot_s + c*a.state_ch_s + s*a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K);

    const int  block_size = 128;
    const int  n_runs     = (a.Ts + a.run - 1)/a.run;
    const dim3 grid((unsigned int) ((a.C + block_size - 1)/block_size), (unsigned int) std::min(a.S*n_runs, 65535), 1);
    const dim3 block(block_size, 1, 1);

    if (a.dyn) {
        if (a.res) {
            short_conv_f32<true, true><<<grid, block, 0, ctx.stream()>>>(a);
        } else {
            short_conv_f32<true, false><<<grid, block, 0, ctx.stream()>>>(a);
        }
    } else {
        if (a.res) {
            short_conv_f32<false, true><<<grid, block, 0, ctx.stream()>>>(a);
        } else {
            short_conv_f32<false, false><<<grid, block, 0, ctx.stream()>>>(a);
        }
    }
}

template <int VEC>
static __device__ __forceinline__ void depth_mix_load(float (&v)[VEC], const float * x) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        const float4 x4 = *(const float4 *) x;
        v[0] = x4.x;
        v[1] = x4.y;
        v[2] = x4.z;
        v[3] = x4.w;
    } else {
        v[0] = x[0];
    }
}

template <int VEC>
static __device__ __forceinline__ void depth_mix_store(float * x, const float (&v)[VEC], const int stride) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        if (stride == 1) {
            *(float4 *) x = make_float4(v[0], v[1], v[2], v[3]);
            return;
        }
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
        x[j*stride] = v[j];
    }
}

template <int block_size, int VEC>
static __global__ void depth_mix_f32(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur
    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float qi[VEC];
        depth_mix_load(qi, qv + i);
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    acc[r] += si[j]*qi[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            acc[MAX]     += xi[j]*qi[j];
            acc[MAX + 1] += xi[j]*xi[j];
        }
    }

    __shared__ float s_acc[NW][MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float o[VEC] = {0.0f};
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    o[j] += acc[r]*si[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            o[j] += p_cur*xi[j];
        }

        // dst is [Q, n, T]
        depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);
    }
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == Q && dst->ne[1] == n && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    const int  block_size = 192;
    const dim3 grid((unsigned int) Q, (unsigned int) T, 1);
    const dim3 block(block_size, 1, 1);

    const bool use_vec4 = n % 4 == 0 && (stack->nb[1] | stack->nb[2] | cur->nb[2] | query->nb[1]) % 16 == 0 &&
        ((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst->data) % 16 == 0;

    if (use_vec4) {
        depth_mix_f32<block_size, 4><<<grid, block, 0, ctx.stream()>>>(
                (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                (int) n, (int) B, (int) Q,
                (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
                (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
                norm_cur, eps, scale);
    } else {
        depth_mix_f32<block_size, 1><<<grid, block, 0, ctx.stream()>>>(
                (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                (int) n, (int) B, (int) Q,
                (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
                (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
                norm_cur, eps, scale);
    }
}

template <int block_size>
static __global__ void loop_ctrl_down_f32(
        const float * cur, const float * msg, const float * w, float * gate, const int n,
        const int64_t cur_s1, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    constexpr int NW = block_size/WARP_SIZE;
    const int r    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * xc = cur + t*cur_s1;
    const float * xm = msg + t*msg_s1;
    const float * wr = w   + r*w_s1;

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i = tid; i < n; i += block_size) {
        const float c = xc[i];
        const float m = xm[i];
        ss.x += c*c;
        ss.y += m*m;
        dd.x += wr[i]*c;
        dd.y += wr[n + i]*m;
    }

    ss = warp_reduce_sum(ss);
    dd = warp_reduce_sum(dd);

    __shared__ float2 s_ss[NW];
    __shared__ float2 s_dd[NW];
    if (lane == 0) {
        s_ss[warp] = ss;
        s_dd[warp] = dd;
    }
    __syncthreads();

    if (tid == 0) {
        float2 tot_ss = make_float2(0.0f, 0.0f);
        float2 tot_dd = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int wi = 0; wi < NW; ++wi) {
            tot_ss.x += s_ss[wi].x;
            tot_ss.y += s_ss[wi].y;
            tot_dd.x += s_dd[wi].x;
            tot_dd.y += s_dd[wi].y;
        }
        gate[t*gate_s1 + r] = rsqrtf(tot_ss.x/n + eps)*tot_dd.x + rsqrtf(tot_ss.y/n + eps)*tot_dd.y;
    }
}

static __global__ void loop_ctrl_up_f32(
        const float * cur, const float * msg, const float * gate, const float * wg, const float * wf, float * dst,
        const int n, const int rank, const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1,
        const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;

    float g = 0.0f;
    float f = 0.0f;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float x = gt[k];
        g += wg[i*wg_s1 + k]*x;
        f += wf[i*wf_s1 + k]*x;
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    if (lane == 0) {
        const float c = cur[t*cur_s1 + i];
        const float m = msg[t*msg_s1 + i];
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n    = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = w_down->ne[1];

    GGML_ASSERT(cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);

    cudaStream_t stream = ctx.stream();

    {
        const int block_size = 256;
        loop_ctrl_down_f32<block_size><<<dim3((unsigned int) rank, (unsigned int) T, 1), dim3(block_size, 1, 1), 0, stream>>>(
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data, (int) n,
                (int64_t) (cur->nb[1]/sizeof(float)), (int64_t) (msg->nb[1]/sizeof(float)),
                (int64_t) (w_down->nb[1]/sizeof(float)), (int64_t) (gate->nb[1]/sizeof(float)), eps);
    }
    {
        const int rows_per_block = 8;
        loop_ctrl_up_f32<<<dim3((unsigned int) ((n + rows_per_block - 1)/rows_per_block), (unsigned int) T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream>>>(
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                (int64_t) (cur->nb[1]/sizeof(float)), (int64_t) (msg->nb[1]/sizeof(float)), (int64_t) (gate->nb[1]/sizeof(float)),
                (int64_t) (w_gain->nb[1]/sizeof(float)), (int64_t) (w_forget->nb[1]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)));
    }
}

// ---- Graph pattern matchers ----

static int32_t ink2_node_use_count(const ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * node = cgraph->nodes[node_idx];
    const size_t hash_pos = ggml_hash_find(&cgraph->visited_hash_set, node);
    if (!ggml_bitset_get(cgraph->visited_hash_set.used, hash_pos)) {
        return 0;
    }
    return cgraph->use_counts[hash_pos];
}

static bool ink2_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

static bool ink2_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

static bool ink2_is_transpose_01(const ggml_tensor * t) {
    if (t->op == GGML_OP_TRANSPOSE) {
        return true;
    }
    if (t->op == GGML_OP_PERMUTE && t->src[0]) {
        const ggml_tensor * s = t->src[0];
        return t->ne[0] == s->ne[1] && t->ne[1] == s->ne[0] && t->ne[2] == s->ne[2] && t->ne[3] == s->ne[3] &&
               t->nb[0] == s->nb[1] && t->nb[1] == s->nb[0] && t->nb[2] == s->nb[2] && t->nb[3] == s->nb[3];
    }
    return false;
}

static int ink2_find_tensor(const ggml_cgraph * cgraph, const int * idxs, int count, const ggml_tensor * t) {
    for (int k = 0; k < count; ++k) {
        if (cgraph->nodes[idxs[k]] == t) {
            return k;
        }
    }
    return -1;
}

static bool ink2_can_fuse_subgraph_ext(const ggml_cgraph * cgraph, const int * node_idxs, int count,
        const ggml_op * ops, const int * outputs, int num_outputs) {
    for (int i = 0; i < count; ++i) {
        if (node_idxs[i] >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * node = cgraph->nodes[node_idxs[i]];
        if (node->op != ops[i]) {
            return false;
        }
        if (ink2_find_tensor(cgraph, outputs, num_outputs, node) != -1) {
            continue;
        }
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int subgraph_uses = 0;
        for (int j = i + 1; j < count; ++j) {
            const ggml_tensor * other = cgraph->nodes[node_idxs[j]];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (other->src[s] == node) {
                    subgraph_uses++;
                }
            }
        }
        if (subgraph_uses != ink2_node_use_count(cgraph, node_idxs[i])) {
            return false;
        }
        ggml_tensor * view_src = node->view_src;
        while (view_src) {
            const bool is_const = view_src->op == GGML_OP_NONE && !(view_src->flags & GGML_TENSOR_FLAG_INPUT);
            if (ink2_find_tensor(cgraph, node_idxs, count, view_src) == -1 && !is_const) {
                return false;
            }
            view_src = view_src->view_src;
        }
    }
    return true;
}

static bool ink2_can_fuse_subgraph(const ggml_cgraph * cgraph, int start_idx, int count,
        const ggml_op * ops, const int * outputs, int num_outputs) {
    if (count > 64 || start_idx + count > cgraph->n_nodes) {
        return false;
    }
    int idxs[64];
    for (int k = 0; k < count; ++k) {
        idxs[k] = start_idx + k;
    }
    return ink2_can_fuse_subgraph_ext(cgraph, idxs, count, ops, outputs, num_outputs);
}

static bool ink2_check_memory_ranges(const ggml_cgraph * cgraph, int node_idx, int node_count,
        const int * out_nodes, int out_count) {
    for (int oi = 0; oi < out_count; ++oi) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[oi]];
        for (int j = node_idx; j < node_idx + node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = cgraph->nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE) {
                    continue;
                }
                if (ink2_tensors_overlap(dst, src)) {
                    bool found = false;
                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ink2_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        const int out = i + n - 1;
        if (!ink2_can_fuse_subgraph(cgraph, i, n, ops, &out, 1)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst) || !ggml_are_same_shape(x, dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ink2_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ink2_tensors_overlap(x, dst)) || (w && ink2_tensors_overlap(w, dst)) ||
            (f && ink2_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// SiTU on the halves of a merged gate_up:
//   [CONT(gate_view) ->] SCALE -> TANH -> SCALE, SIGMOID, MUL, VIEW(up_view), [CONT(up_view) ->] SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const bool has_gate_cont = cgraph->nodes[i]->op == GGML_OP_CONT;
    const int  g0            = i + (has_gate_cont ? 1 : 0);
    if (g0 + 10 > cgraph->n_nodes) {
        return 0;
    }

    ggml_tensor ** gnd = cgraph->nodes + g0;
    if (gnd[0]->op != GGML_OP_SCALE || gnd[1]->op != GGML_OP_UNARY || gnd[2]->op != GGML_OP_SCALE ||
        gnd[3]->op != GGML_OP_UNARY || gnd[4]->op != GGML_OP_MUL   || gnd[5]->op != GGML_OP_VIEW) {
        return 0;
    }

    const bool has_up_cont = (g0 + 6 < cgraph->n_nodes && gnd[6]->op == GGML_OP_CONT);
    const int  u0          = g0 + 6 + (has_up_cont ? 1 : 0);
    if (u0 + 4 > cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor ** und = cgraph->nodes + u0;
    if (und[0]->op != GGML_OP_SCALE || und[1]->op != GGML_OP_UNARY || und[2]->op != GGML_OP_SCALE || und[3]->op != GGML_OP_MUL) {
        return 0;
    }

    const ggml_tensor * gate_in = gnd[0]->src[0];
    if (has_gate_cont && gate_in != cgraph->nodes[i]) {
        return 0;
    }
    const ggml_tensor * gate = has_gate_cont ? cgraph->nodes[i]->src[0] : gate_in;

    const ggml_tensor * up_view = gnd[5];
    const ggml_tensor * up_in   = has_up_cont ? gnd[6] : up_view;
    if (has_up_cont && gnd[6]->src[0] != up_view) {
        return 0;
    }
    const ggml_tensor * up = up_view;

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(gnd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(gnd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(und[1]) != GGML_UNARY_OP_TANH ||
        gnd[1]->src[0] != gnd[0] || gnd[2]->src[0] != gnd[1] || gnd[3]->src[0] != gate_in || !is_mul_of(gnd[4], gnd[2], gnd[3]) ||
        und[0]->src[0] != up_in  || und[1]->src[0] != und[0] || und[2]->src[0] != und[1]   || !is_mul_of(und[3], gnd[4], und[2])) {
        return 0;
    }

    ggml_tensor * dst = und[3];
    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, dst) || !ggml_is_contiguous(dst)) {
        return 0;
    }

    const int n_total = (u0 + 4) - i;
    for (int k = 0; k < n_total; ++k) {
        if (cgraph->nodes[i + k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // Exclude the external up_view (g0 + 5) from the subgraph check.
    int     idxs[12];
    ggml_op ops_ext[12];
    int     n_sub = 0;
    for (int k = i; k < i + n_total; ++k) {
        if (k == g0 + 5) {
            continue;
        }
        idxs[n_sub]    = k;
        ops_ext[n_sub] = cgraph->nodes[k]->op;
        n_sub++;
    }
    const int out = u0 + 3;
    if (!ink2_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, &out, 1) ||
        !ink2_check_memory_ranges(cgraph, i, n_total, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(gnd[0], 0), ggml_get_op_params_f32(gnd[2], 0),
        ggml_get_op_params_f32(und[0], 0), ggml_get_op_params_f32(und[2], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(gnd[0], 1), ggml_get_op_params_f32(gnd[2], 1),
        ggml_get_op_params_f32(und[0], 1), ggml_get_op_params_f32(und[2], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, dst);
    return n_total - 1;
}

// Depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> [SCALE] -> SOFT_MAX, (TRANSPOSE|PERMUTE) -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 6 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    int k = j + 1;
    const bool has_rep = cgraph->nodes[k]->op == GGML_OP_REPEAT;
    if (has_rep) {
        k++;
    }
    if (k + 5 > cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[k++];

    const ggml_tensor * sc = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_SCALE) {
        sc = cgraph->nodes[k++];
    }
    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * sm  = cgraph->nodes[k++];
    const ggml_tensor * tr  = cgraph->nodes[k++];
    const ggml_tensor * ct  = cgraph->nodes[k++];
    ggml_tensor *       mm2 = cgraph->nodes[k++];

    if (sm->op != GGML_OP_SOFT_MAX || !ink2_is_transpose_01(tr) || ct->op != GGML_OP_CONT || mm2->op != GGML_OP_MUL_MAT) {
        return 0;
    }

    const int n = k - i;
    ggml_op ops[9];
    for (int m = 0; m < n; ++m) {
        ops[m] = cgraph->nodes[i + m]->op;
    }

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    const ggml_tensor * sm_in = sc ? sc : mm1;
    if (sc && (sc->src[0] != mm1 || sc->type != GGML_TYPE_F32 || ggml_get_op_params_f32(sc, 1) != 0.0f)) {
        return 0;
    }
    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != sm_in || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        T > 65535 || Q > 65535 ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ink2_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ink2_check_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps   = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    const float scale = ggml_get_op_params_f32(sm, 0) * (sc ? ggml_get_op_params_f32(sc, 0) : 1.0f);
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, scale, mm2);
    return n - 1;
}

// Loop controller:
//   CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
//   MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = (int) (sizeof(ops)/sizeof(ops[0]));

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    const int outs[] = { i + 3, i + n - 1 };
    if (!ink2_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) || !ink2_check_memory_ranges(cgraph, i, n, outs, 2) ||
        ink2_tensors_overlap(dst, down)) {
        return 0;
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n - 1;
}

// Short conv: CONCAT(past, cur^T) -> state store (VIEW, VIEW, CPY) -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// Each tap: VIEW(x) -> (TRANSPOSE|PERMUTE) -> CONT -> [RESHAPE], [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || !ink2_is_transpose_01(xin) || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int idx) {
        idxs[n_sub] = idx;
        ops[n_sub]  = cgraph->nodes[idx]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // State store: VIEW(tail), VIEW(cell), CPY(tail, cell).
    const ggml_tensor * tail = cgraph->nodes[k];
    const ggml_tensor * cell = cgraph->nodes[k + 1];
    const ggml_tensor * cpy  = cgraph->nodes[k + 2];
    if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
        tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
        tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
        cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
        ggml_get_op_params_i32(cpy, 0) != 0) {
        return 0;
    }
    const int     cpy_idx = k + 2;
    const int64_t kw      = 1;
    const int64_t slot_s  = 0;
    const int64_t ch_s    = K1;
    const int64_t seq_s   = cell->nb[1]/sizeof(float);
    add_node(k);     // tail
    add_node(k + 2); // cpy (cell is an external view of the state buffer)
    k += 3;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // Input-dependent taps, one per lag.
    const ggml_tensor * dyn     = nullptr;
    const ggml_tensor * d3      = nullptr;
    int64_t             n_heads = 0;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 8 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            if (win->op != GGML_OP_VIEW || !ink2_is_transpose_01(tr) || ct->op != GGML_OP_CONT ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr) {
                return 0;
            }
            add_node(k);
            add_node(k + 1);
            add_node(k + 2);
            k += 3;

            const ggml_tensor * wr = ct;
            if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_RESHAPE && cgraph->nodes[k]->src[0] == ct) {
                wr = cgraph->nodes[k];
                add_node(k);
                k += 1;
            }

            if (lag == 0) {
                if (k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_RESHAPE) {
                    return 0;
                }
                d3 = cgraph->nodes[k];
                if (d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // external view of taps input
            }

            if (k + 4 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            const bool tap_src_ok =
                (tap->view_src == dyn && tap->view_offs == dyn->view_offs + (size_t) lag*sizeof(float)) ||
                (tap->view_src == d3  && tap->view_offs == (size_t) lag*sizeof(float));
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                !tap_src_ok || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // Optional residual add after attention and FFN output convs.
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int outs[] = { cpy_idx, k };
            add_node(k);
            if (ink2_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ink2_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    const bool cur_in_place = cur->data == dst->data;
    // When past aliases cell directly (recurrent cache updated in place), running the full sequence per thread
    // reads the K - 1 past values into registers before storing the new state at ts == Ts - 1, so it is race-free
    // for both decode and prefill.
    const bool exact_past_cell = kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    const bool one_run      = cur_in_place || exact_past_cell || Ts <= 8;
    const bool past_is_cell = one_run && exact_past_cell;
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ink2_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ink2_tensors_overlap(resid, dst)) ||
        ink2_tensors_overlap(cell, dst) || (resid && ink2_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ink2_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ink2_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = (int) n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = (int) kw;
    args.run          = one_run ? (int) Ts : 1;
    args.C            = (int) C;
    args.K            = (int) K;
    args.Ts           = (int) Ts;
    args.S            = (int) S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
#if defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS) || defined(GGML_MUSA_GRAPHS)
    // check_node_graph_compatibility_and_refresh_copy_ops recorded every GGML_OP_CPY in
    // cpy_dest_ptrs before fusion; advance the index past the absorbed state-store CPY so
    // subsequent KV-cache copies still read their own destination pointers (#686).
    if (cuda_ctx->cuda_graph && cuda_ctx->cuda_graph->use_cpy_indirection) {
        cuda_ctx->cuda_graph->graph_cpynode_index++;
    }
#endif
    return n - 1;
}

int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}
