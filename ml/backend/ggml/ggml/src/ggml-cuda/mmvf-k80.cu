#include "mmvf-k80.cuh"

static constexpr int MMVF_K80_THREADS = 128;
static constexpr int MMVF_K80_STEPS   = 4; // steps per block: amortizes the shared-memory src1 load

// dst[i12, i01] = sum_i00 src0[i00, i01, i02] * src1[i00, i12] with i02 = i12 / r2 (blockIdx.y = i02).
// L = ncols/16 lanes share a src0 row, 16 values each; the row is read and converted once for the
// up to gc src1 heads of its group that block z handles, so a large group can spread across blocks.
template <int ncols>
static __global__ void __launch_bounds__(MMVF_K80_THREADS) mul_mat_vec_f_k80(
        const half * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int nrows, const int r2, const int gc,
        const int64_t stride_row, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst) {
    constexpr int L   = ncols / 16;
    constexpr int CPW = WARP_SIZE / L; // rows per warp per step
    extern __shared__ float ys[];      // [gn][ncols]

    const int i02 = blockIdx.y;
    const int g0  = blockIdx.z * gc;
    const int gn  = min(gc, r2 - g0);
    for (int i = threadIdx.x; i < gn*ncols; i += blockDim.x) {
        ys[i] = y[(int64_t) (i02*r2 + g0 + i/ncols)*stride_channel_y + i % ncols];
    }
    __syncthreads();

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int nw   = blockDim.x / WARP_SIZE;
    const int sub  = lane % L;
    const int rw   = lane / L;
    const half * xc = x + i02*stride_channel_x + sub*16;

    for (int row0 = (blockIdx.x*nw + warp)*CPW; row0 < nrows; row0 += gridDim.x*nw*CPW) {
        const int row = row0 + rw;
        float xf[16];
        if (row < nrows) {
            const uint4 * p = (const uint4 *) (xc + row*stride_row);
            const uint4 a = __ldg(p);
            const uint4 b = __ldg(p + 1);
            const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 f = __half22float2(*(const half2 *) &w[i]);
                xf[2*i + 0] = f.x;
                xf[2*i + 1] = f.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                xf[i] = 0.0f;
            }
        }
        for (int g = 0; g < gn; ++g) {
            const float4 * y4 = (const float4 *) (ys + g*ncols + sub*16);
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
            for (int o = L/2; o > 0; o >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFF, s, o, L);
            }
            if (sub == 0 && row < nrows) {
                dst[(int64_t) (i02*r2 + g0 + g)*stride_channel_dst + row] = s;
            }
        }
    }
}

bool ggml_cuda_should_use_mmvf_k80(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    const int64_t ncols = src0->ne[0];
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 700 // pre-Volta (Kepler, Maxwell, Pascal — FA off, #784)
        && src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && (ncols == 64 || ncols == 128 || ncols == 256 || ncols == 512) && src1->ne[0] == ncols
        && src1->ne[1] == 1 && src0->ne[3] == 1 && src1->ne[3] == 1 && src1->ne[2] % src0->ne[2] == 0
        && src0->nb[0] == ggml_type_size(GGML_TYPE_F16) && src1->nb[0] == ggml_type_size(GGML_TYPE_F32)
        && dst->nb[0] == ggml_type_size(GGML_TYPE_F32) // rows along dim 0; heads by dst->nb[2]
        // the kernel reads src0 rows as uint4
        && (uintptr_t) src0->data % 16 == 0 && src0->nb[1] % 16 == 0 && src0->nb[2] % 16 == 0;
}

template <int ncols>
static void launch_mul_mat_vec_f_k80(
        const half * x, const float * y, float * dst, const int nrows, const int nchannels_x, const int r2,
        const int64_t stride_row, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        cudaStream_t stream) {
    constexpr int rows_per_step = (MMVF_K80_THREADS/WARP_SIZE) * (WARP_SIZE/(ncols/16));
    const int gc = nchannels_x >= 4 ? r2 : min(r2, 4); // few src0 channels: split the group for parallelism
    const dim3 grid((nrows + rows_per_step*MMVF_K80_STEPS - 1)/(rows_per_step*MMVF_K80_STEPS), nchannels_x, (r2 + gc - 1)/gc);
    mul_mat_vec_f_k80<ncols><<<grid, MMVF_K80_THREADS, gc*ncols*sizeof(float), stream>>>(
        x, y, dst, nrows, r2, gc, stride_row, stride_channel_x, stride_channel_y, stride_channel_dst);
}

void ggml_cuda_mul_mat_vec_f_k80(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half  * x = (const half  *) src0->data;
    const float * y = (const float *) src1->data;
    float     * d = (float       *) dst->data;
    const int nrows       = src0->ne[1];
    const int nchannels_x = src0->ne[2];
    const int r2          = src1->ne[2] / src0->ne[2];
    const int64_t stride_row         = src0->nb[1] / sizeof(half);
    const int64_t stride_channel_x   = src0->nb[2] / sizeof(half);
    const int64_t stride_channel_y   = src1->nb[2] / sizeof(float);
    const int64_t stride_channel_dst = dst->nb[2]  / sizeof(float);
    cudaStream_t stream = ctx.stream();

    switch (src0->ne[0]) {
        case 64:
            launch_mul_mat_vec_f_k80<64>(x, y, d, nrows, nchannels_x, r2, stride_row, stride_channel_x, stride_channel_y, stride_channel_dst, stream);
            break;
        case 128:
            launch_mul_mat_vec_f_k80<128>(x, y, d, nrows, nchannels_x, r2, stride_row, stride_channel_x, stride_channel_y, stride_channel_dst, stream);
            break;
        case 256:
            launch_mul_mat_vec_f_k80<256>(x, y, d, nrows, nchannels_x, r2, stride_row, stride_channel_x, stride_channel_y, stride_channel_dst, stream);
            break;
        case 512:
            launch_mul_mat_vec_f_k80<512>(x, y, d, nrows, nchannels_x, r2, stride_row, stride_channel_x, stride_channel_y, stride_channel_dst, stream);
            break;
        default:
            GGML_ABORT("unsupported ncols");
    }
    CUDA_CHECK(cudaGetLastError());
}

// Decode attention's KQV over the transposed f16 value cache (#628): dst[d, h] = sum_j x[j, d, h/r2] * y[j, h].
// ggml's mul_mat_vec_f reads each value row once per query head; here warp w of block (x, y, z) reads value
// rows KQV_K80_ROWS*(x*warps + w).. of value head y once, over key split z, for all r2 query heads of that
// head. The block's warps share the scores through the read-only cache. Splits write partial sums, which a
// second kernel adds in split order, so the result does not depend on scheduling.
static constexpr int KQV_K80_WARPS = 4;
static constexpr int KQV_K80_ROWS  = 8;   // value rows per warp
static constexpr int KQV_K80_TILE  = 256; // splits hold whole multiples of this many keys

template <int G>
static __global__ void __launch_bounds__(WARP_SIZE*KQV_K80_WARPS) kqv_k80(
        const half * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int nkeys, const int nrows, const int keys_per_split, const int r2, const int ng,
        const int64_t stride_row, const int64_t stride_channel_x, const int64_t stride_channel_y,
        const int64_t stride_channel_dst, const int64_t stride_split_dst) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int i02  = blockIdx.y / ng;
    const int g0   = (blockIdx.y % ng) * G;
    const int row0 = (blockIdx.x*KQV_K80_WARPS + warp)*KQV_K80_ROWS;
    const int k0   = blockIdx.z*keys_per_split;
    const int k1   = min(k0 + keys_per_split, nkeys);

    x += i02*stride_channel_x;
    y += (int64_t) (i02*r2 + g0)*stride_channel_y;

    float acc[KQV_K80_ROWS][G] = {};
#pragma unroll 4
    for (int k = k0 + 2*lane; k < k1; k += 2*WARP_SIZE) {
        const bool pair = k + 1 < k1; // the second key of a pair past k1 gets a score of 0 and reads no value
        float2 s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            s[g] = make_float2(__ldg(y + g*stride_channel_y + k), pair ? __ldg(y + g*stride_channel_y + k + 1) : 0.0f);
        }
#pragma unroll
        for (int r = 0; r < KQV_K80_ROWS; ++r) {
            const half * xr = x + (int64_t) min(row0 + r, nrows - 1)*stride_row + k;
            const float2 v = pair ? __half22float2(*(const half2 *) xr) : make_float2(__half2float(*xr), 0.0f);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[r][g] = fmaf(v.x, s[g].x, fmaf(v.y, s[g].y, acc[r][g]));
            }
        }
    }

#pragma unroll
    for (int r = 0; r < KQV_K80_ROWS; ++r) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float v = warp_reduce_sum(acc[r][g]);
            if (lane == 0 && row0 + r < nrows) {
                dst[blockIdx.z*stride_split_dst + (int64_t) (i02*r2 + g0 + g)*stride_channel_dst + row0 + r] = v;
            }
        }
    }
}

// dst[d, h] = sum over splits s, in order, of partial[s][h][d].
static __global__ void kqv_k80_reduce(const float * __restrict__ partial, float * __restrict__ dst, const int nrows,
        const int nchannels, const int nsplits, const int64_t stride_channel_dst) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nrows*nchannels) {
        return;
    }
    float s = 0.0f;
    for (int z = 0; z < nsplits; ++z) {
        s += partial[(int64_t) z*nrows*nchannels + i];
    }
    dst[(int64_t) (i / nrows)*stride_channel_dst + i % nrows] = s;
}

bool ggml_cuda_should_use_kqv_k80(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    const int64_t r2 = src0->ne[2] > 0 ? src1->ne[2] / src0->ne[2] : 0;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 700 // pre-Volta (Kepler, Maxwell, Pascal — FA off, #784)
        && src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && src1->ne[0] == src0->ne[0] && src1->ne[1] == 1 && src0->ne[3] == 1 && src1->ne[3] == 1
        && (src0->ne[1] == 64 || src0->ne[1] == 128 || src0->ne[1] == 256 || src0->ne[1] == 512) // value head sizes
        && src1->ne[2] % src0->ne[2] == 0 && (r2 == 1 || r2 == 2 || r2 == 4 || r2 == 8 || (r2 > 8 && r2 % 8 == 0))
        && src0->nb[0] == ggml_type_size(GGML_TYPE_F16) && src1->nb[0] == ggml_type_size(GGML_TYPE_F32)
        && dst->nb[0] == ggml_type_size(GGML_TYPE_F32) && dst->nb[1] == dst->ne[0]*dst->nb[0]
        // the kernel reads value rows as half2
        && (uintptr_t) src0->data % 4 == 0 && src0->nb[1] % 4 == 0 && src0->nb[2] % 4 == 0;
}

template <int G>
static void launch_kqv_k80(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int nkeys     = src0->ne[0];
    const int nrows     = src0->ne[1];
    const int nchannels = src1->ne[2];
    const int r2        = nchannels / src0->ne[2];
    const int ng        = r2 / G;
    const int rows_per_block = KQV_K80_ROWS*KQV_K80_WARPS;
    const int blocks_xy = (nrows + rows_per_block - 1)/rows_per_block*src0->ne[2]*ng;
    // split the keys until about 256 blocks run, enough warps to hide the K80's memory latency, a tile or more each
    const int nsplits   = std::max(1, std::min((256 + blocks_xy - 1)/blocks_xy, (nkeys + KQV_K80_TILE - 1)/KQV_K80_TILE));
    const int keys_per_split = (nkeys + nsplits*KQV_K80_TILE - 1)/(nsplits*KQV_K80_TILE)*KQV_K80_TILE;
    const int64_t stride_channel_dst = dst->nb[2] / sizeof(float);

    ggml_cuda_pool_alloc<float> partial(ctx.pool());
    float * out = (float *) dst->data;
    int64_t out_channel = stride_channel_dst, out_split = 0;
    if (nsplits > 1) {
        partial.alloc((size_t) nsplits*nchannels*nrows);
        out = partial.get();
        out_channel = nrows;
        out_split = (int64_t) nchannels*nrows;
    }
    const dim3 grid((nrows + rows_per_block - 1)/rows_per_block, src0->ne[2]*ng, (nkeys + keys_per_split - 1)/keys_per_split);
    kqv_k80<G><<<grid, WARP_SIZE*KQV_K80_WARPS, 0, ctx.stream()>>>(
        (const half *) src0->data, (const float *) src1->data, out, nkeys, nrows, keys_per_split, r2, ng,
        src0->nb[1] / sizeof(half), src0->nb[2] / sizeof(half), src1->nb[2] / sizeof(float), out_channel, out_split);
    if (nsplits > 1) {
        kqv_k80_reduce<<<(nrows*nchannels + 255)/256, 256, 0, ctx.stream()>>>(
            partial.get(), (float *) dst->data, nrows, nchannels, grid.z, stride_channel_dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_kqv_k80(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t r2 = src1->ne[2] / src0->ne[2];
    if (r2 >= 8 && r2 % 8 == 0) {
        launch_kqv_k80<8>(ctx, src0, src1, dst);
        return;
    }
    switch (r2) {
        case 1: launch_kqv_k80<1>(ctx, src0, src1, dst); break;
        case 2: launch_kqv_k80<2>(ctx, src0, src1, dst); break;
        case 4: launch_kqv_k80<4>(ctx, src0, src1, dst); break;
        default: GGML_ABORT("unsupported query heads per value head");
    }
}
