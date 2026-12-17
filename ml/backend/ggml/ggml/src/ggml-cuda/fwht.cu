#include "fwht.cuh"

#include <cmath>

#define GGML_CUDA_FWHT_BLOCK_NT 256

template <int N>
__launch_bounds__(4 * WARP_SIZE, 1)
static __global__ void fwht_cuda(
        const float * __restrict__ src,
        const float * __restrict__ signs,
        float * __restrict__ dst,
        const int64_t n_blocks,
        const int64_t n_blocks_per_row,
        const float scale,
        const int inverse) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_blocks) {
        return;
    }

    src += r * N;
    dst += r * N;
    const float * sg = signs ? (signs + (r % n_blocks_per_row) * N) : nullptr;

    constexpr int el_w = N / WARP_SIZE;
    float reg[el_w];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int idx = i * WARP_SIZE + lane;
        float v = src[idx] * scale;
        if (sg != nullptr && !inverse) {
            v *= sg[idx];
        }
        reg[i] = v;
    }

#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = __shfl_xor_sync(0xFFFFFFFF, val, h, WARP_SIZE);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = WARP_SIZE; h < N; h *= 2) {
        const int step = h / WARP_SIZE;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int idx = i * WARP_SIZE + lane;
        float v = reg[i];
        if (sg != nullptr && inverse) {
            v *= sg[idx];
        }
        dst[idx] = v;
    }
}

// Wide FWHT blocks (1024..8192): one block of N elements per thread block.
// Stages < WARP_SIZE use warp shuffles, stages [WARP_SIZE, NT) use shared memory,
// and stages >= NT stay in registers.
template <int N, int NT>
__launch_bounds__(NT, 1)
static __global__ void fwht_cuda_block(
        const float * __restrict__ src,
        const float * __restrict__ signs,
        float * __restrict__ dst,
        const int64_t n_blocks,
        const int64_t n_blocks_per_row,
        const float scale,
        const int inverse) {
    constexpr int NE = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % WARP_SIZE == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_blocks) {
        return;
    }

    src += r * N;
    dst += r * N;
    const float * sg = signs ? (signs + (r % n_blocks_per_row) * N) : nullptr;

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        const int idx = i * NT + tid;
        float v = src[idx] * scale;
        if (sg != nullptr && !inverse) {
            v *= sg[idx];
        }
        reg[i] = v;
    }

#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; ++j) {
            const float val  = reg[j];
            const float val2 = __shfl_xor_sync(0xFFFFFFFF, val, h, WARP_SIZE);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = WARP_SIZE; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; ++j) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; ++j) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        const int idx = i * NT + tid;
        float v = reg[i];
        if (sg != nullptr && inverse) {
            v *= sg[idx];
        }
        dst[idx] = v;
    }
}

bool ggml_cuda_fwht_supported(const ggml_tensor * dst) {
    const ggml_tensor * src   = dst->src[0];
    const ggml_tensor * signs = dst->src[1];

    if (src == nullptr || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (signs != nullptr) {
        if (signs->type != GGML_TYPE_F32 || !ggml_is_contiguous(signs) || signs->ne[0] != src->ne[0]) {
            return false;
        }
    }

    const int32_t block_size = ggml_get_op_params_i32(dst, 0);
    if (block_size <= 0 || src->ne[0] % block_size != 0) {
        return false;
    }

    switch (block_size) {
        case 64:
        case 128:
        case 256:
        case 512:
        case 1024:
        case 2048:
        case 4096:
        case 8192:
            return true;
        default:
            return false;
    }
}

void ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src   = dst->src[0];
    const ggml_tensor * signs = dst->src[1];

    const int32_t block_size = ggml_get_op_params_i32(dst, 0);
    const int32_t inverse    = ggml_get_op_params_i32(dst, 1);

    const int64_t n_blocks_per_row = src->ne[0] / block_size;
    const int64_t n_blocks         = ggml_nrows(src) * n_blocks_per_row;

    const float * src_d   = (const float *) src->data;
    const float * signs_d = signs ? (const float *) signs->data : nullptr;
    float       * dst_d   = (float *) dst->data;

    const float scale = 1.0f / sqrtf((float) block_size);
    cudaStream_t stream = ctx.stream();

    if (block_size <= 512) {
        constexpr int rows_per_block = 4;
        const int64_t num_blocks = (n_blocks + rows_per_block - 1) / rows_per_block;
        const dim3 grid_dims(num_blocks, 1, 1);
        const dim3 block_dims(WARP_SIZE, rows_per_block, 1);

        switch (block_size) {
            case 64:
                fwht_cuda<64><<<grid_dims, block_dims, 0, stream>>>(src_d, signs_d, dst_d, n_blocks, n_blocks_per_row, scale, inverse);
                return;
            case 128:
                fwht_cuda<128><<<grid_dims, block_dims, 0, stream>>>(src_d, signs_d, dst_d, n_blocks, n_blocks_per_row, scale, inverse);
                return;
            case 256:
                fwht_cuda<256><<<grid_dims, block_dims, 0, stream>>>(src_d, signs_d, dst_d, n_blocks, n_blocks_per_row, scale, inverse);
                return;
            case 512:
                fwht_cuda<512><<<grid_dims, block_dims, 0, stream>>>(src_d, signs_d, dst_d, n_blocks, n_blocks_per_row, scale, inverse);
                return;
            default:
                GGML_ABORT("unsupported FWHT block_size %d", block_size);
        }
    }

    constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;
    const dim3 grid_dims(n_blocks, 1, 1);
    const dim3 block_dims(nt, 1, 1);

    switch (block_size) {
        case 1024:
            fwht_cuda_block<1024, nt><<<grid_dims, block_dims, 0, stream>>>(src_d, signs_d, dst_d, n_blocks, n_blocks_per_row, scale, inverse);
            return;
        case 2048:
            fwht_cuda_block<2048, nt><<<grid_dims, block_dims, 0, stream>>>(src_d, signs_d, dst_d, n_blocks, n_blocks_per_row, scale, inverse);
            return;
        case 4096:
            fwht_cuda_block<4096, nt><<<grid_dims, block_dims, 0, stream>>>(src_d, signs_d, dst_d, n_blocks, n_blocks_per_row, scale, inverse);
            return;
        case 8192:
            fwht_cuda_block<8192, nt><<<grid_dims, block_dims, 0, stream>>>(src_d, signs_d, dst_d, n_blocks, n_blocks_per_row, scale, inverse);
            return;
        default:
            GGML_ABORT("unsupported FWHT block_size %d", block_size);
    }
}
