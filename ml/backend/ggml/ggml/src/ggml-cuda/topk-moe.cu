#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "topk-moe.cuh"

#include <initializer_list>

/*
    This kernel does the following:
    1. softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models

    With sigmoid, step 1 takes each logit's sigmoid instead (#637): flint routes by sigmoid, without a bias.
    With bias as well, step 2 ranks each sigmoid plus its expert's bias, and the weights stay the unbiased
    sigmoids (#661): inkling routes this way, as llama.cpp's build_moe_ffn does with exp_probs_b.
*/
template <int n_experts, bool with_norm, bool sigmoid = false, bool bias = false>
__launch_bounds__(4 * WARP_SIZE, 1) __global__ void topk_moe_cuda(const float * logits,
                                                                  float *       weights,
                                                                  int32_t *     ids,
                                                                  const int     n_rows,
                                                                  const int     n_expert_used,
                                                                  const float * bias_v) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = (n_experts > WARP_SIZE) ? n_experts / WARP_SIZE : 1;

    float logits_r[experts_per_thread];

#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert        = i + threadIdx.x;
        logits_r[i / WARP_SIZE] = n_experts % WARP_SIZE == 0 || expert < n_experts ? logits[expert] : -INFINITY;
    }

    float wt[experts_per_thread];

    if constexpr (sigmoid) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            // as ggml's unary sigmoid computes it; a padded expert stays at -inf
            const int expert = threadIdx.x + i * WARP_SIZE;
            wt[i] = n_experts % WARP_SIZE == 0 || expert < n_experts ? 1.0f / (1.0f + expf(-logits_r[i])) : -INFINITY;
        }
    } else {
    float max_val = logits_r[0];

#pragma unroll
    for (int i = 1; i < experts_per_thread; i++) {
        const float val = logits_r[i];
        max_val         = max(val, max_val);
    }

    max_val = warp_reduce_max(max_val);

    float tmp = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const float val = logits_r[i];
        wt[i]           = expf(val - max_val);
        tmp += wt[i];
    }

    tmp = warp_reduce_sum(tmp);

    const float inv_sum = 1.0f / tmp;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = wt[i] * inv_sum;
    }
    }

    // with a bias, wt ranks the experts and wu keeps their weights
    float wu[bias ? experts_per_thread : 1];
    if constexpr (bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            const int expert = threadIdx.x + i * WARP_SIZE;
            wu[i] = wt[i];
            if (n_experts % WARP_SIZE == 0 || expert < n_experts) {
                wt[i] += bias_v[expert];
            }
        }
    }

    //at this point, each thread holds a portion of softmax,
    //we do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    extern __shared__ float data_topk_shared[];
    float *                 wt_shared_ptr = data_topk_shared + threadIdx.y * n_expert_used;

    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

#pragma unroll
        for (int i = 1; i < experts_per_thread; i++) {
            const int expert = threadIdx.x + i * WARP_SIZE;
            if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && wt[i] > max_val) {
                max_val    = wt[i];
                max_expert = expert;
            }
        }

#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
            const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
            const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
            if (val > max_val || (val == max_val && expert < max_expert)) {
                max_val    = val;
                max_expert = expert;
            }
        }

        if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
            float w = max_val;
            if constexpr (bias) {
                w = wu[max_expert / WARP_SIZE];
            }
            wt[max_expert / WARP_SIZE] = -INFINITY;

            wt_shared_ptr[k] = w;
            ids[k]           = max_expert;
            if constexpr (with_norm) {
                wt_sum += w;
            }
        }
    }

    if constexpr (with_norm) {
        wt_sum              = warp_reduce_sum(wt_sum);
        const float inv_sum = 1.0f / wt_sum;

        for (int i = threadIdx.x; i < n_expert_used; i += WARP_SIZE) {
            wt_shared_ptr[i] = wt_shared_ptr[i] * inv_sum;
        }
    }

    for (int i = threadIdx.x; i < n_expert_used; i += WARP_SIZE) {
        weights[i] = wt_shared_ptr[i];
    }
}

template <bool with_norm, bool sigmoid, bool bias = false>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float *               bias_v = nullptr) {
    const int    rows_per_block = 4;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(WARP_SIZE, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();

    const int nbytes_shared = n_expert_used * rows_per_block * sizeof(float);

    switch (n_expert) {
        case 1:
            topk_moe_cuda<1, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        case 2:
            topk_moe_cuda<2, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        case 4:
            topk_moe_cuda<4, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        case 8:
            topk_moe_cuda<8, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        case 16:
            topk_moe_cuda<16, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        case 32:
            topk_moe_cuda<32, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        case 64:
            topk_moe_cuda<64, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        case 128:
            topk_moe_cuda<128, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        case 256:
            topk_moe_cuda<256, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        case 512:
            topk_moe_cuda<512, with_norm, sigmoid, bias>
                <<<grid_dims, block_dims, nbytes_shared, stream>>>(logits, weights, ids, n_rows, n_expert_used, bias_v);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
            break;
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context & ctx,
                           const ggml_tensor *         logits,
                           ggml_tensor *               weights,
                           ggml_tensor *               ids,
                           const bool                  with_norm,
                           const ggml_tensor *         bias) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->src[0]->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    // logits is the fusion's first node: a softmax, or a sigmoid (ggml_cuda_topk_moe_sigmoid_ops)
    const bool sigmoid = logits->op == GGML_OP_UNARY;

    if (with_norm && sigmoid && bias) {
        launch_topk_moe_cuda<true, true, true>(ctx, logits_d, weights_d, ids_d, n_rows, n_experts, n_expert_used,
                                               (const float *) bias->data);
    } else if (with_norm && sigmoid) {
        launch_topk_moe_cuda<true, true>(ctx, logits_d, weights_d, ids_d, n_rows, n_experts, n_expert_used);
    } else if (with_norm) {
        launch_topk_moe_cuda<true, false>(ctx, logits_d, weights_d, ids_d, n_rows, n_experts, n_expert_used);
    } else {
        launch_topk_moe_cuda<false, false>(ctx, logits_d, weights_d, ids_d, n_rows, n_experts, n_expert_used);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * softmax, const ggml_tensor * weights) {
    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

    if (!ggml_is_contiguous(softmax->src[0]) || !ggml_is_contiguous(weights)) {
        return false;
    }

    if (scale != 1.0f || max_bias != 0.0f) {
        return false;
    }

    // don't fuse when masks or sinks are present
    if (softmax->src[1] || softmax->src[2]) {
        return false;
    }

    const int n_expert = softmax->ne[0];
    // n_expert must be a power of 2
    if ((n_expert & (n_expert - 1)) != 0 || n_expert > 512) {
        return false;
    }

    return true;
}

std::initializer_list<enum ggml_op> ggml_cuda_topk_moe_ops(bool norm) {
    static std::initializer_list<enum ggml_op> norm_ops = { GGML_OP_SOFT_MAX, GGML_OP_RESHAPE,  GGML_OP_ARGSORT,
                                                            GGML_OP_VIEW,     GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                                            GGML_OP_SUM_ROWS, GGML_OP_DIV,      GGML_OP_RESHAPE };

    static std::initializer_list<enum ggml_op> no_norm_ops = { GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT,
                                                               GGML_OP_VIEW, GGML_OP_GET_ROWS };

    if (norm) {
        return norm_ops;
    }
    return no_norm_ops;
}

// sigmoid gating without a bias, with the weights normalized: the softmax ops with the softmax's place taken
// by a sigmoid
std::initializer_list<enum ggml_op> ggml_cuda_topk_moe_sigmoid_ops() {
    static std::initializer_list<enum ggml_op> ops = { GGML_OP_UNARY,    GGML_OP_RESHAPE,  GGML_OP_ARGSORT,
                                                       GGML_OP_VIEW,     GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                                       GGML_OP_SUM_ROWS, GGML_OP_DIV,      GGML_OP_RESHAPE };
    return ops;
}

bool ggml_cuda_should_use_topk_moe_sigmoid(const ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * const * n = cgraph->nodes + node_idx;
    if (ggml_get_unary_op(n[0]) != GGML_UNARY_OP_SIGMOID || n[0]->type != GGML_TYPE_F32) {
        return false;
    }
    // the ops must chain as the routing builds them, since the kernel skips the nodes between
    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[0] || n[3]->src[0] != n[2] || n[4]->src[0] != n[1] ||
        n[4]->src[1] != n[3] || n[5]->src[0] != n[4] || n[6]->src[0] != n[5] || n[7]->src[0] != n[5] ||
        n[7]->src[1] != n[6] || n[8]->src[0] != n[7]) {
        return false;
    }
    if (ggml_get_op_params_i32(n[2], 0) != GGML_SORT_ORDER_DESC) {
        return false;
    }
    if (!ggml_is_contiguous(n[0]->src[0]) || !ggml_is_contiguous(n[8])) {
        return false;
    }
    const int n_expert = n[0]->ne[0];
    return (n_expert & (n_expert - 1)) == 0 && n_expert <= 512;
}

// sigmoid gating with a bias added before the top-k (#661): the sigmoid ops with an add after the reshape
std::initializer_list<enum ggml_op> ggml_cuda_topk_moe_sigmoid_bias_ops() {
    static std::initializer_list<enum ggml_op> ops = { GGML_OP_UNARY,    GGML_OP_RESHAPE, GGML_OP_ADD,
                                                       GGML_OP_ARGSORT,  GGML_OP_VIEW,    GGML_OP_GET_ROWS,
                                                       GGML_OP_RESHAPE,  GGML_OP_SUM_ROWS, GGML_OP_DIV,
                                                       GGML_OP_RESHAPE };
    return ops;
}

bool ggml_cuda_should_use_topk_moe_sigmoid_bias(const ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * const * n = cgraph->nodes + node_idx;
    if (ggml_get_unary_op(n[0]) != GGML_UNARY_OP_SIGMOID || n[0]->type != GGML_TYPE_F32) {
        return false;
    }
    // the ops must chain as the routing builds them, since the kernel skips the nodes between; the top-k ranks
    // the add, and the weights come from the sigmoid
    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[0] || n[3]->src[0] != n[2] || n[4]->src[0] != n[3] ||
        n[5]->src[0] != n[1] || n[5]->src[1] != n[4] || n[6]->src[0] != n[5] || n[7]->src[0] != n[6] ||
        n[8]->src[0] != n[6] || n[8]->src[1] != n[7] || n[9]->src[0] != n[8]) {
        return false;
    }
    if (ggml_get_op_params_i32(n[3], 0) != GGML_SORT_ORDER_DESC) {
        return false;
    }
    const int n_expert = n[0]->ne[0];
    const ggml_tensor * bias = n[2]->src[1];
    if (bias->type != GGML_TYPE_F32 || ggml_nelements(bias) != n_expert || bias->ne[0] != n_expert ||
        !ggml_is_contiguous(bias)) {
        return false;
    }
    if (!ggml_is_contiguous(n[0]->src[0]) || !ggml_is_contiguous(n[9])) {
        return false;
    }
    return (n_expert & (n_expert - 1)) == 0 && n_expert <= 512;
}
