#include "moe-weighted-reduction.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <vector>

// Fused MoE expert weighting and reduction:
//   dst[token, col] = sum_{e=0}^{k-1} (experts[token, e, col] * expert_scale[token, e]) * weights[token, e]
// Ported from llama.cpp b12973 ggml-cuda/moe-weighted-reduction.cu (#686).

static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}

static int32_t moe_node_use_count(const ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * node = cgraph->nodes[node_idx];
    const size_t hash_pos = ggml_hash_find(&cgraph->visited_hash_set, node);
    if (!ggml_bitset_get(cgraph->visited_hash_set.used, hash_pos)) {
        return 0;
    }
    return cgraph->use_counts[hash_pos];
}

static bool moe_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

static bool moe_can_fuse_subgraph(const ggml_cgraph * cgraph, int node_idx, int count, int output_idx) {
    if (node_idx + count > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < count; ++k) {
        const int idx = node_idx + k;
        const ggml_tensor * node = cgraph->nodes[idx];
        if (idx == output_idx) {
            continue;
        }
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int subgraph_uses = 0;
        for (int j = k + 1; j < count; ++j) {
            const ggml_tensor * other = cgraph->nodes[node_idx + j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (other->src[s] == node) {
                    subgraph_uses++;
                }
            }
        }
        if (subgraph_uses != moe_node_use_count(cgraph, idx)) {
            return false;
        }
        ggml_tensor * view_src = node->view_src;
        while (view_src) {
            bool in_subgraph = false;
            for (int m = 0; m < count; ++m) {
                if (cgraph->nodes[node_idx + m] == view_src) {
                    in_subgraph = true;
                    break;
                }
            }
            if (!in_subgraph && !(view_src->op == GGML_OP_NONE && !(view_src->flags & GGML_TENSOR_FLAG_INPUT))) {
                return false;
            }
            view_src = view_src->view_src;
        }
    }
    return true;
}

static bool moe_check_memory_ranges(const ggml_cgraph * cgraph, int node_idx, int node_count, int output_idx,
                                    const ggml_tensor * experts, int64_t n_tokens) {
    const ggml_tensor * dst = cgraph->nodes[output_idx];
    // For single-token decode, each thread reads experts[0..k-1, col] into a register before writing dst[col],
    // so dst may safely alias a row-aligned slice of experts (which ggml-alloc often reuses after MUL).
    const bool experts_alias_ok = n_tokens == 1 && experts != nullptr &&
        (uintptr_t) dst->data >= (uintptr_t) experts->data &&
        ((uintptr_t) dst->data - (uintptr_t) experts->data) % ((size_t) experts->ne[0] * sizeof(float)) == 0;
    for (int j = node_idx; j < node_idx + node_count; ++j) {
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];
            if (!src || src->op == GGML_OP_NONE) {
                continue;
            }
            if (src == experts && experts_alias_ok) {
                continue;
            }
            if (moe_tensors_overlap(dst, src)) {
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
    return true;
}

int ggml_cuda_try_fuse_moe_weighted_reduction(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return 0;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both (experts * expert_scale) * router_weight and experts * router_weight.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return 0;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return 0;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return 0;
    }

    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return 0;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return 0;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return 0;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return 0;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return 0;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!moe_can_fuse_subgraph(cgraph, node_idx, node_count, output_idx) ||
            !moe_check_memory_ranges(cgraph, node_idx, node_count, output_idx, experts, n_tokens)) {
        return 0;
    }

    ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, experts, expert_scale, weights, cgraph->nodes[output_idx]);
    return node_count - 1;
}
