#include "custom-fusions.cuh"

#include "deltanet-k80.cuh"
#include "hc-combine-k80.cuh"
#include "hc-mix-k80.cuh"
#include "inkling2.cuh"
#include "mmvq-glu-sm61.cuh"
#include "mmvq-k80.cuh"
#include "moe-weighted-reduction.cuh"

int ggml_cuda_try_custom_fusions(
    ggml_backend_cuda_context * cuda_ctx,
    ggml_cgraph * cgraph,
    const int i,
    const ggml_cuda_arch_caps & caps) {
    ggml_tensor * node = cgraph->nodes[i];

    // Arch-neutral / multi-arch and Kepler custom fusions (preserving exact dispatch order).
    if (int delta = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return delta;
    }

    if (int delta = ggml_cuda_try_fuse_deltanet_k80(cuda_ctx, cgraph, i)) {
        return delta;
    }

    if (int delta = ggml_cuda_try_fuse_mmvq_k80(cuda_ctx, cgraph, i)) {
        return delta;
    }

    if (caps.has_dp4a && !caps.has_tensor_cores) {
        if (int delta = ggml_cuda_try_fuse_mmvq_sm61(cuda_ctx, cgraph, i)) {
            return delta;
        }
    }

    if (node->op == GGML_OP_MUL) {
        if (int delta = ggml_cuda_try_fuse_moe_weighted_reduction(cuda_ctx, cgraph, i)) {
            return delta;
        }
    }

    if (node->op == GGML_OP_REPEAT && ggml_cuda_should_fuse_hc_combine_k80(cgraph, i, caps.cc)) {
        ggml_cuda_op_hc_combine_k80(*cuda_ctx, cgraph, i);
        return 5;
    }

    if (node->op == GGML_OP_SCALE && ggml_cuda_should_fuse_hc_split_k80(cgraph, i, caps.cc)) {
        ggml_cuda_op_hc_split_k80(*cuda_ctx, cgraph, i);
        return 5;
    }

    if (node->op == GGML_OP_UNARY) {
        const int n_hc = ggml_cuda_should_fuse_hc_gate_mean_k80(cgraph, i, caps.cc);
        if (n_hc > 0) {
            ggml_cuda_op_hc_gate_mean_k80(*cuda_ctx, cgraph, i, n_hc);
            return n_hc - 1;
        }
    }

    return 0;
}
