#include "hc-combine-k80.cuh"

// Element i of stream s of token t: res + out[t] * w[s, t]. The sigmoid and the scale take the expressions of
// ggml's sigmoid and scale kernels, and the multiply and the add round on their own, as their kernels do, so the
// result matches the unfused graph bit for bit.
static __global__ void hc_combine_k80(const float * __restrict__ res, const float * __restrict__ out,
        const float * __restrict__ inj, float * dst, const int n, const int hc, const int64_t total,
        const float scale, const float bias) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int64_t st = i / n; // s + hc*t
    const int64_t t  = st / hc;
    const float   sg = 1.0f / (1.0f + expf(-inj[st]));
    const float   w  = scale * sg + bias;
    dst[i] = __fadd_rn(res[i], __fmul_rn(out[t*n + (i - st*n)], w));
}

// a node the fused launch skips must feed only the next node of the chain
static bool hc_combine_used_once(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t h = ggml_hash_find(&cgraph->visited_hash_set, t);
    return ggml_bitset_get(cgraph->visited_hash_set.used, h) && cgraph->use_counts[h] == 1;
}

static bool hc_combine_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool ggml_cuda_should_fuse_hc_combine_k80(const ggml_cgraph * cgraph, int i, int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= 500 || i + 6 > cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_op ops[6] = { GGML_OP_REPEAT, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_RESHAPE, GGML_OP_MUL, GGML_OP_ADD };
    for (int k = 0; k < 6; ++k) {
        if (n[k]->op != ops[k]) {
            return false;
        }
    }
    const ggml_tensor * rep = n[0], * sig = n[1], * scl = n[2], * rsh = n[3], * mul = n[4], * add = n[5];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    // add = residual + repeat(out) * reshape(scale(sigmoid(inject)))
    if (scl->src[0] != sig || rsh->src[0] != scl || mul->src[0] != rep || mul->src[1] != rsh || add->src[1] != mul) {
        return false;
    }
    const ggml_tensor * res = add->src[0], * out = rep->src[0], * inj = sig->src[0];
    for (const ggml_tensor * t : { res, out, inj, add }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    // res and add [n, hc, tokens], out [n, 1, tokens], the weights [1, hc, tokens]
    if (!ggml_are_same_shape(res, add) || !ggml_are_same_shape(rep, add) || !ggml_are_same_shape(mul, add) || add->ne[3] != 1
        || out->ne[0] != add->ne[0] || out->ne[1] != 1 || out->ne[2] != add->ne[2] || out->ne[3] != 1
        || rsh->ne[0] != 1 || rsh->ne[1] != add->ne[1] || rsh->ne[2] != add->ne[2] || ggml_nelements(inj) != add->ne[1]*add->ne[2]) {
        return false;
    }
    for (const ggml_tensor * t : { rep, sig, scl, rsh, mul }) {
        if (!hc_combine_used_once(cgraph, t)) {
            return false;
        }
    }
    // out and inject were last used by skipped nodes, so the allocator may have given their memory to the add: the
    // launch reads them as it writes, so they must not overlap it, and res may only coincide with it
    if (hc_combine_overlap(add, out) || hc_combine_overlap(add, inj) || (add->data != res->data && hc_combine_overlap(add, res))) {
        return false;
    }
    return true;
}

void ggml_cuda_op_hc_combine_k80(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * rep = cgraph->nodes[i], * sig = cgraph->nodes[i + 1], * scl = cgraph->nodes[i + 2];
    ggml_tensor * add = cgraph->nodes[i + 5];
    float scale, bias;
    memcpy(&scale, (const float *) scl->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) scl->op_params + 1, sizeof(float));
    const int64_t total = ggml_nelements(add);
    hc_combine_k80<<<(total + 255)/256, 256, 0, ctx.stream()>>>(
        (const float *) add->src[0]->data, (const float *) rep->src[0]->data, (const float *) sig->src[0]->data,
        (float *) add->data, (int) add->ne[0], (int) add->ne[1], total, scale, bias);
    CUDA_CHECK(cudaGetLastError());
}
