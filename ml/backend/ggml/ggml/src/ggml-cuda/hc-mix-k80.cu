#include "hc-mix-k80.cuh"

// The kernels take the expressions of ggml's scale, SiLU and sigmoid kernels, and each multiply and add rounds on its
// own, as its kernel does, so the results match the unfused graph bit for bit.

// li [m, tokens] -> lo [nlo, tokens] = silu(scale*li + bias) over the first nlo values of each row, and
// inj [m - nlo, tokens] = scale*li + bias over the rest. lo may coincide with li for one token: each thread reads
// its own element before it writes it.
static __global__ void hc_split_k80(const float * li, float * lo, float * inj, const int m, const int nlo,
        const int64_t total, const float scale, const float bias) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int64_t t = i / m;
    const int     c = (int) (i - t*m);
    const float   x = scale * li[i] + bias;
    if (c < nlo) {
        lo[t*nlo + c] = x / (1.0f + expf(-x));
    } else {
        inj[t*(m - nlo) + (c - nlo)] = x;
    }
}

// xn, gate [n*hc, tokens] -> dst [n, tokens] = scale*(sum over s of xn*sigmoid(gate) at s*n + i) + bias, the streams
// summed in order, as the fused add sums them. dst may coincide with xn or gate for one token: each thread writes
// the element of stream 0 it read.
static __global__ void hc_gate_mean_k80(const float * xn, const float * gate, float * dst, const int n, const int hc,
        const int64_t total, const float scale, const float bias) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int64_t t = i / n;
    const int64_t o = t*n*hc + (i - t*n);
    float r = __fmul_rn(xn[o], 1.0f / (1.0f + expf(-gate[o])));
    for (int s = 1; s < hc; ++s) {
        const int64_t os = o + (int64_t) s*n;
        r = __fadd_rn(r, __fmul_rn(xn[os], 1.0f / (1.0f + expf(-gate[os]))));
    }
    dst[i] = scale * r + bias;
}

static bool hc_mix_is_k80(int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500;
}

// the number of the graph's nodes that read t
static int hc_mix_uses(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t h = ggml_hash_find(&cgraph->visited_hash_set, t);
    return ggml_bitset_get(cgraph->visited_hash_set.used, h) ? cgraph->use_counts[h] : -1;
}

static bool hc_mix_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool hc_mix_f32_2d(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[2] == 1 && t->ne[3] == 1;
}

// a view of the rows of src, ne0 values from value off on, one row per token
static bool hc_mix_row_view(const ggml_tensor * v, const ggml_tensor * src, const ggml_tensor * base, int64_t off,
        int64_t ne0, int64_t ne1, size_t nb1) {
    return v->op == GGML_OP_VIEW && v->src[0] == src && v->type == GGML_TYPE_F32 && v->ne[0] == ne0 && v->ne[1] == ne1
        && v->ne[2] == 1 && v->ne[3] == 1 && v->nb[0] == sizeof(float) && v->nb[1] == nb1
        && (const char *) v->data == (const char *) base->data + off*sizeof(float);
}

// SCALE (li) -> VIEW, CONT (lo) -> VIEW, CONT (inject) -> UNARY SILU (lo), as hcMixer.mix builds them
bool ggml_cuda_should_fuse_hc_split_k80(const ggml_cgraph * cgraph, int i, int cc) {
    if (!hc_mix_is_k80(cc) || i + 6 > cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * scl = n[0], * vlo = n[1], * clo = n[2], * vin = n[3], * cin = n[4], * silu = n[5];
    if (scl->op != GGML_OP_SCALE || clo->op != GGML_OP_CONT || cin->op != GGML_OP_CONT || silu->op != GGML_OP_UNARY
        || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }
    const ggml_tensor * li = scl->src[0];
    if (!hc_mix_f32_2d(li) || !hc_mix_f32_2d(scl) || !ggml_are_same_shape(li, scl)) {
        return false;
    }
    const int64_t m = scl->ne[0], tokens = scl->ne[1], nlo = vlo->ne[0];
    if (nlo <= 0 || nlo >= m
        || !hc_mix_row_view(vlo, scl, scl, 0, nlo, tokens, scl->nb[1])
        || !hc_mix_row_view(vin, scl, scl, nlo, m - nlo, tokens, scl->nb[1])
        || clo->src[0] != vlo || cin->src[0] != vin || silu->src[0] != clo
        || !hc_mix_f32_2d(clo) || !hc_mix_f32_2d(cin) || !hc_mix_f32_2d(silu)
        || !ggml_are_same_shape(clo, vlo) || !ggml_are_same_shape(cin, vin) || !ggml_are_same_shape(silu, clo)) {
        return false;
    }
    // the skipped nodes feed only the chain: the scale its two views, each view its copy, the SiLU input the SiLU
    if (hc_mix_uses(cgraph, scl) != 2 || hc_mix_uses(cgraph, vlo) != 1 || hc_mix_uses(cgraph, vin) != 1
        || hc_mix_uses(cgraph, clo) != 1) {
        return false;
    }
    // li was last read by the skipped scale, so the allocator may have given its memory to an output
    if (hc_mix_overlap(cin, li) || (hc_mix_overlap(silu, li) && !(tokens == 1 && silu->data == li->data))) {
        return false;
    }
    return true;
}

void ggml_cuda_op_hc_split_k80(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * scl = cgraph->nodes[i];
    ggml_tensor * cin = cgraph->nodes[i + 4], * silu = cgraph->nodes[i + 5];
    float scale, bias;
    memcpy(&scale, (const float *) scl->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) scl->op_params + 1, sizeof(float));
    const int64_t total = ggml_nelements(scl);
    hc_split_k80<<<(total + 255)/256, 256, 0, ctx.stream()>>>(
        (const float *) scl->src[0]->data, (float *) silu->data, (float *) cin->data, (int) scl->ne[0], (int) silu->ne[0],
        total, scale, bias);
    CUDA_CHECK(cudaGetLastError());
}

// UNARY SIGMOID (gate) -> MUL (xn) -> RESHAPE [n, hc, tokens] -> hc VIEWs, one per stream -> hc-1 ADDs -> SCALE,
// as hcMixer.mix builds them
int ggml_cuda_should_fuse_hc_gate_mean_k80(const ggml_cgraph * cgraph, int i, int cc) {
    if (!hc_mix_is_k80(cc) || i + 3 > cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * sig = n[0], * mul = n[1], * rsh = n[2];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL
        || rsh->op != GGML_OP_RESHAPE || mul->src[1] != sig || rsh->src[0] != mul) {
        return 0;
    }
    const ggml_tensor * gate = sig->src[0], * xn = mul->src[0];
    if (!hc_mix_f32_2d(gate) || !hc_mix_f32_2d(xn) || !hc_mix_f32_2d(sig) || !hc_mix_f32_2d(mul)
        || !ggml_are_same_shape(gate, xn) || !ggml_are_same_shape(sig, xn) || !ggml_are_same_shape(mul, xn)) {
        return 0;
    }
    const int64_t w = rsh->ne[0], hc = rsh->ne[1], tokens = rsh->ne[2];
    if (hc < 2 || hc > 8 || rsh->ne[3] != 1 || w*hc != xn->ne[0] || tokens != xn->ne[1]) {
        return 0;
    }
    const int count = 3 + (int) hc + (int) (hc - 1) + 1;
    if (i + count > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * const * views = n + 3, * const * adds = n + 3 + hc;
    for (int s = 0; s < hc; ++s) {
        if (!hc_mix_row_view(views[s], rsh, mul, s*w, w, tokens, rsh->nb[2]) || hc_mix_uses(cgraph, views[s]) != 1) {
            return 0;
        }
    }
    const ggml_tensor * prev = views[0];
    for (int s = 1; s < hc; ++s) {
        const ggml_tensor * add = adds[s - 1];
        if (add->op != GGML_OP_ADD || add->src[0] != prev || add->src[1] != views[s] || !hc_mix_f32_2d(add)
            || add->ne[0] != w || add->ne[1] != tokens || hc_mix_uses(cgraph, add) != 1) {
            return 0;
        }
        prev = add;
    }
    const ggml_tensor * scl = n[count - 1];
    if (scl->op != GGML_OP_SCALE || scl->src[0] != prev || !hc_mix_f32_2d(scl) || !ggml_are_same_shape(scl, prev)) {
        return 0;
    }
    if (hc_mix_uses(cgraph, sig) != 1 || hc_mix_uses(cgraph, mul) != 1 || hc_mix_uses(cgraph, rsh) != hc) {
        return 0;
    }
    // xn and gate were last read by skipped nodes, so the allocator may have given their memory to the scale's output
    for (const ggml_tensor * src : { xn, gate }) {
        if (hc_mix_overlap(scl, src) && !(tokens == 1 && scl->data == src->data)) {
            return 0;
        }
    }
    return count;
}

void ggml_cuda_op_hc_gate_mean_k80(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int n_nodes) {
    const ggml_tensor * sig = cgraph->nodes[i], * mul = cgraph->nodes[i + 1], * rsh = cgraph->nodes[i + 2];
    ggml_tensor * scl = cgraph->nodes[i + n_nodes - 1];
    float scale, bias;
    memcpy(&scale, (const float *) scl->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) scl->op_params + 1, sizeof(float));
    const int64_t total = ggml_nelements(scl);
    hc_gate_mean_k80<<<(total + 255)/256, 256, 0, ctx.stream()>>>(
        (const float *) mul->src[0]->data, (const float *) sig->src[0]->data, (float *) scl->data,
        (int) rsh->ne[0], (int) rsh->ne[1], total, scale, bias);
    CUDA_CHECK(cudaGetLastError());
}
