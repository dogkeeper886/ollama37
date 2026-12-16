#include "mmid-k80.cuh"
#include "mmvq-k80.cuh"

// A block computes MMID_K80_ROWS output rows for up to S (token, expert slot) pairs routed to one expert, S
// being 16 or 32 (#609). Each step decodes one 32-value slice of its rows into shared memory and reuses
// it for every slot; each warp then multiplies a 32-row x S-slot tile, 4 x S/4 outputs per thread.
#define MMID_K80_ROWS    128
#define MMID_K80_SLICE   32
#define MMID_K80_THREADS 128
#define MMID_K80_PLAN_THREADS 256

struct mmid_k80_tile { int expert, first, n; };

static __global__ void mmid_k80_count(const char * __restrict__ ids, const int64_t ids_nb0, const int64_t ids_nb1,
        const int n_used, const int n_tokens, int * __restrict__ counts) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_used*n_tokens) {
        return;
    }
    const int t = i / n_used, k = i % n_used;
    atomicAdd(&counts[*(const int32_t *) (ids + t*ids_nb1 + k*ids_nb0)], 1);
}

// One block: each expert's first slot and tiles, in expert order.
static __global__ void mmid_k80_plan(const int * __restrict__ counts, const int n_experts, const int tile_slots,
        int * __restrict__ cursor, mmid_k80_tile * __restrict__ tiles, int * __restrict__ n_tiles) {
    __shared__ int first_slot;
    __shared__ int first_tile;
    if (threadIdx.x == 0) {
        first_slot = 0;
        first_tile = 0;
    }
    __syncthreads();
    for (int e0 = 0; e0 < n_experts; e0 += MMID_K80_PLAN_THREADS) {
        const int e = e0 + threadIdx.x;
        const int c = e < n_experts ? counts[e] : 0;
        // serial scan by thread 0: n_experts is small (≤ a few hundred)
        __shared__ int slot_off[MMID_K80_PLAN_THREADS];
        __shared__ int tile_off[MMID_K80_PLAN_THREADS];
        if (threadIdx.x == 0) {
            int s = first_slot, t = first_tile;
            for (int j = 0; j < MMID_K80_PLAN_THREADS && e0 + j < n_experts; ++j) {
                const int cj = counts[e0 + j];
                slot_off[j] = s;
                tile_off[j] = t;
                s += cj;
                t += (cj + tile_slots - 1) / tile_slots;
            }
            first_slot = s;
            first_tile = t;
        }
        __syncthreads();
        if (e < n_experts) {
            cursor[e] = slot_off[threadIdx.x];
            for (int i = 0; i*tile_slots < c; ++i) {
                tiles[tile_off[threadIdx.x] + i] = { e, slot_off[threadIdx.x] + i*tile_slots, min(tile_slots, c - i*tile_slots) };
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *n_tiles = first_tile;
    }
}

static __global__ void mmid_k80_scatter(const char * __restrict__ ids, const int64_t ids_nb0, const int64_t ids_nb1,
        const int n_used, const int n_tokens, int * __restrict__ cursor, int * __restrict__ slots) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_used*n_tokens) {
        return;
    }
    const int t = i / n_used, k = i % n_used;
    const int e = *(const int32_t *) (ids + t*ids_nb1 + k*ids_nb0);
    slots[atomicAdd(&cursor[e], 1)] = i; // i = t*n_used + k
}

static __device__ __forceinline__ float mmid_k80_magic(const uint32_t bits) {
    return __int_as_float(0x4B000000u | bits) - 8388608.0f; // exact for bits < 2^23, no int->float conversion
}

// The raw bits of one 32-value slice of one row, loaded a slice ahead of their decode to hide load latency.
template <ggml_type type> struct mmid_k80_raw;

template <> struct mmid_k80_raw<GGML_TYPE_Q4_K> {
    uint32_t q[8];   // 32 bytes of quants; the slice is the low or high nibbles
    half2    dm;
    uint8_t  sc, m;  // the slice's 6-bit scale and min
    int      shift;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q4_K * b = (const block_q4_K *) row + j/8;
        const int sb = j % 8;
        const uint8_t * s = b->scales;
        if (sb < 4) {
            sc = s[sb] & 63;
            m  = s[sb + 4] & 63;
        } else {
            sc = (s[sb + 4] & 0xF) | ((s[sb - 4] >> 6) << 4);
            m  = (s[sb + 4] >>  4) | ((s[sb]     >> 6) << 4);
        }
        dm = b->dm;
        const uint32_t * qs = (const uint32_t *) (b->qs + (sb/2)*32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = qs[i];
        }
        shift = (sb % 2)*4;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float2 f = __half22float2(dm);
        const float d = f.x*sc, mn = f.y*m;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = (q[i] >> shift) & 0x0F0F0F0Fu;
            w[4*i + 0] = fmaf(d, mmid_k80_magic( v        & 0xFF), -mn);
            w[4*i + 1] = fmaf(d, mmid_k80_magic((v >>  8) & 0xFF), -mn);
            w[4*i + 2] = fmaf(d, mmid_k80_magic((v >> 16) & 0xFF), -mn);
            w[4*i + 3] = fmaf(d, mmid_k80_magic( v >> 24),         -mn);
        }
    }
};

template <> struct mmid_k80_raw<GGML_TYPE_Q6_K> {
    uint16_t ql[16], qh[16]; // 32 bytes each; block_q6_K is 2-byte aligned
    half     d;
    int8_t   sc0, sc1;       // scales of the slice's two 16-value halves
    int      lshift, hshift;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q6_K * b = (const block_q6_K *) row + j/8;
        const int sb = j % 8, n = sb / 4, qq = sb % 4;
        const uint16_t * l = (const uint16_t *) (b->ql + n*64 + (qq % 2)*32);
        const uint16_t * h = (const uint16_t *) (b->qh + n*32);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            ql[i] = l[i];
            qh[i] = h[i];
        }
        d   = b->d;
        sc0 = b->scales[n*8 + 2*qq];
        sc1 = b->scales[n*8 + 2*qq + 1];
        lshift = (qq / 2)*4;
        hshift = 2*qq;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
        const float d0 = df*sc0, d1 = df*sc1;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const uint32_t lo = (ql[i/2] >> (8*(i % 2))) & 0xFF;
            const uint32_t hi = (qh[i/2] >> (8*(i % 2))) & 0xFF;
            const uint32_t v  = ((lo >> lshift) & 0xF) | (((hi >> hshift) & 3) << 4);
            w[i] = (i < 16 ? d0 : d1) * (mmid_k80_magic(v) - 32.0f);
        }
    }
};

// q5_1: one 32-value slice is one block; value i takes nibble i%16 of qs and bit i of qh (#609).
template <> struct mmid_k80_raw<GGML_TYPE_Q5_1> {
    uint32_t qs[4], qh;
    half2    dm;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q5_1 * b = (const block_q5_1 *) row + j;
        const uint32_t * q = (const uint32_t *) b->qs;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qs[i] = q[i];
        }
        qh = *(const uint32_t *) b->qh;
        dm = b->dm;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float2 f = __half22float2(dm);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t q  = (qs[i/4] >> (8*(i % 4))) & 0xFF;
            const uint32_t lo = (q & 0xF)  | (((qh >> i)        & 1) << 4);
            const uint32_t hi = (q >> 4)   | (((qh >> (i + 16)) & 1) << 4);
            w[i]      = fmaf(f.x, mmid_k80_magic(lo), f.y);
            w[i + 16] = fmaf(f.x, mmid_k80_magic(hi), f.y);
        }
    }
};

// q8_0: one 32-value slice is one block of signed bytes; block_q8_0 is 2-byte aligned (#609).
template <> struct mmid_k80_raw<GGML_TYPE_Q8_0> {
    uint16_t qs[16];
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q8_0 * b = (const block_q8_0 *) row + j;
        const uint16_t * q = (const uint16_t *) b->qs;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qs[i] = q[i];
        }
        d = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const uint32_t v = ((qs[i/2] >> (8*(i % 2))) & 0xFF) ^ 0x80; // int8 + 128
            w[i] = df*(mmid_k80_magic(v) - 128.0f);
        }
    }
};

// IQ4_NL: one 32-value slice is one block; byte i of qs indexes value i in its low nibble and value 16 + i in
// its high nibble. block_iq4_nl is 18 bytes, so its qs is only 2-byte aligned.
template <> struct mmid_k80_raw<GGML_TYPE_IQ4_NL> {
    uint16_t qs[8];
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq4_nl * b = (const block_iq4_nl *) row + j;
        const uint16_t * q = (const uint16_t *) b->qs;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs[i] = q[i];
        }
        d = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = k80_iq4nl_lookup4(qs[i]); // values 2i, 16+2i, 2i+1, 16+2i+1, each + 128
            w[2*i]          = df*(mmid_k80_magic( v        & 0xFF) - 128.0f);
            w[2*i + 16]     = df*(mmid_k80_magic((v >>  8) & 0xFF) - 128.0f);
            w[2*i + 1]      = df*(mmid_k80_magic((v >> 16) & 0xFF) - 128.0f);
            w[2*i + 16 + 1] = df*(mmid_k80_magic( v >> 24)         - 128.0f);
        }
    }
};

// MXFP4: one 32-value slice is one 17-byte block (1 byte e8m0 scale + 16 bytes of 4-bit E2M1 nibbles).
// Byte b of qs holds value b in its low nibble and value 16 + b in its high nibble; decoded via Kepler's
// __byte_perm trick from mmvq-k80.cu (code gives kvalues_mxfp4[nibble] + 48.0f).
template <> struct mmid_k80_raw<GGML_TYPE_MXFP4> {
    uint32_t q[4];
    uint8_t  e;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const uint8_t * bp = (const uint8_t *) row + (size_t) j * sizeof(block_mxfp4);
        e = __ldg(bp);
        const uintptr_t  qs = (uintptr_t) bp + offsetof(block_mxfp4, qs);
        const uint32_t * wp = (const uint32_t *) (qs & ~(uintptr_t) 3);
        const int        sh = ((int) qs & 3) * 8;
        uint32_t w[5];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = __ldg(wp + i);
        }
        w[4] = __ldg(wp + (sh ? 4 : 3));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = __funnelshift_r(w[i], w[i + 1], sh);
        }
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float d    = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
        const float bias = -48.0f * d;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t qh   = q[i] >> (16 * h);
                const uint32_t m    = __byte_perm(0x4C484440u, 0x70605850u, qh);
                const uint32_t neg  = __byte_perm(0x00000000u, 0x7F7F7F7Fu, qh >> 1);
                const uint32_t code = (m ^ neg) + (neg & 0x01010101u);
                const int base = 4 * i + 2 * h;
                w[base + 0]      = fmaf(d, __int_as_float(__byte_perm(code, 0x42000000u, 0x7044)), bias);
                w[base + 16]     = fmaf(d, __int_as_float(__byte_perm(code, 0x42000000u, 0x7144)), bias);
                w[base + 1]      = fmaf(d, __int_as_float(__byte_perm(code, 0x42000000u, 0x7244)), bias);
                w[base + 16 + 1] = fmaf(d, __int_as_float(__byte_perm(code, 0x42000000u, 0x7344)), bias);
            }
        }
    }
};

// One tile of up to S slots, computing 4*SJ of them: a tile with few slots skips the FMAs of the empty ones (#628).
template <ggml_type type, int S, int SJ>
static __device__ __forceinline__ void mmid_k80_tile_gemm(
        float (&ws)[MMID_K80_SLICE][MMID_K80_ROWS], float (&xs)[MMID_K80_SLICE][S],
        const mmid_k80_tile tile, const char * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int * __restrict__ slots, const int M, const int K, const int64_t row_nb, const int64_t expert_nb, const int n_used,
        const int ne11, const int64_t y_nb1, const int64_t y_nb2, const int64_t dst_nb1, const int64_t dst_nb2) {
    constexpr int P = S/16; // slots each thread loads, 4 values each
    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x*MMID_K80_ROWS;

    // decode: thread -> one row's whole slice (clamped for partial tail blocks); load: thread -> P slots, 4 values each
    const char * wrow = x + tile.expert*expert_nb + min(row0 + tid, M - 1)*row_nb;
    const int ls = tid / 8, lk = (tid % 8)*4;
    const float * yrow[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        yrow[p] = nullptr;
        if (ls + 16*p < tile.n) {
            const int s = slots[tile.first + ls + 16*p];
            yrow[p] = y + (s / n_used)*y_nb2 + ((s % n_used) % ne11)*y_nb1;
        }
    }
    // compute: each warp a 32-row x 4*SJ-slot tile, each thread 4 rows x SJ slots
    const int lane = tid % WARP_SIZE;
    const int cr = (tid / WARP_SIZE)*32 + (lane % 8)*4, cs = (lane / 8)*SJ;
    float acc[4][SJ] = {};

    mmid_k80_raw<type> raw;
    raw.load(wrow, 0);
    float4 xv[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        xv[p] = yrow[p] ? *(const float4 *) (yrow[p] + lk) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int kb = 0; kb < K; kb += MMID_K80_SLICE) {
        float w[MMID_K80_SLICE];
        raw.decode(w);
#pragma unroll
        for (int i = 0; i < MMID_K80_SLICE; ++i) {
            ws[i][tid] = w[i];
        }
#pragma unroll
        for (int p = 0; p < P; ++p) {
            xs[lk + 0][ls + 16*p] = xv[p].x;
            xs[lk + 1][ls + 16*p] = xv[p].y;
            xs[lk + 2][ls + 16*p] = xv[p].z;
            xs[lk + 3][ls + 16*p] = xv[p].w;
        }
        __syncthreads();
        if (kb + MMID_K80_SLICE < K) { // the next slice's loads overlap this slice's FMAs
            raw.load(wrow, kb/MMID_K80_SLICE + 1);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                xv[p] = yrow[p] ? *(const float4 *) (yrow[p] + kb + MMID_K80_SLICE + lk) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int k = 0; k < MMID_K80_SLICE; ++k) {
            const float4 a = *(const float4 *) &ws[k][cr];
            const float av[4] = {a.x, a.y, a.z, a.w};
            float cv[SJ];
#pragma unroll
            for (int j = 0; j < SJ; j += 4) {
                const float4 c = *(const float4 *) &xs[k][cs + j];
                cv[j] = c.x; cv[j + 1] = c.y; cv[j + 2] = c.z; cv[j + 3] = c.w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < SJ; ++j) {
                    acc[i][j] = fmaf(av[i], cv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    if (row0 + cr < M) {
#pragma unroll
        for (int j = 0; j < SJ; ++j) {
            if (cs + j < tile.n) {
                const int s = slots[tile.first + cs + j];
                float * d = dst + (s / n_used)*dst_nb2 + (s % n_used)*dst_nb1 + row0 + cr;
                *(float4 *) d = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
            }
        }
    }
}

template <ggml_type type, int S>
static __global__ void __launch_bounds__(MMID_K80_THREADS) mmid_k80_gemm(
        const char * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int * __restrict__ slots, const mmid_k80_tile * __restrict__ tiles, const int * __restrict__ n_tiles,
        const int M, const int K, const int64_t row_nb, const int64_t expert_nb, const int n_used, const int ne11,
        const int64_t y_nb1, const int64_t y_nb2, const int64_t dst_nb1, const int64_t dst_nb2) {
    static_assert(S == 16 || S == 32, "a tile holds 16 or 32 slots");
    if ((int) blockIdx.y >= *n_tiles) {
        return;
    }
    const mmid_k80_tile tile = tiles[blockIdx.y];
    __shared__ float ws[MMID_K80_SLICE][MMID_K80_ROWS];
    __shared__ float xs[MMID_K80_SLICE][S];
#define MMID_K80_TILE_GEMM(SJ) mmid_k80_tile_gemm<type, S, SJ>(ws, xs, tile, x, y, dst, slots, M, K, row_nb, expert_nb, n_used, ne11, \
        y_nb1, y_nb2, dst_nb1, dst_nb2)
    if (tile.n <= 8) {
        MMID_K80_TILE_GEMM(2);
    } else if (S == 16 || tile.n <= 16) {
        MMID_K80_TILE_GEMM(4);
    } else {
        MMID_K80_TILE_GEMM(S/4);
    }
#undef MMID_K80_TILE_GEMM
}

// The fewest tokens at which this path beats ggml's per-expert mat-vecs, per weight type; 0 for a type it
// does not decode.
static int mmid_k80_min_tokens(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:   return 64;
        case GGML_TYPE_Q6_K:   return 128;
        case GGML_TYPE_Q5_1:   return 64;
        case GGML_TYPE_Q8_0:   return 64;
        case GGML_TYPE_IQ4_NL: return 64;
        case GGML_TYPE_MXFP4:  return 64;
        default:               return 0;
    }
}

// The alignment the rows need: q4_K and q5_1 read quants as uint32, q8_0 and IQ4_NL as uint16, MXFP4 uses aligned word loads.
static int mmid_k80_align(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_1 ? 4 : type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL ? 2 : 1;
}

bool ggml_cuda_should_use_mmid_k80(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc) {
    const int min_tokens = mmid_k80_min_tokens(src0->type);
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500 // Kepler
        && min_tokens > 0 && dst->ne[2] >= min_tokens
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32
        && src0->ne[3] == 1 && src1->ne[3] == 1
        && src0->ne[0] % ggml_blck_size(src0->type) == 0 && src0->ne[0] % MMID_K80_SLICE == 0
        && src0->ne[1] % 4 == 0
        && (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0])
        && ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && (uintptr_t) dst->data % 16 == 0 // dst is written as float4
        && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && (uintptr_t) src1->data % 16 == 0
        && src0->nb[1] % mmid_k80_align(src0->type) == 0 && (uintptr_t) src0->data % mmid_k80_align(src0->type) == 0;
}

// Slots per tile: 32 once an expert averages 24 tokens, else 16. 64 measured slower at every batch: its 181+
// registers cut the blocks per SM. GGML_K80_MMID_SLOTS=16|32 overrides the choice for measurements.
static int mmid_k80_tile_slots(const int n_slots, const int n_experts) {
    static const int forced = [] {
        const char * v = getenv("GGML_K80_MMID_SLOTS");
        const int s = v ? atoi(v) : 0;
        return s == 16 || s == 32 ? s : 0;
    }();
    if (forced) {
        return forced;
    }
    return n_slots / n_experts >= 24 ? 32 : 16;
}

void ggml_cuda_mul_mat_id_k80(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    const int n_experts = src0->ne[2];
    const int n_used    = ids->ne[0];
    const int n_tokens  = ids->ne[1];
    const int n_slots   = n_used*n_tokens;
    const int S         = mmid_k80_tile_slots(n_slots, n_experts);
    const int max_tiles = (n_slots + S - 1)/S + n_experts;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int> counts(ctx.pool(), 2*n_experts + 1 + n_slots);
    ggml_cuda_pool_alloc<mmid_k80_tile> tiles(ctx.pool(), max_tiles);
    int * cursor  = counts.get() + n_experts;
    int * n_tiles = cursor + n_experts;
    int * slots   = n_tiles + 1;

    CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, n_experts*sizeof(int), stream));
    const int nb = (n_slots + 255)/256;
    mmid_k80_count<<<nb, 256, 0, stream>>>((const char *) ids->data, ids->nb[0], ids->nb[1], n_used, n_tokens, counts.get());
    mmid_k80_plan<<<1, MMID_K80_PLAN_THREADS, 0, stream>>>(counts.get(), n_experts, S, cursor, tiles.get(), n_tiles);
    mmid_k80_scatter<<<nb, 256, 0, stream>>>((const char *) ids->data, ids->nb[0], ids->nb[1], n_used, n_tokens, cursor, slots);

    const dim3 grid((src0->ne[1] + MMID_K80_ROWS - 1)/MMID_K80_ROWS, max_tiles);
    const int64_t fs = sizeof(float);
#define MMID_K80_GEMM(T, S) mmid_k80_gemm<T, S><<<grid, MMID_K80_THREADS, 0, stream>>>((const char *) src0->data, \
        (const float *) src1->data, (float *) dst->data, slots, tiles.get(), n_tiles, (int) src0->ne[1], src0->ne[0], src0->nb[1], src0->nb[2], \
        n_used, src1->ne[1], src1->nb[1]/fs, src1->nb[2]/fs, dst->nb[1]/fs, dst->nb[2]/fs)
#define MMID_K80_GEMM_S(T) if (S == 32) { MMID_K80_GEMM(T, 32); } else { MMID_K80_GEMM(T, 16); }
    switch (src0->type) {
        case GGML_TYPE_Q4_K:   MMID_K80_GEMM_S(GGML_TYPE_Q4_K);   break;
        case GGML_TYPE_Q6_K:   MMID_K80_GEMM_S(GGML_TYPE_Q6_K);   break;
        case GGML_TYPE_Q5_1:   MMID_K80_GEMM_S(GGML_TYPE_Q5_1);   break;
        case GGML_TYPE_Q8_0:   MMID_K80_GEMM_S(GGML_TYPE_Q8_0);   break;
        case GGML_TYPE_IQ4_NL: MMID_K80_GEMM_S(GGML_TYPE_IQ4_NL); break;
        case GGML_TYPE_MXFP4:  MMID_K80_GEMM_S(GGML_TYPE_MXFP4);  break;
        default: GGML_ABORT("mmid_k80: unsupported type %s", ggml_type_name(src0->type));
    }
#undef MMID_K80_GEMM_S
#undef MMID_K80_GEMM
    CUDA_CHECK(cudaGetLastError());
}
