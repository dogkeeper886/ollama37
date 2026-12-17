#include "mmvq-k80.cuh"

static constexpr int MMVQ_K80_ROWS  = 4; // rows per warp: the warp loads src1 once for all of them
static constexpr int MMVQ_K80_WARPS = 4;

// Expert routing for MUL_MAT_ID (#572): block y is slot c; it reads expert ids[c] of src0, prepared input
// c % ny, and writes dst block c. A plain mat-vec passes ids = nullptr and a single slot.
struct mmvq_k80_channels {
    const int32_t * ids;
    size_t  x_stride;   // bytes between src0 experts
    int     ny;         // prepared inputs; 1 when every slot shares one
    int64_t y_stride;   // floats between prepared inputs
    int64_t dst_stride; // floats between dst slots
};

// ys[i] = y[i]. ysum16[g] = sum of y over the 16 values of group g, for MXFP4's bias; skipped when
// ysum16 is null.
// Block y prepares input c: y + c*y_stride into ys + c*k (and ysum16 + c*k/16).
static __global__ void mmvq_k80_prep(const float * __restrict__ y, const int64_t y_stride, float * __restrict__ ys,
        float * __restrict__ ysum16, const int k) {
    const int c = blockIdx.y;
    y  += c*y_stride;
    ys += (int64_t) c*k;
    if (ysum16) {
        ysum16 += (int64_t) c*(k/16);
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < k ? y[i] : 0.0f;
    if (i < k) {
        ys[i] = v;
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFF, v, o, 16);
    }
    if (ysum16 && (i & 15) == 0 && i < k) {
        ysum16[i >> 4] = v;
    }
}

// An integer below 2^23 placed in the mantissa of 2^23, minus 2^23: exact, with no int-to-float conversion.
static __device__ __forceinline__ float mmvq_k80_magic(const uint32_t bits) {
    return __int_as_float(0x4B000000u | bits) - 8388608.0f;
}

// Byte k of q placed in the mantissa of 2^23 by one PRMT (bytes: q.k, 0, 0, 0x4B), as a float: 2^23 + byte (#584).
// It replaces a mask and an OR per value.
template <int k>
static __device__ __forceinline__ float mmvq_k80_byte(const uint32_t q) {
    return __int_as_float(__byte_perm(q, 0x4B000000u, 0x7440 + k));
}

// The sum of 16 inputs, added in the order mmvq_k80_prep's shuffles add them, so the result is the same (#628).
static __device__ __forceinline__ float mmvq_k80_sum16(const float4 v[4]) {
    // value i is component i%4 of v[i/4]; the shuffles first add values i and i+8, then i and i+4, i+2, i+1
    const float b0 = (v[0].x + v[2].x) + (v[1].x + v[3].x);
    const float b1 = (v[0].y + v[2].y) + (v[1].y + v[3].y);
    const float b2 = (v[0].z + v[2].z) + (v[1].z + v[3].z);
    const float b3 = (v[0].w + v[2].w) + (v[1].w + v[3].w);
    return (b0 + b2) + (b1 + b3);
}

// One warp computes MMVQ_K80_ROWS rows. Lane t reads 16 qs bytes of block (b0 + t/8): chunk j = (t%8)/2,
// offset l = 16*(t%2). Low nibbles are values 64j+l.., sub-block 2j; high nibbles are 64j+32+l.., sub-block 2j+1.
static __global__ void __launch_bounds__(WARP_SIZE*MMVQ_K80_WARPS) mmvq_k80_q4_K(
        const char * __restrict__ x, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_k80_channels ch) {
    const int c = blockIdx.y;
    x      += (size_t) (ch.ids ? ch.ids[c] : 0) * ch.x_stride;
    ys     += (c % ch.ny) * ch.y_stride;
    dst    += c * ch.dst_stride;
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*MMVQ_K80_WARPS + threadIdx.y) * MMVQ_K80_ROWS;
    if (row0 >= nrows) {
        return;
    }
    const int nb   = ncols / QK_K;
    const int bo   = lane >> 3;
    const int j    = (lane & 7) >> 1;
    const int l    = (lane & 1) * 16;
    const int qoff = offsetof(block_q4_K, qs) + 32*j + l;
    const bool upper = j >= 2;    // sub-blocks 4..7 split their 6-bit scale and min across bytes
    const int  sh    = 16*(j & 1); // after the shift, byte 0 is sub-block 2j and byte 1 is 2j+1

    float acc[MMVQ_K80_ROWS] = {0.0f};

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b = b0 + bo;
        if (b >= nb) {
            break;
        }
        const int e = b*QK_K + 64*j + l;
        float4 yl[4], yh[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            yl[w] = __ldg((const float4 *) (ys + e) + w);
            yh[w] = __ldg((const float4 *) (ys + e + 32) + w);
        }
        const float sl = mmvq_k80_sum16(yl);
        const float sh_sum = mmvq_k80_sum16(yh);

        uint4 hd[MMVQ_K80_ROWS], qv[MMVQ_K80_ROWS];
#pragma unroll
        for (int r = 0; r < MMVQ_K80_ROWS; ++r) {
            const char * bp = x + (size_t) min(row0 + r, nrows - 1)*row_bytes + (size_t) b*sizeof(block_q4_K);
            hd[r] = __ldg((const uint4 *) bp);
            qv[r] = __ldg((const uint4 *) (bp + qoff));
        }

#pragma unroll
        for (int r = 0; r < MMVQ_K80_ROWS; ++r) {
            const float d    = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF)));
            const float dmin = __half2float(__ushort_as_half((unsigned short) (hd[r].x >> 16)));
            const uint32_t a = hd[r].y >> sh, m = hd[r].z >> sh, c = hd[r].w >> sh;
            const uint32_t scw = upper ? (c & 0x0F0Fu) | ((a >> 2) & 0x3030u) : a & 0x3F3Fu;
            const uint32_t mw  = upper ? ((c >> 4) & 0x0F0Fu) | ((m >> 2) & 0x3030u) : m & 0x3F3Fu;

            const uint32_t q[4] = {qv[r].x, qv[r].y, qv[r].z, qv[r].w};
            float al = 0.0f, ah = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t lo = q[w] & 0x0F0F0F0Fu, hi = (q[w] >> 4) & 0x0F0F0F0Fu;
                al = fmaf(mmvq_k80_byte<0>(lo) - 8388608.0f, yl[w].x, al);
                al = fmaf(mmvq_k80_byte<1>(lo) - 8388608.0f, yl[w].y, al);
                al = fmaf(mmvq_k80_byte<2>(lo) - 8388608.0f, yl[w].z, al);
                al = fmaf(mmvq_k80_byte<3>(lo) - 8388608.0f, yl[w].w, al);
                ah = fmaf(mmvq_k80_byte<0>(hi) - 8388608.0f, yh[w].x, ah);
                ah = fmaf(mmvq_k80_byte<1>(hi) - 8388608.0f, yh[w].y, ah);
                ah = fmaf(mmvq_k80_byte<2>(hi) - 8388608.0f, yh[w].z, ah);
                ah = fmaf(mmvq_k80_byte<3>(hi) - 8388608.0f, yh[w].w, ah);
            }
            const float dot  = mmvq_k80_magic(scw & 0xFFu)*al + mmvq_k80_magic(scw >> 8)*ah;
            const float mins = mmvq_k80_magic(mw  & 0xFFu)*sl + mmvq_k80_magic(mw  >> 8)*sh_sum;
            acc[r] += d*dot - dmin*mins;
        }
    }

#pragma unroll
    for (int r = 0; r < MMVQ_K80_ROWS; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = v;
        }
    }
}

static constexpr int MMVQ_K80_Q6_K_ROWS = 2; // q6_K is arithmetic-bound here; 2 rows keeps registers low (#567)

// 4 bytes from a 2-byte-aligned address: a q6_K block is 210 bytes, so every other block is only 2-byte aligned.
static __device__ __forceinline__ uint32_t mmvq_k80_ld4(const char * p) {
    const uint16_t * q = (const uint16_t *) p;
    return (uint32_t) __ldg(q) | ((uint32_t) __ldg(q + 1) << 16);
}

// One warp computes MMVQ_K80_Q6_K_ROWS rows, 2 blocks per step. Lane t decodes, in block (b0 + t/16) and
// half h = (t/8)%2, the values h*128 + g*32 + l0 + k for g, k in 0..3 with l0 = 4*(t%8): their low 4 bits
// come from ql and their high 2 bits from qh, rebuilt as the four bytes of q[g]. The "- 32" of each value
// folds into its byte's decode constant.
static __global__ void __launch_bounds__(WARP_SIZE*MMVQ_K80_WARPS) mmvq_k80_q6_K(
        const char * __restrict__ x, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_k80_channels ch) {
    const int c = blockIdx.y;
    x   += (size_t) (ch.ids ? ch.ids[c] : 0) * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*MMVQ_K80_WARPS + threadIdx.y) * MMVQ_K80_Q6_K_ROWS;
    if (row0 >= nrows) {
        return;
    }
    const int nb = ncols / QK_K;
    const int bo = lane >> 4;
    const int h  = (lane >> 3) & 1;
    const int l0 = 4 * (lane & 7);
    const int is = l0 >> 4;
    const int ql_off = offsetof(block_q6_K, ql) + 64*h + l0;
    const int qh_off = offsetof(block_q6_K, qh) + 32*h + l0;
    const int sc_off = offsetof(block_q6_K, scales) + 8*h + is;

    float acc[MMVQ_K80_Q6_K_ROWS] = {0.0f};

    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int b = b0 + bo;
        if (b >= nb) {
            break;
        }
        float4 yv[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            yv[g] = __ldg((const float4 *) (ys + b*QK_K + 128*h + 32*g + l0));
        }

#pragma unroll
        for (int r = 0; r < MMVQ_K80_Q6_K_ROWS; ++r) {
            const char * bp = x + (size_t) min(row0 + r, nrows - 1)*row_bytes + (size_t) b*sizeof(block_q6_K);
            const uint32_t qa = mmvq_k80_ld4(bp + ql_off);
            const uint32_t qb = mmvq_k80_ld4(bp + ql_off + 32);
            const uint32_t qh = mmvq_k80_ld4(bp + qh_off);
            const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) (bp + offsetof(block_q6_K, d)))));
            const uint32_t q[4] = {
                ( qa       & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4),
                ( qb       & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2),
                ((qa >> 4) & 0x0F0F0F0Fu) |  (qh & 0x30303030u),
                ((qb >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)};
            float s = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                // (2^23 + v) - (2^23 + 32) = v - 32, exact
                float dot = (mmvq_k80_byte<0>(q[g]) - (8388608.0f + 32.0f))*yv[g].x;
                dot = fmaf(mmvq_k80_byte<1>(q[g]) - (8388608.0f + 32.0f), yv[g].y, dot);
                dot = fmaf(mmvq_k80_byte<2>(q[g]) - (8388608.0f + 32.0f), yv[g].z, dot);
                dot = fmaf(mmvq_k80_byte<3>(q[g]) - (8388608.0f + 32.0f), yv[g].w, dot);
                // int8 scale: flip the sign bit, decode as unsigned, subtract the bias
                const float sc = mmvq_k80_magic((uint32_t) (uint8_t) __ldg(bp + sc_off + 2*g) ^ 0x80u) - 128.0f;
                s = fmaf(sc, dot, s);
            }
            acc[r] = fmaf(d, s, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < MMVQ_K80_Q6_K_ROWS; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = v;
        }
    }
}

static constexpr int MMVQ_K80_Q8_0_ROWS = 4;

// One warp computes MMVQ_K80_Q8_0_ROWS rows, 16 blocks per step. Lane t decodes values 16h..16h+15 of block
// (b0 + t/2), with h = t%2. A q8_0 block is 34 bytes, so its qs is only 2-byte aligned. The int8 values decode
// as q6_K's scales do: flip the sign bit, decode as unsigned, subtract the bias.
static __global__ void __launch_bounds__(WARP_SIZE*MMVQ_K80_WARPS) mmvq_k80_q8_0(
        const char * __restrict__ x, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_k80_channels ch) {
    const int c = blockIdx.y;
    x   += (size_t) (ch.ids ? ch.ids[c] : 0) * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*MMVQ_K80_WARPS + threadIdx.y) * MMVQ_K80_Q8_0_ROWS;
    if (row0 >= nrows) {
        return;
    }
    const int nb   = ncols / QK8_0;
    const int bo   = lane >> 1;
    const int l    = (lane & 1) * 16;
    const int qoff = offsetof(block_q8_0, qs) + l;

    float acc[MMVQ_K80_Q8_0_ROWS] = {0.0f};

    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bo;
        if (b >= nb) {
            break;
        }
        float4 yv[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            yv[w] = __ldg((const float4 *) (ys + b*QK8_0 + l) + w);
        }

#pragma unroll
        for (int r = 0; r < MMVQ_K80_Q8_0_ROWS; ++r) {
            const char * bp = x + (size_t) min(row0 + r, nrows - 1)*row_bytes + (size_t) b*sizeof(block_q8_0);
            const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) bp)));
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t q = mmvq_k80_ld4(bp + qoff + 4*w) ^ 0x80808080u;
                // (2^23 + v + 128) - (2^23 + 128) = v, exact
                s = fmaf(mmvq_k80_byte<0>(q) - (8388608.0f + 128.0f), yv[w].x, s);
                s = fmaf(mmvq_k80_byte<1>(q) - (8388608.0f + 128.0f), yv[w].y, s);
                s = fmaf(mmvq_k80_byte<2>(q) - (8388608.0f + 128.0f), yv[w].z, s);
                s = fmaf(mmvq_k80_byte<3>(q) - (8388608.0f + 128.0f), yv[w].w, s);
            }
            acc[r] = fmaf(d, s, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < MMVQ_K80_Q8_0_ROWS; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = v;
        }
    }
}

static constexpr int MMVQ_K80_Q5_1_ROWS = 4;

// 4 bits spread to bit 4 of 4 bytes: the 5th bit of 4 q5_1 values, placed above their nibbles.
static __device__ __forceinline__ uint32_t mmvq_k80_q5_1_high(const uint32_t bits) {
    return (bits * 0x02040810u) & 0x10101010u;
}

// One warp computes MMVQ_K80_Q5_1_ROWS rows, 8 blocks per step. Lane t reads qs bytes 4h..4h+3 of block
// (b0 + t/4), with h = t%4: their low nibbles are values 4h.., their high nibbles values 16+4h.., and qh holds
// each value's 5th bit. The block's min multiplies the sum of the lane's 8 inputs, taken once per step.
static __global__ void __launch_bounds__(WARP_SIZE*MMVQ_K80_WARPS) mmvq_k80_q5_1(
        const char * __restrict__ x, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_k80_channels ch) {
    const int c = blockIdx.y;
    x   += (size_t) (ch.ids ? ch.ids[c] : 0) * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*MMVQ_K80_WARPS + threadIdx.y) * MMVQ_K80_Q5_1_ROWS;
    if (row0 >= nrows) {
        return;
    }
    const int nb   = ncols / QK5_1;
    const int bo   = lane >> 2;
    const int l    = (lane & 3) * 4;
    const int qoff = offsetof(block_q5_1, qs) + l;

    float acc[MMVQ_K80_Q5_1_ROWS] = {0.0f};

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + bo;
        if (b >= nb) {
            break;
        }
        const float4 yl = __ldg((const float4 *) (ys + b*QK5_1 + l));
        const float4 yh = __ldg((const float4 *) (ys + b*QK5_1 + QK5_1/2 + l));
        const float ysum = ((yl.x + yl.y) + (yl.z + yl.w)) + ((yh.x + yh.y) + (yh.z + yh.w));

#pragma unroll
        for (int r = 0; r < MMVQ_K80_Q5_1_ROWS; ++r) {
            const char * bp = x + (size_t) min(row0 + r, nrows - 1)*row_bytes + (size_t) b*sizeof(block_q5_1);
            const uint2 hd = __ldg((const uint2 *) bp); // d, m; qh
            const uint32_t q = __ldg((const uint32_t *) (bp + qoff));
            const float d = __half2float(__ushort_as_half((unsigned short) (hd.x & 0xFFFF)));
            const float m = __half2float(__ushort_as_half((unsigned short) (hd.x >> 16)));
            const uint32_t lo = ( q       & 0x0F0F0F0Fu) | mmvq_k80_q5_1_high((hd.y >> l) & 0xFu);
            const uint32_t hi = ((q >> 4) & 0x0F0F0F0Fu) | mmvq_k80_q5_1_high((hd.y >> (QK5_1/2 + l)) & 0xFu);
            float s = (mmvq_k80_byte<0>(lo) - 8388608.0f)*yl.x;
            s = fmaf(mmvq_k80_byte<1>(lo) - 8388608.0f, yl.y, s);
            s = fmaf(mmvq_k80_byte<2>(lo) - 8388608.0f, yl.z, s);
            s = fmaf(mmvq_k80_byte<3>(lo) - 8388608.0f, yl.w, s);
            s = fmaf(mmvq_k80_byte<0>(hi) - 8388608.0f, yh.x, s);
            s = fmaf(mmvq_k80_byte<1>(hi) - 8388608.0f, yh.y, s);
            s = fmaf(mmvq_k80_byte<2>(hi) - 8388608.0f, yh.z, s);
            s = fmaf(mmvq_k80_byte<3>(hi) - 8388608.0f, yh.w, s);
            acc[r] += d*s + m*ysum;
        }
    }

#pragma unroll
    for (int r = 0; r < MMVQ_K80_Q5_1_ROWS; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = v;
        }
    }
}

static constexpr int MMVQ_K80_MXFP4_ROWS = 4;

// 48 + v for the 4 MXFP4 values in the low 16 bits of q, as floats, each times its input, added to s.
// A value's low 3 bits index its magnitude {0, 1, 2, 3, 4, 6, 8, 12} and bit 3 is its sign, so one PRMT, which
// selects bytes by 3-bit indices, looks up 4 magnitudes at once, as m = 64 + 4*magnitude, and a second, on the
// bits one place up, gives 0x7F for each negative value: (m ^ 0x7F) + 1 = 64 - 4*magnitude. That byte placed in
// bits 16..23 of 0x42000000 is the float 48 + v, exactly; the caller starts s at -48 times the sum of the inputs.
static __device__ __forceinline__ float mmvq_k80_mxfp4_dot4(const uint32_t q, const float y0, const float y1,
        const float y2, const float y3, float s) {
    const uint32_t m    = __byte_perm(0x4C484440u, 0x70605850u, q);
    const uint32_t neg  = __byte_perm(0x00000000u, 0x7F7F7F7Fu, q >> 1);
    const uint32_t code = (m ^ neg) + (neg & 0x01010101u);
    s = fmaf(__int_as_float(__byte_perm(code, 0x42000000u, 0x7044)), y0, s);
    s = fmaf(__int_as_float(__byte_perm(code, 0x42000000u, 0x7144)), y1, s);
    s = fmaf(__int_as_float(__byte_perm(code, 0x42000000u, 0x7244)), y2, s);
    s = fmaf(__int_as_float(__byte_perm(code, 0x42000000u, 0x7344)), y3, s);
    return s;
}

// One warp computes MMVQ_K80_MXFP4_ROWS rows, 32 blocks per step, one block per lane. A block is 17 bytes, so
// its 16 qs bytes are read as the 5 whole words that hold them and shifted into place. Byte j of qs holds
// value j in its low nibble and value 16 + j in its high nibble.
static __global__ void __launch_bounds__(WARP_SIZE*MMVQ_K80_WARPS) mmvq_k80_mxfp4(
        const char * __restrict__ x, const float * __restrict__ ys, const float * __restrict__ ysum16,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_k80_channels ch) {
    const int c = blockIdx.y;
    x      += (size_t) (ch.ids ? ch.ids[c] : 0) * ch.x_stride;
    ys     += (c % ch.ny) * ch.y_stride;
    ysum16 += (c % ch.ny) * (ch.y_stride / 16);
    dst    += c * ch.dst_stride;
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*MMVQ_K80_WARPS + threadIdx.y) * MMVQ_K80_MXFP4_ROWS;
    if (row0 >= nrows) {
        return;
    }
    const int nb = ncols / QK_MXFP4;

    float acc[MMVQ_K80_MXFP4_ROWS] = {0.0f};

    for (int b = lane; b < nb; b += WARP_SIZE) {
        float4 yl[4], yh[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            yl[w] = __ldg((const float4 *) (ys + b*QK_MXFP4) + w);
            yh[w] = __ldg((const float4 *) (ys + b*QK_MXFP4 + QK_MXFP4/2) + w);
        }
        const float bias = -48.0f*(__ldg(ysum16 + 2*b) + __ldg(ysum16 + 2*b + 1));

#pragma unroll
        for (int r = 0; r < MMVQ_K80_MXFP4_ROWS; ++r) {
            const uint8_t * bp = (const uint8_t *) x + (size_t) min(row0 + r, nrows - 1)*row_bytes + (size_t) b*sizeof(block_mxfp4);
            const float d = ggml_cuda_e8m0_to_fp32(__ldg(bp)) * 0.5f;
            const uintptr_t   qs = (uintptr_t) bp + offsetof(block_mxfp4, qs);
            const uint32_t *  wp = (const uint32_t *) (qs & ~(uintptr_t) 3);
            const int         sh = ((int) qs & 3) * 8;
            uint32_t w[5];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w[i] = __ldg(wp + i);
            }
            w[4] = __ldg(wp + (sh ? 4 : 3)); // an aligned qs ends with w[3]: do not read past it

            float s = bias;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t q = __funnelshift_r(w[i], w[i + 1], sh);
                s = mmvq_k80_mxfp4_dot4(q,       yl[i].x, yh[i].x, yl[i].y, yh[i].y, s);
                s = mmvq_k80_mxfp4_dot4(q >> 16, yl[i].z, yh[i].z, yl[i].w, yh[i].w, s);
            }
            acc[r] = fmaf(d, s, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < MMVQ_K80_MXFP4_ROWS; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = v;
        }
    }
}

static constexpr int MMVQ_K80_IQ4_NL_ROWS = 8;

// One warp computes MMVQ_K80_IQ4_NL_ROWS rows, 16 blocks per step. Lane t reads qs bytes 8h..8h+7 of block
// (b0 + t/2), with h = t%2: their low nibbles index values 8h.., their high nibbles values 16+8h... A block is
// 18 bytes, so its qs is only 2-byte aligned. The low 16 bits of a qs word index, in order, values j, 16+j,
// j+1 and 16+j+1, which k80_iq4nl_lookup4 looks up at once.
static __global__ void __launch_bounds__(WARP_SIZE*MMVQ_K80_WARPS) mmvq_k80_iq4_nl(
        const char * __restrict__ x, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_k80_channels ch) {
    const int c = blockIdx.y;
    x   += (size_t) (ch.ids ? ch.ids[c] : 0) * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*MMVQ_K80_WARPS + threadIdx.y) * MMVQ_K80_IQ4_NL_ROWS;
    if (row0 >= nrows) {
        return;
    }
    const int nb   = ncols / QK4_NL;
    const int bo   = lane >> 1;
    const int l    = (lane & 1) * 8;
    const int qoff = offsetof(block_iq4_nl, qs) + l;

    float acc[MMVQ_K80_IQ4_NL_ROWS] = {0.0f};

    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bo;
        if (b >= nb) {
            break;
        }
        float4 yl[2], yh[2];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            yl[w] = __ldg((const float4 *) (ys + b*QK4_NL + l) + w);
            yh[w] = __ldg((const float4 *) (ys + b*QK4_NL + QK4_NL/2 + l) + w);
        }

#pragma unroll
        for (int r = 0; r < MMVQ_K80_IQ4_NL_ROWS; ++r) {
            const char * bp = x + (size_t) min(row0 + r, nrows - 1)*row_bytes + (size_t) b*sizeof(block_iq4_nl);
            const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) bp)));
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t q = mmvq_k80_ld4(bp + qoff + 4*w);
                const uint32_t a = k80_iq4nl_lookup4(q), e = k80_iq4nl_lookup4(q >> 16);
                // (2^23 + v + 128) - (2^23 + 128) = v, exact
                s = fmaf(mmvq_k80_byte<0>(a) - (8388608.0f + 128.0f), yl[w].x, s);
                s = fmaf(mmvq_k80_byte<1>(a) - (8388608.0f + 128.0f), yh[w].x, s);
                s = fmaf(mmvq_k80_byte<2>(a) - (8388608.0f + 128.0f), yl[w].y, s);
                s = fmaf(mmvq_k80_byte<3>(a) - (8388608.0f + 128.0f), yh[w].y, s);
                s = fmaf(mmvq_k80_byte<0>(e) - (8388608.0f + 128.0f), yl[w].z, s);
                s = fmaf(mmvq_k80_byte<1>(e) - (8388608.0f + 128.0f), yh[w].z, s);
                s = fmaf(mmvq_k80_byte<2>(e) - (8388608.0f + 128.0f), yl[w].w, s);
                s = fmaf(mmvq_k80_byte<3>(e) - (8388608.0f + 128.0f), yh[w].w, s);
            }
            acc[r] = fmaf(d, s, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < MMVQ_K80_IQ4_NL_ROWS; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = v;
        }
    }
}

static constexpr int MMVQ_K80_Q2_0_ROWS = 8;

// One warp computes MMVQ_K80_Q2_0_ROWS rows, 8 blocks (512 values) per step. Lane t reads 4 qs bytes
// (16 2-bit weights) at quarter j = t%4 of block (b0 + t/4). A block is 18 bytes (2-byte aligned).
static __global__ void __launch_bounds__(WARP_SIZE*MMVQ_K80_WARPS) mmvq_k80_q2_0(
        const char * __restrict__ x, const float * __restrict__ ys,
        float * __restrict__ dst, const int ncols, const int nrows, const size_t row_bytes, const mmvq_k80_channels ch) {
    const int c = blockIdx.y;
    x   += (size_t) (ch.ids ? ch.ids[c] : 0) * ch.x_stride;
    ys  += (c % ch.ny) * ch.y_stride;
    dst += c * ch.dst_stride;
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*MMVQ_K80_WARPS + threadIdx.y) * MMVQ_K80_Q2_0_ROWS;
    if (row0 >= nrows) {
        return;
    }
    const int nb   = ncols / QK2_0;
    const int bo   = lane >> 2;
    const int j    = lane & 3;
    const int qoff = offsetof(block_q2_0, qs) + 4*j;

    float acc[MMVQ_K80_Q2_0_ROWS] = {0.0f};

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + bo;
        if (b >= nb) {
            break;
        }
        float4 yv[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            yv[w] = __ldg((const float4 *) (ys + b*QK2_0 + 16*j) + w);
        }

#pragma unroll
        for (int r = 0; r < MMVQ_K80_Q2_0_ROWS; ++r) {
            const char * bp = x + (size_t) min(row0 + r, nrows - 1)*row_bytes + (size_t) b*sizeof(block_q2_0);
            const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) bp)));
            const uint32_t q  = mmvq_k80_ld4(bp + qoff);
            const uint32_t e0 = __byte_perm(0x03020100u, 0x03020100u, q);
            const uint32_t o0 = __byte_perm(0x03020100u, 0x03020100u, q >> 2);
            const uint32_t e1 = __byte_perm(0x03020100u, 0x03020100u, q >> 16);
            const uint32_t o1 = __byte_perm(0x03020100u, 0x03020100u, q >> 18);
            // (2^23 + code) - (2^23 + 1) = code - 1 in {-1, 0, +1, +2}, exact
            float s = (mmvq_k80_byte<0>(e0) - (8388608.0f + 1.0f)) * yv[0].x;
            s = fmaf(mmvq_k80_byte<0>(o0) - (8388608.0f + 1.0f), yv[0].y, s);
            s = fmaf(mmvq_k80_byte<1>(e0) - (8388608.0f + 1.0f), yv[0].z, s);
            s = fmaf(mmvq_k80_byte<1>(o0) - (8388608.0f + 1.0f), yv[0].w, s);
            s = fmaf(mmvq_k80_byte<2>(e0) - (8388608.0f + 1.0f), yv[1].x, s);
            s = fmaf(mmvq_k80_byte<2>(o0) - (8388608.0f + 1.0f), yv[1].y, s);
            s = fmaf(mmvq_k80_byte<3>(e0) - (8388608.0f + 1.0f), yv[1].z, s);
            s = fmaf(mmvq_k80_byte<3>(o0) - (8388608.0f + 1.0f), yv[1].w, s);
            s = fmaf(mmvq_k80_byte<0>(e1) - (8388608.0f + 1.0f), yv[2].x, s);
            s = fmaf(mmvq_k80_byte<0>(o1) - (8388608.0f + 1.0f), yv[2].y, s);
            s = fmaf(mmvq_k80_byte<1>(e1) - (8388608.0f + 1.0f), yv[2].z, s);
            s = fmaf(mmvq_k80_byte<1>(o1) - (8388608.0f + 1.0f), yv[2].w, s);
            s = fmaf(mmvq_k80_byte<2>(e1) - (8388608.0f + 1.0f), yv[3].x, s);
            s = fmaf(mmvq_k80_byte<2>(o1) - (8388608.0f + 1.0f), yv[3].y, s);
            s = fmaf(mmvq_k80_byte<3>(e1) - (8388608.0f + 1.0f), yv[3].z, s);
            s = fmaf(mmvq_k80_byte<3>(o1) - (8388608.0f + 1.0f), yv[3].w, s);
            acc[r] = fmaf(d, s, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < MMVQ_K80_Q2_0_ROWS; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = v;
        }
    }
}

static bool mmvq_k80_type(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_MXFP4
        || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q2_0;
}

bool ggml_cuda_should_use_mmvq_k80(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500 // Kepler
        && mmvq_k80_type(src0->type)
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && src0->ne[2] == 1 && src0->ne[3] == 1
        && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
        && (src0->type != GGML_TYPE_Q4_K || (uintptr_t) src0->data % 16 == 0) // the q4_K kernel reads src0 as uint4
        && (src0->type != GGML_TYPE_Q5_1 || (uintptr_t) src0->data % 8 == 0);  // and the q5_1 kernel as uint2
}

// Prepares the ny inputs (input c at src1 + c*src1_stride floats) and runs src0's kernel over nslots.
static void mmvq_k80_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const float * src1,
        const int64_t src1_stride, const int nslots, mmvq_k80_channels ch, float * dst) {
    const int ncols = src0->ne[0];
    const int nrows = src0->ne[1];
    cudaStream_t stream = ctx.stream();

    // Every type but MXFP4 reads an input aligned for float4 where it is; q4_K sums its groups itself (#628).
    const bool in_place = src0->type != GGML_TYPE_MXFP4 && (uintptr_t) src1 % 16 == 0 && src1_stride % 4 == 0;
    ggml_cuda_pool_alloc<float> ys(ctx.pool());
    ggml_cuda_pool_alloc<float> ysum16(ctx.pool()); // MXFP4's bias uses it
    const float * y = src1;
    if (in_place) {
        ch.y_stride = src1_stride;
    } else {
        ys.alloc((size_t) ncols*ch.ny);
        if (src0->type == GGML_TYPE_MXFP4) {
            ysum16.alloc((size_t) ncols/16*ch.ny);
        }
        mmvq_k80_prep<<<dim3((ncols + 255)/256, ch.ny), 256, 0, stream>>>(src1, src1_stride, ys.get(), ysum16.get(), ncols);
        ch.y_stride = ncols;
        y = ys.get();
    }

    const dim3 block_dims(WARP_SIZE, MMVQ_K80_WARPS, 1);
    if (src0->type == GGML_TYPE_MXFP4) {
        const int rows_per_block = MMVQ_K80_MXFP4_ROWS*MMVQ_K80_WARPS;
        mmvq_k80_mxfp4<<<dim3((nrows + rows_per_block - 1)/rows_per_block, nslots), block_dims, 0, stream>>>(
            (const char *) src0->data, y, ysum16.get(), dst, ncols, nrows, src0->nb[1], ch);
    } else if (src0->type == GGML_TYPE_Q5_1) {
        const int rows_per_block = MMVQ_K80_Q5_1_ROWS*MMVQ_K80_WARPS;
        mmvq_k80_q5_1<<<dim3((nrows + rows_per_block - 1)/rows_per_block, nslots), block_dims, 0, stream>>>(
            (const char *) src0->data, y, dst, ncols, nrows, src0->nb[1], ch);
    } else if (src0->type == GGML_TYPE_Q8_0) {
        const int rows_per_block = MMVQ_K80_Q8_0_ROWS*MMVQ_K80_WARPS;
        mmvq_k80_q8_0<<<dim3((nrows + rows_per_block - 1)/rows_per_block, nslots), block_dims, 0, stream>>>(
            (const char *) src0->data, y, dst, ncols, nrows, src0->nb[1], ch);
    } else if (src0->type == GGML_TYPE_Q2_0) {
        const int rows_per_block = MMVQ_K80_Q2_0_ROWS*MMVQ_K80_WARPS;
        mmvq_k80_q2_0<<<dim3((nrows + rows_per_block - 1)/rows_per_block, nslots), block_dims, 0, stream>>>(
            (const char *) src0->data, y, dst, ncols, nrows, src0->nb[1], ch);
    } else if (src0->type == GGML_TYPE_IQ4_NL) {
        const int rows_per_block = MMVQ_K80_IQ4_NL_ROWS*MMVQ_K80_WARPS;
        mmvq_k80_iq4_nl<<<dim3((nrows + rows_per_block - 1)/rows_per_block, nslots), block_dims, 0, stream>>>(
            (const char *) src0->data, y, dst, ncols, nrows, src0->nb[1], ch);
    } else if (src0->type == GGML_TYPE_Q6_K) {
        const int rows_per_block = MMVQ_K80_Q6_K_ROWS*MMVQ_K80_WARPS;
        mmvq_k80_q6_K<<<dim3((nrows + rows_per_block - 1)/rows_per_block, nslots), block_dims, 0, stream>>>(
            (const char *) src0->data, y, dst, ncols, nrows, src0->nb[1], ch);
    } else {
        const int rows_per_block = MMVQ_K80_ROWS*MMVQ_K80_WARPS;
        mmvq_k80_q4_K<<<dim3((nrows + rows_per_block - 1)/rows_per_block, nslots), block_dims, 0, stream>>>(
            (const char *) src0->data, y, dst, ncols, nrows, src0->nb[1], ch);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_vec_q_k80(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const mmvq_k80_channels ch = { nullptr, 0, 1, 0, 0 };
    mmvq_k80_launch(ctx, src0, (const float *) src1->data, 0, 1, ch, (float *) dst->data);
}

bool ggml_cuda_should_use_mmvq_k80_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, int cc) {
    const int64_t n_used = ids->ne[0];
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500 // Kepler
        && mmvq_k80_type(src0->type)
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32
        && dst->ne[2] == 1 && src1->ne[2] == 1 && ids->ne[1] == 1 // one token
        && dst->ne[1] == n_used && (src1->ne[1] == 1 || src1->ne[1] == n_used)
        && src0->ne[3] == 1 && src0->nb[1] == ggml_row_size(src0->type, src0->ne[0]) && src0->nb[2] == src0->nb[1]*src0->ne[1]
        && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && ids->nb[0] == sizeof(int32_t)
        && (src0->type != GGML_TYPE_Q4_K || ((uintptr_t) src0->data % 16 == 0 && src0->nb[2] % 16 == 0)) // q4_K reads uint4
        && (src0->type != GGML_TYPE_Q5_1 || (uintptr_t) src0->data % 8 == 0);                             // q5_1 reads uint2
}

void ggml_cuda_mul_mat_vec_q_k80_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
    const int n_used = ids->ne[0];
    const mmvq_k80_channels ch = { (const int32_t *) ids->data, src0->nb[2], (int) src1->ne[1], 0, (int64_t) (dst->nb[1] / sizeof(float)) };
    mmvq_k80_launch(ctx, src0, (const float *) src1->data, src1->nb[1] / sizeof(float), n_used, ch, (float *) dst->data);
}

// Batch 2-MMVQ_K80_MAX_NY (#461): q4_K and q6_K for the NY inputs of a speculative-decoding check. Each block stages
// its inputs in shared memory, so its warps stop re-reading them through Kepler's read-only cache path, which a
// second token saturates. Persistent blocks stage the input once for many row groups; an input too large for shared
// memory goes in chunks, and each block keeps the accumulators of MMVQ_K80_NY_GROUPS row groups so it stages each
// chunk once. Every column runs the batch-1 kernel's arithmetic in its order.
static constexpr int MMVQ_K80_NY_WARPS   = 16;
static constexpr int MMVQ_K80_NY_GROUPS  = 2;
static constexpr int MMVQ_K80_NY_CHUNK   = 1024; // chunks hold whole warp steps of both types

// Shared-memory index of input value k: 4 floats of padding after every 64 spread a warp's float4 reads over all banks.
static __host__ __device__ __forceinline__ int mmvq_k80_pad(const int k) {
    return k + (k >> 6) * 4;
}

static size_t mmvq_k80_ny_smem(const ggml_type type, const int chunk, const int ny) {
    return (size_t) ny * (mmvq_k80_pad(chunk) + (type == GGML_TYPE_Q4_K ? chunk/16 : 0)) * sizeof(float);
}

// Stages the inputs' values c0 .. c0+len into sy and, for q4_K, their 16-value sums (mmvq_k80_sum16's order) into ss.
template <ggml_type type, int NY>
static __device__ __forceinline__ void mmvq_k80_ny_stage(const float * __restrict__ y, const int64_t y_stride,
        float * sy, float * ss, const int ncols, const int chunk, const int c0) {
    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int len = min(chunk, ncols - c0);
    const int pc  = mmvq_k80_pad(chunk);
    for (int i = tid; i < NY*len/4; i += WARP_SIZE*MMVQ_K80_NY_WARPS) {
        const int n = i / (len/4), k = 4*(i % (len/4));
        *(float4 *) (sy + n*pc + mmvq_k80_pad(k)) = __ldg((const float4 *) (y + n*y_stride + c0 + k));
    }
    if (type == GGML_TYPE_Q4_K) {
        for (int i = tid; i < NY*len/16; i += WARP_SIZE*MMVQ_K80_NY_WARPS) {
            const int n = i / (len/16), g = i % (len/16);
            float4 v[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                v[w] = __ldg((const float4 *) (y + n*y_stride + c0 + 16*g + 4*w));
            }
            ss[n*(chunk/16) + g] = mmvq_k80_sum16(v);
        }
    }
}

// One warp step of R rows for the NY inputs, read from shared memory relative to c0: the batch-1 kernels' arithmetic.
template <ggml_type type, int R, int NY>
static __device__ __forceinline__ void mmvq_k80_ny_step(const char * __restrict__ x, const int b, const int row0,
        const int nrows, const size_t row_bytes, const float * sy, const float * ss, const int chunk, const int c0,
        float (&acc)[R][NY]) {
    const int lane = threadIdx.x;
    const int pc   = mmvq_k80_pad(chunk);
    if (type == GGML_TYPE_Q4_K) {
        const int j    = (lane & 7) >> 1;
        const int l    = (lane & 1) * 16;
        const int qoff = offsetof(block_q4_K, qs) + 32*j + l;
        const bool upper = j >= 2;
        const int  sh    = 16*(j & 1);
        const int  e     = b*QK_K + 64*j + l - c0;

        float d[R], dmin[R], scl[R], sch[R], mnl[R], mnh[R];
        uint32_t q[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char * bp = x + (size_t) min(row0 + r, nrows - 1)*row_bytes + (size_t) b*sizeof(block_q4_K);
            const uint4 hd = __ldg((const uint4 *) bp);
            const uint4 qv = __ldg((const uint4 *) (bp + qoff));
            d[r]    = __half2float(__ushort_as_half((unsigned short) (hd.x & 0xFFFF)));
            dmin[r] = __half2float(__ushort_as_half((unsigned short) (hd.x >> 16)));
            const uint32_t a = hd.y >> sh, m = hd.z >> sh, c = hd.w >> sh;
            const uint32_t scw = upper ? (c & 0x0F0Fu) | ((a >> 2) & 0x3030u) : a & 0x3F3Fu;
            const uint32_t mw  = upper ? ((c >> 4) & 0x0F0Fu) | ((m >> 2) & 0x3030u) : m & 0x3F3Fu;
            scl[r] = mmvq_k80_magic(scw & 0xFFu);
            sch[r] = mmvq_k80_magic(scw >> 8);
            mnl[r] = mmvq_k80_magic(mw  & 0xFFu);
            mnh[r] = mmvq_k80_magic(mw  >> 8);
            q[r][0] = qv.x; q[r][1] = qv.y; q[r][2] = qv.z; q[r][3] = qv.w;
        }
        float sl[NY], shs[NY];
#pragma unroll
        for (int n = 0; n < NY; ++n) {
            sl[n]  = ss[n*(chunk/16) + (e >> 4)];
            shs[n] = ss[n*(chunk/16) + ((e + 32) >> 4)];
        }
        float al[R][NY] = {}, ah[R][NY] = {};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float4 yl[NY], yh[NY];
#pragma unroll
            for (int n = 0; n < NY; ++n) {
                yl[n] = *(const float4 *) (sy + n*pc + mmvq_k80_pad(e) + 4*w);
                yh[n] = *(const float4 *) (sy + n*pc + mmvq_k80_pad(e) + 32 + 4*w);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t lo = q[r][w] & 0x0F0F0F0Fu, hi = (q[r][w] >> 4) & 0x0F0F0F0Fu;
                const float l0 = mmvq_k80_byte<0>(lo) - 8388608.0f, l1 = mmvq_k80_byte<1>(lo) - 8388608.0f;
                const float l2 = mmvq_k80_byte<2>(lo) - 8388608.0f, l3 = mmvq_k80_byte<3>(lo) - 8388608.0f;
                const float h0 = mmvq_k80_byte<0>(hi) - 8388608.0f, h1 = mmvq_k80_byte<1>(hi) - 8388608.0f;
                const float h2 = mmvq_k80_byte<2>(hi) - 8388608.0f, h3 = mmvq_k80_byte<3>(hi) - 8388608.0f;
#pragma unroll
                for (int n = 0; n < NY; ++n) {
                    al[r][n] = fmaf(l0, yl[n].x, al[r][n]);
                    al[r][n] = fmaf(l1, yl[n].y, al[r][n]);
                    al[r][n] = fmaf(l2, yl[n].z, al[r][n]);
                    al[r][n] = fmaf(l3, yl[n].w, al[r][n]);
                    ah[r][n] = fmaf(h0, yh[n].x, ah[r][n]);
                    ah[r][n] = fmaf(h1, yh[n].y, ah[r][n]);
                    ah[r][n] = fmaf(h2, yh[n].z, ah[r][n]);
                    ah[r][n] = fmaf(h3, yh[n].w, ah[r][n]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int n = 0; n < NY; ++n) {
                const float dot  = scl[r]*al[r][n] + sch[r]*ah[r][n];
                const float mins = mnl[r]*sl[n] + mnh[r]*shs[n];
                acc[r][n] += d[r]*dot - dmin[r]*mins;
            }
        }
    } else {
        const int h  = (lane >> 3) & 1;
        const int l0 = 4 * (lane & 7);
        const int is = l0 >> 4;
        const int ql_off = offsetof(block_q6_K, ql) + 64*h + l0;
        const int qh_off = offsetof(block_q6_K, qh) + 32*h + l0;
        const int sc_off = offsetof(block_q6_K, scales) + 8*h + is;
        const int e = b*QK_K + 128*h + l0 - c0;

        float4 yv[4][NY];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int n = 0; n < NY; ++n) {
                yv[g][n] = *(const float4 *) (sy + n*pc + mmvq_k80_pad(e + 32*g));
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char * bp = x + (size_t) min(row0 + r, nrows - 1)*row_bytes + (size_t) b*sizeof(block_q6_K);
            const uint32_t qa = mmvq_k80_ld4(bp + ql_off);
            const uint32_t qb = mmvq_k80_ld4(bp + ql_off + 32);
            const uint32_t qh = mmvq_k80_ld4(bp + qh_off);
            const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) (bp + offsetof(block_q6_K, d)))));
            const uint32_t q[4] = {
                ( qa       & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4),
                ( qb       & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2),
                ((qa >> 4) & 0x0F0F0F0Fu) |  (qh & 0x30303030u),
                ((qb >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)};
            float s[NY] = {};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float v0 = mmvq_k80_byte<0>(q[g]) - (8388608.0f + 32.0f);
                const float v1 = mmvq_k80_byte<1>(q[g]) - (8388608.0f + 32.0f);
                const float v2 = mmvq_k80_byte<2>(q[g]) - (8388608.0f + 32.0f);
                const float v3 = mmvq_k80_byte<3>(q[g]) - (8388608.0f + 32.0f);
                const float sc = mmvq_k80_magic((uint32_t) (uint8_t) __ldg(bp + sc_off + 2*g) ^ 0x80u) - 128.0f;
#pragma unroll
                for (int n = 0; n < NY; ++n) {
                    float dot = v0*yv[g][n].x;
                    dot = fmaf(v1, yv[g][n].y, dot);
                    dot = fmaf(v2, yv[g][n].z, dot);
                    dot = fmaf(v3, yv[g][n].w, dot);
                    s[n] = fmaf(sc, dot, s[n]);
                }
            }
#pragma unroll
            for (int n = 0; n < NY; ++n) {
                acc[r][n] = fmaf(d, s[n], acc[r][n]);
            }
        }
    }
}

template <int R, int NY>
static __device__ __forceinline__ void mmvq_k80_ny_store(float (&acc)[R][NY], float * __restrict__ dst,
        const int64_t dst_stride, const int row0, const int nrows) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int n = 0; n < NY; ++n) {
            const float v = warp_reduce_sum(acc[r][n]);
            if (threadIdx.x == 0 && row0 + r < nrows) {
                dst[n*dst_stride + row0 + r] = v;
            }
        }
    }
}

// The whole input fits in shared memory: persistent blocks stage it once, then walk row groups.
template <ggml_type type, int R, int NY>
static __global__ void __launch_bounds__(WARP_SIZE*MMVQ_K80_NY_WARPS) mmvq_k80_ny_once(
        const char * __restrict__ x, const float * __restrict__ y, const int64_t y_stride,
        float * __restrict__ dst, const int64_t dst_stride, const int ncols, const int nrows, const size_t row_bytes) {
    extern __shared__ float mmvq_k80_ny_sy[];
    float * sy = mmvq_k80_ny_sy;
    float * ss = sy + NY*mmvq_k80_pad(ncols);
    mmvq_k80_ny_stage<type, NY>(y, y_stride, sy, ss, ncols, ncols, 0);
    __syncthreads();
    constexpr int ps = type == GGML_TYPE_Q4_K ? 4 : 2; // blocks per warp step
    const int nb = ncols / QK_K;
    const int ngroups = (nrows + R*MMVQ_K80_NY_WARPS - 1) / (R*MMVQ_K80_NY_WARPS);
    for (int group = blockIdx.x; group < ngroups; group += gridDim.x) {
        const int row0 = (group*MMVQ_K80_NY_WARPS + threadIdx.y) * R;
        float acc[R][NY] = {};
        for (int b0 = 0; b0 < nb; b0 += ps) {
            const int b = b0 + threadIdx.x / (WARP_SIZE/ps);
            if (b < nb) {
                mmvq_k80_ny_step<type, R, NY>(x, b, row0, nrows, row_bytes, sy, ss, ncols, 0, acc);
            }
        }
        mmvq_k80_ny_store<R, NY>(acc, dst, dst_stride, row0, nrows);
    }
}

// The input does not fit: block i owns row groups i*G .. i*G+G-1 and stages each chunk once for all of them.
template <ggml_type type, int R, int NY>
static __global__ void __launch_bounds__(WARP_SIZE*MMVQ_K80_NY_WARPS) mmvq_k80_ny_multi(
        const char * __restrict__ x, const float * __restrict__ y, const int64_t y_stride,
        float * __restrict__ dst, const int64_t dst_stride, const int ncols, const int nrows, const size_t row_bytes,
        const int chunk) {
    extern __shared__ float mmvq_k80_ny_sy[];
    float * sy = mmvq_k80_ny_sy;
    float * ss = sy + NY*mmvq_k80_pad(chunk);
    constexpr int G  = MMVQ_K80_NY_GROUPS;
    constexpr int ps = type == GGML_TYPE_Q4_K ? 4 : 2;
    const int nb = ncols / QK_K;
    const int ngroups = (nrows + R*MMVQ_K80_NY_WARPS - 1) / (R*MMVQ_K80_NY_WARPS);
    float acc[G][R][NY] = {};
    for (int c0 = 0; c0 < ncols; c0 += chunk) {
        if (c0) {
            __syncthreads();
        }
        mmvq_k80_ny_stage<type, NY>(y, y_stride, sy, ss, ncols, chunk, c0);
        __syncthreads();
        const int b1 = min(nb, (c0 + chunk) / QK_K);
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const int group = blockIdx.x*G + gi;
            if (group >= ngroups) {
                break;
            }
            const int row0 = (group*MMVQ_K80_NY_WARPS + threadIdx.y) * R;
            for (int b0 = c0 / QK_K; b0 < b1; b0 += ps) {
                const int b = b0 + threadIdx.x / (WARP_SIZE/ps);
                if (b < b1) {
                    mmvq_k80_ny_step<type, R, NY>(x, b, row0, nrows, row_bytes, sy, ss, chunk, c0, acc[gi]);
                }
            }
        }
    }
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const int group = blockIdx.x*G + gi;
        if (group < ngroups) {
            mmvq_k80_ny_store<R, NY>(acc[gi], dst, dst_stride, (group*MMVQ_K80_NY_WARPS + threadIdx.y) * R, nrows);
        }
    }
}

bool ggml_cuda_should_use_mmvq_k80_ny(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500 // Kepler
        && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K)
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && src1->ne[1] >= 2 && src1->ne[1] <= MMVQ_K80_MAX_NY_SPLIT && src1->ne[2] == 1 && src1->ne[3] == 1
        && src0->ne[2] == 1 && src0->ne[3] == 1 && src0->ne[0] % QK_K == 0
        && ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float)
        && (src0->type != GGML_TYPE_Q4_K || (uintptr_t) src0->data % 16 == 0); // the q4_K step reads src0 as uint4
}

template <ggml_type type, int R_ONCE, int R_MULTI, int NY>
static void mmvq_k80_ny_launch(const ggml_tensor * src0, const float * y, const int64_t y_stride, float * dst,
        const int64_t dst_stride, const int nsm, cudaStream_t stream) {
    const int ncols = src0->ne[0];
    const int nrows = src0->ne[1];
    const size_t row_bytes = src0->nb[1];
    const dim3 block_dims(WARP_SIZE, MMVQ_K80_NY_WARPS, 1);
    if (mmvq_k80_ny_smem(type, ncols, NY) <= 48*1024) {
        const size_t smem = mmvq_k80_ny_smem(type, ncols, NY);
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mmvq_k80_ny_once<type, R_ONCE, NY>, WARP_SIZE*MMVQ_K80_NY_WARPS, smem));
        const int ngroups = (nrows + R_ONCE*MMVQ_K80_NY_WARPS - 1) / (R_ONCE*MMVQ_K80_NY_WARPS);
        const int nblocks = std::min(ngroups, std::max(1, per_sm) * nsm);
        mmvq_k80_ny_once<type, R_ONCE, NY><<<nblocks, block_dims, smem, stream>>>(
            (const char *) src0->data, y, y_stride, dst, dst_stride, ncols, nrows, row_bytes);
    } else {
        int chunk = (ncols - 1) / MMVQ_K80_NY_CHUNK * MMVQ_K80_NY_CHUNK;
        while (chunk > 0 && mmvq_k80_ny_smem(type, chunk, NY) > 48*1024) {
            chunk -= MMVQ_K80_NY_CHUNK;
        }
        GGML_ASSERT(chunk > 0);
        const int ngroups = (nrows + R_MULTI*MMVQ_K80_NY_WARPS - 1) / (R_MULTI*MMVQ_K80_NY_WARPS);
        const int nblocks = (ngroups + MMVQ_K80_NY_GROUPS - 1) / MMVQ_K80_NY_GROUPS;
        mmvq_k80_ny_multi<type, R_MULTI, NY><<<nblocks, block_dims, mmvq_k80_ny_smem(type, chunk, NY), stream>>>(
            (const char *) src0->data, y, y_stride, dst, dst_stride, ncols, nrows, row_bytes, chunk);
    }
}

// 3-4 inputs overflow 48 KB of shared memory at gemma4:31b's 5,376 values, so they go in chunks; they keep fewer
// rows per warp, as their accumulators and staged values take more registers.
template <int NY>
static void mmvq_k80_ny_dispatch(const ggml_tensor * src0, const float * y, const int64_t y_stride, float * dst,
        const int64_t dst_stride, const int nsm, cudaStream_t stream) {
    if (src0->type == GGML_TYPE_Q4_K) {
        mmvq_k80_ny_launch<GGML_TYPE_Q4_K, NY == 2 ? 4 : 2, NY == 2 ? 4 : 2, NY>(src0, y, y_stride, dst, dst_stride, nsm, stream);
    } else {
        mmvq_k80_ny_launch<GGML_TYPE_Q6_K, 2, NY == 2 ? 4 : 2, NY>(src0, y, y_stride, dst, dst_stride, nsm, stream);
    }
}

void ggml_cuda_mul_mat_vec_q_k80_ny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int ncols = src0->ne[0];
    const int ny    = src1->ne[1];
    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    // staging reads the inputs as float4: copy them to a packed buffer when they are not aligned for it
    const float * y = (const float *) src1->data;
    int64_t y_stride = src1->nb[1] / sizeof(float);
    ggml_cuda_pool_alloc<float> ys(ctx.pool());
    if ((uintptr_t) y % 16 != 0 || y_stride % 4 != 0) {
        ys.alloc((size_t) ncols*ny);
        mmvq_k80_prep<<<dim3((ncols + 255)/256, ny), 256, 0, stream>>>(y, y_stride, ys.get(), nullptr, ncols);
        y = ys.get();
        y_stride = ncols;
    }
    const int64_t dst_stride = dst->nb[1] / sizeof(float);
    // 5-8 inputs go as 4 + the rest, or 3 + 2 for 5, so no launch gets a single input
    for (int c0 = 0; c0 < ny; ) {
        const int left = ny - c0;
        const int n    = left <= MMVQ_K80_MAX_NY ? left : left == 5 ? 3 : MMVQ_K80_MAX_NY;
        const float * yc = y + c0*y_stride;
        float * dst_d    = (float *) dst->data + c0*dst_stride;
        switch (n) {
            case 2: mmvq_k80_ny_dispatch<2>(src0, yc, y_stride, dst_d, dst_stride, nsm, stream); break;
            case 3: mmvq_k80_ny_dispatch<3>(src0, yc, y_stride, dst_d, dst_stride, nsm, stream); break;
            case 4: mmvq_k80_ny_dispatch<4>(src0, yc, y_stride, dst_d, dst_stride, nsm, stream); break;
            default: GGML_ABORT("mmvq_k80_ny: unsupported batch %d", n);
        }
        CUDA_CHECK(cudaGetLastError());
        c0 += n;
    }
}
