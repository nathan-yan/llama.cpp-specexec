// I-quant x F32 matmul for 2..32 src1 columns on int8 tensor cores (mma.sync m16n8k32 s8, Ampere+), for the types of
// unsloth's UD-IQ2 drafts: IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S.
//
// At 8-32 columns these types ran 130-250 GB/s on an RTX 4070 (MMVQ re-decodes the grid for every column; MMQ
// unpacks its tile into shared memory), against ~440 for the register-only Q2_K kernel (mmq-q2k-small.cu), whose
// structure this follows: no weight tile, each lane decodes its weights straight into A fragments in registers.
//
//   dst[col][row] = sum_k W[row][k] * src1[col][k]
//
// Every type stores a 32-weight group as grid entries of 8 weights (4 for the IQ3 types, decoded in pairs) plus
// sign bits. Lane t of a row decodes the group's weights 8t..8t+7, so no grid lookup is repeated across lanes; the
// mma's k order inside a group is permuted to match (as in mmq-iq2ktp-small.cu): A k 4t..4t+3 / 16+4t.. = weights
// 8t..8t+3 / 8t+4..8t+7, and the activation frag puts the same positions in b0 / b1.
//
// A row's weight is d * m * k_g * q: d the block's fp16 scale, m a per-type constant, k_g a small integer per group
// (per 16 weights for IQ2_XS/IQ2_S), q the signed grid value. IQ1_S's grid value plus its group delta (-1 +- 1/8) is
// held as 8 q + 8 delta, an int8 in -9..9 (m = 1/8). Activations are int8 with one scale per 256 values and
// column, so per group and 8-column tile the int32 mma result times k_g adds up in int32 (|sum| < 2^26), and floats
// enter once per block: acc += d * m * d8 * sum. (Per-group float scaling, with activations scaled per 32, made the
// kernel ALU-bound from 16 columns on: 124-205 GB/s at 32.)
//
// Work decomposition, up to 16 columns: a CUDA block is KS warps on the same 2 x 16 rows splitting K (warp wk takes
// blocks wk, wk+KS, ...), the warps' partial tiles summed through shared memory; above 16 columns: KS warps on KS
// different 16-row tiles at the same K step, sharing that step's activation frags through shared memory (re-read
// from L1/L2 per 16 rows they outweighed the weights 16x). Either way nsplit CUDA blocks can split K, the last to
// arrive adding the partials in split order, so the result does not depend on scheduling.
//
// mma.m16n8k32 fragments, lane = 4g + t: A a0/a1 rows g/g+8 k 4t..4t+3, a2/a3 k 16+4t..; B b0/b1 column g;
// C c0,c1 row g cols 2t,2t+1; c2,c3 row g+8.

#include "mmq-iq-small.cuh"
#include "vecdotq.cuh"

#define IQS_FRAG_BYTES 2080

// Activation frag per 256 K positions and 8 columns (tile h holds columns 8h..8h+7; frag (h, kb) at
// (h*nb + kb)*IQS_FRAG_BYTES):
//   bytes    0..2047: [group pair p 0..3][lane 0..31] int4 {b0, b1 of group 2p, b0, b1 of group 2p+1},
//                     b0 = q[8t..8t+3], b1 = q[8t+4..8t+7] of column g (positions within the group)
//   bytes 2048..2079: float d of columns 0..7
// One warp per (block of K, tile, column): grid (nb, tiles), block (32, 8). Lane l holds group positions l.
static __global__ void iq_small_quantize(const float * __restrict__ x, char * __restrict__ yf, const int64_t ldx, const int ncols) {
    const int kb = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, lcol = threadIdx.y;
    const int col = 8*h + lcol;
    char * blk = yf + ((size_t) h*gridDim.x + kb)*IQS_FRAG_BYTES;
    float v[8];
    float amax = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        v[c] = col < ncols ? x[col*ldx + (int64_t) kb*QK_K + 32*c + lane] : 0.f;
        amax = fmaxf(amax, fabsf(v[c]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    }
    const float d = amax / 127.f;
    const int t = lane >> 3, hi = (lane >> 2) & 1, i = lane & 3;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int8_t q = amax == 0.f ? 0 : (int8_t) roundf(v[c] / d);
        blk[(32*(c >> 1) + 4*lcol + t)*16 + 8*(c & 1) + 4*hi + i] = q;
    }
    if (lane == 0) {
        ((float *) (blk + 2048))[lcol] = d;
    }
}

// A row's block after its fp16 scale, NI ints (2-byte aligned), held by the row's 4 lanes: lane t has ints
// t, t+4, ... Each block's bytes are loaded once per row, not once per lane and group; a lane gets the ints it
// needs from its quad with shuffles.
template <int NI> struct iqs_raw {
    int   v[(NI + 3)/4];
    float d;
};

template <int NI>
static __device__ __forceinline__ void iqs_load(iqs_raw<NI> & r, const void * __restrict__ blk, const int t) {
    const uint16_t * p = (const uint16_t *) blk;
    r.d = __half2float(__ushort_as_half(__ldg(p)));
#pragma unroll
    for (int j = 0; j < (NI + 3)/4; ++j) {
        const int i = 4*j + t;
        if (NI % 4 == 0 || i < NI) {
            r.v[j] = (int) __ldg(p + 1 + 2*i) | ((int) __ldg(p + 2 + 2*i) << 16);
        }
    }
}

// int i of the row's region (i known at compile time once the group loop is unrolled)
template <int NI>
static __device__ __forceinline__ int iqs_int(const iqs_raw<NI> & r, const int i) {
    return __shfl_sync(0xffffffff, r.v[i >> 2], (threadIdx.x & 28) | (i & 3));
}

// int 2c + (t >> 1): the same register slot for both values of t >> 1 (2c is even), a lane-dependent owner
template <int NI>
static __device__ __forceinline__ int iqs_int_pair(const iqs_raw<NI> & r, const int c, const int t) {
    return __shfl_sync(0xffffffff, r.v[(2*c) >> 2], (threadIdx.x & 28) | ((2*c + (t >> 1)) & 3));
}

static __device__ __forceinline__ int iqs_byte(const int v, const int b) {
    return (v >> (8*b)) & 0xFF;
}

// One lane's 8 weights of a group as int8 (lo: weights 8t..8t+3, hi: 8t+4..8t+7) and the group's integer scales.
struct iqs_w {
    int lo, hi;
    int k0;   // the group's scale (IQ2_XS/IQ2_S: of weights 0..15)
    int k1;   // IQ2_XS/IQ2_S: the scale of weights 16..31
};

static __device__ __forceinline__ void iqs_signed(iqs_w & w, const uint32_t glo, const uint32_t ghi, const uint32_t signs) {
    const int sg0 = __vcmpne4(signs & 0x08040201, 0), sg1 = __vcmpne4(signs & 0x80402010, 0);
    w.lo = __vsub4(glo ^ sg0, sg0);
    w.hi = __vsub4(ghi ^ sg1, sg1);
}

// IQ2_S / IQ3_S: one sign byte per 8 weights
static __device__ __forceinline__ void iqs_signed8(iqs_w & w, const int glo, const int ghi, const int sg) {
    const int sg0 = __vcmpne4(((sg & 0x03) << 7) | ((sg & 0x0C) << 21), 0);
    const int sg1 = __vcmpne4(((sg & 0x30) << 3) | ((sg & 0xC0) << 17), 0);
    w.lo = __vsub4(glo ^ sg0, sg0);
    w.hi = __vsub4(ghi ^ sg1, sg1);
}

template <ggml_type type> struct iqs_traits;

template <> struct iqs_traits<GGML_TYPE_IQ2_XXS> {   // qs: per group 4 index bytes, then signs (7 bits x 4) + scale
    typedef block_iq2_xxs block;
    static constexpr bool two_scales = false;
    static constexpr int NI = 16;
    static constexpr float m = 0.125f;
    static __device__ __forceinline__ iqs_w decode(const iqs_raw<NI> & r, const int c, const int t) {
        const int      q2    = iqs_int(r, 2*c);
        const uint32_t aux32 = iqs_int(r, 2*c + 1);
        const uint2    g     = ((const uint2 *) iq2xxs_grid)[iqs_byte(q2, t)];
        iqs_w w;
        iqs_signed(w, g.x, g.y, unpack_ksigns(aux32 >> (7*t)));
        w.k0 = (aux32 >> 27) | 1;
        w.k1 = 0;
        return w;
    }
};

template <> struct iqs_traits<GGML_TYPE_IQ2_XS> {    // qs: uint16 per 8 weights (9-bit index, 7 signs); scales at 64
    typedef block_iq2_xs block;
    static constexpr bool two_scales = true;
    static constexpr int NI = 18;
    static constexpr float m = 0.125f;
    static __device__ __forceinline__ iqs_w decode(const iqs_raw<NI> & r, const int c, const int t) {
        const uint32_t q2 = ((uint32_t) iqs_int_pair(r, c, t) >> (16*(t & 1))) & 0xFFFF;
        const uint2    g  = ((const uint2 *) iq2xs_grid)[q2 & 0x1FF];
        const int      ls = iqs_byte(iqs_int(r, 16 + (c >> 2)), c & 3);
        iqs_w w;
        iqs_signed(w, g.x, g.y, unpack_ksigns(q2 >> 9));
        w.k0 = 2*(ls & 0xF) + 1;
        w.k1 = 2*(ls >>  4) + 1;
        return w;
    }
};

template <> struct iqs_traits<GGML_TYPE_IQ2_S> {     // qs: index bytes 0..31, sign bytes 32..63; qh at 64; scales at 72
    typedef block_iq2_s block;
    static constexpr bool two_scales = true;
    static constexpr int NI = 20;
    static constexpr float m = 0.125f;
    static __device__ __forceinline__ iqs_w decode(const iqs_raw<NI> & r, const int c, const int t) {
        const int   qh  = iqs_byte(iqs_int(r, 16 + (c >> 2)), c & 3);
        const int   idx = iqs_byte(iqs_int(r, c), t) | ((qh << (8 - 2*t)) & 0x300);
        const int * g   = (const int *) (iq2s_grid + idx);
        const int   ls  = iqs_byte(iqs_int(r, 18 + (c >> 2)), c & 3);
        iqs_w w;
        iqs_signed8(w, g[0], g[1], iqs_byte(iqs_int(r, 8 + c), t));
        w.k0 = 2*(ls & 0xF) + 1;
        w.k1 = 2*(ls >>  4) + 1;
        return w;
    }
};

template <> struct iqs_traits<GGML_TYPE_IQ3_XXS> {   // qs: index bytes (4 weights each) 0..63, signs + scale ints at 64
    typedef block_iq3_xxs block;
    static constexpr bool two_scales = false;
    static constexpr int NI = 24;
    static constexpr float m = 0.25f;
    static __device__ __forceinline__ iqs_w decode(const iqs_raw<NI> & r, const int c, const int t) {
        const uint32_t q3    = (uint32_t) iqs_int_pair(r, c, t) >> (16*(t & 1));   // bytes 8c+2t, 8c+2t+1
        const uint32_t aux32 = iqs_int(r, 16 + c);
        iqs_w w;
        iqs_signed(w, iq3xxs_grid[q3 & 0xFF], iq3xxs_grid[(q3 >> 8) & 0xFF], unpack_ksigns(aux32 >> (7*t)));
        w.k0 = 2*(aux32 >> 28) + 1;
        w.k1 = 0;
        return w;
    }
};

template <> struct iqs_traits<GGML_TYPE_IQ3_S> {     // qs 0..63; qh at 64; sign bytes at 72; scale nibbles at 104
    typedef block_iq3_s block;
    static constexpr bool two_scales = false;
    static constexpr int NI = 27;
    static constexpr float m = 1.0f;
    static __device__ __forceinline__ iqs_w decode(const iqs_raw<NI> & r, const int c, const int t) {
        const uint32_t q3 = (uint32_t) iqs_int_pair(r, c, t) >> (16*(t & 1));
        const int      qh = iqs_byte(iqs_int(r, 16 + (c >> 2)), c & 3);
        const int      sc = iqs_byte(iqs_int(r, 26), c >> 1);
        iqs_w w;
        iqs_signed8(w, iq3s_grid[(q3 & 0xFF)        | ((qh << (8 - 2*t)) & 0x100)],
                       iq3s_grid[((q3 >> 8) & 0xFF) | ((qh << (7 - 2*t)) & 0x100)], iqs_byte(iqs_int(r, 18 + c), t));
        w.k0 = 1 + 2*((sc >> (4*(c & 1))) & 0xF);
        w.k1 = 0;
        return w;
    }
};

template <> struct iqs_traits<GGML_TYPE_IQ1_S> {     // qs: index bytes 0..31; qh: uint16 per group at 32
    typedef block_iq1_s block;
    static constexpr bool two_scales = false;
    static constexpr int NI = 12;
    static constexpr float m = 0.125f;
    static __device__ __forceinline__ iqs_w decode(const iqs_raw<NI> & r, const int c, const int t) {
        const int qh = ((uint32_t) iqs_int(r, 8 + (c >> 1)) >> (16*(c & 1))) & 0xFFFF;
        const int g  = iq1s_grid_gpu[iqs_byte(iqs_int(r, c), t) | (((qh >> (3*t)) & 7) << 8)];
        // grid values 0..2 stand for -1..1: 8 (g - 1 + delta) = 8 g - 7 (delta = 1/8) or 8 g - 9 (delta = -1/8)
        const int off = qh & 0x8000 ? 0xF7F7F7F7 : 0xF9F9F9F9;
        iqs_w w;
        w.lo = __vadd4((g & 0x0F0F0F0F) << 3, off);
        w.hi = __vadd4(((g >> 4) & 0x0F0F0F0F) << 3, off);
        w.k0 = ((qh >> 11) & 0x0E) + 1;
        w.k1 = 0;
        return w;
    }
};

static __device__ __forceinline__ void iqs_mma(int (&c)[4], const int a0, const int a1, const int a2, const int a3,
                                               const int b0, const int b1) {
#ifdef AMPERE_MMA_AVAILABLE
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

// One group of a 16-row x 8-column tile into its int32 block sums (w0: row g, w1: row g+8).
template <bool two_scales>
static __device__ __forceinline__ void iqs_group(int (&ai)[4], const iqs_w & w0, const iqs_w & w1, const int2 bq, const int t) {
    if constexpr (!two_scales) {
        int C[4] = {0, 0, 0, 0};
        iqs_mma(C, w0.lo, w1.lo, w0.hi, w1.hi, bq.x, bq.y);
        ai[0] += w0.k0*C[0];
        ai[1] += w0.k0*C[1];
        ai[2] += w1.k0*C[2];
        ai[3] += w1.k0*C[3];
    } else {
        // lanes t < 2 hold weights 0..15 of the group, t >= 2 weights 16..31
        const bool lo = t < 2;
        int Cl[4] = {0, 0, 0, 0}, Ch[4] = {0, 0, 0, 0};
        iqs_mma(Cl, lo ? w0.lo : 0, lo ? w1.lo : 0, lo ? w0.hi : 0, lo ? w1.hi : 0, bq.x, bq.y);
        iqs_mma(Ch, lo ? 0 : w0.lo, lo ? 0 : w1.lo, lo ? 0 : w0.hi, lo ? 0 : w1.hi, bq.x, bq.y);
        ai[0] += w0.k0*Cl[0] + w0.k1*Ch[0];
        ai[1] += w0.k0*Cl[1] + w0.k1*Ch[1];
        ai[2] += w1.k0*Cl[2] + w1.k1*Ch[2];
        ai[3] += w1.k0*Cl[3] + w1.k1*Ch[3];
    }
}

// a block's int32 sums into the float accumulators: rows' d*m (r0: row g, r1: row g+8), columns' d8 (2t, 2t+1)
static __device__ __forceinline__ void iqs_flush(float (&acc)[4], const int (&ai)[4], const float dr0, const float dr1, const float2 d8) {
    acc[0] = fmaf(dr0*d8.x, (float) ai[0], acc[0]);
    acc[1] = fmaf(dr0*d8.y, (float) ai[1], acc[1]);
    acc[2] = fmaf(dr1*d8.x, (float) ai[2], acc[2]);
    acc[3] = fmaf(dr1*d8.y, (float) ai[3], acc[3]);
}

// The last CUDA block of a row tile to arrive adds the nsplit partials (ws: [split][ROWS*NCOLS], index row*NCOLS + col
// or col*ROWS + row as written) in split order and writes dst.
template <int ROWS, int NCOLS, int NTHREADS, bool col_major>
static __device__ __forceinline__ void iqs_split_k_finish(float * __restrict__ dst, const float * __restrict__ wt,
                                                          int * __restrict__ counters, const int tile, const int nsplit,
                                                          const int row0, const int M, const int ncols, const int64_t s1) {
    __shared__ int is_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        is_last = atomicAdd(counters + tile, 1) == nsplit - 1;
    }
    __syncthreads();
    if (!is_last) {
        return;
    }
    __threadfence();
    for (int i = threadIdx.x; i < ROWS*NCOLS; i += NTHREADS) {
        const int r = col_major ? i % ROWS : i / NCOLS, col = col_major ? i / ROWS : i % NCOLS;
        float s = 0.f;
        for (int sp = 0; sp < nsplit; ++sp) {
            s += __ldcg(wt + (size_t) sp*ROWS*NCOLS + i);
        }
        if (row0 + r < M && col < ncols) {
            dst[col*s1 + row0 + r] = s;
        }
    }
}

// Up to 16 columns. NT: 8-column tiles; RT: 16-row tiles per warp, which share each activation frag it loads.
// KS: warps per CUDA block, splitting K. s01: src0 row stride in bytes; s1: dst column stride in floats.
template <ggml_type type, int NT, int RT, int KS>
static __global__ void __launch_bounds__(32*KS)
iq_small_mul_mat(const char * __restrict__ x, const char * __restrict__ yf, float * __restrict__ dst,
                 float * __restrict__ ws, int * __restrict__ counters, const int M, const int nb, const int64_t s01,
                 const int64_t s1, const int ncols, const int nsplit) {
    typedef iqs_traits<type> tr;
    typedef typename tr::block block;
    constexpr int NCOLS = 8*NT, ROWS = 16*RT;
    const int lane = threadIdx.x & 31, wk = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x / nsplit, split = blockIdx.x - tile*nsplit;
    const int row0 = ROWS*tile;
    const int kb_end = (split + 1)*nb/nsplit;

    const block * xr[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        xr[r][0] = (const block *) (x + (int64_t) min(row0 + 16*r + g,     M - 1)*s01);
        xr[r][1] = (const block *) (x + (int64_t) min(row0 + 16*r + g + 8, M - 1)*s01);
    }

    float acc[RT][NT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int h = 0; h < NT; ++h) {
            acc[r][h][0] = acc[r][h][1] = acc[r][h][2] = acc[r][h][3] = 0.f;
        }
    }
    // Single register buffer, as the Q2_K kernel: the next block's loads go out right after the current block's math
    iqs_raw<tr::NI> raw[RT][2];
    int kb = split*nb/nsplit + wk;
    if (kb < kb_end) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            iqs_load(raw[r][0], xr[r][0] + kb, t);
            iqs_load(raw[r][1], xr[r][1] + kb, t);
        }
    }
    for (; kb < kb_end; kb += KS) {
        const char * fb = yf + (size_t) kb*IQS_FRAG_BYTES;
        int ai[RT][NT][4];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
#pragma unroll
            for (int h = 0; h < NT; ++h) {
                ai[r][h][0] = ai[r][h][1] = ai[r][h][2] = ai[r][h][3] = 0;
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            iqs_w w[RT][2];
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                w[r][0] = tr::decode(raw[r][0], c, t);
                w[r][1] = tr::decode(raw[r][1], c, t);
            }
#pragma unroll
            for (int h = 0; h < NT; ++h) {
                const int2 bq = __ldg((const int2 *) (fb + (size_t) h*nb*IQS_FRAG_BYTES) + (32*(c >> 1) + lane)*2 + (c & 1));
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    iqs_group<tr::two_scales>(ai[r][h], w[r][0], w[r][1], bq, t);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < NT; ++h) {
            const float2 d8 = __ldg((const float2 *) (fb + (size_t) h*nb*IQS_FRAG_BYTES + 2048) + t);
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                iqs_flush(acc[r][h], ai[r][h], raw[r][0].d*tr::m, raw[r][1].d*tr::m, d8);
            }
        }
        const int kn = kb + KS;
        if (kn < kb_end) {
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                iqs_load(raw[r][0], xr[r][0] + kn, t);
                iqs_load(raw[r][1], xr[r][1] + kn, t);
            }
        }
    }

    // Sum the KS warps' partial tiles: red[w][row][col].
    __shared__ float red[KS][ROWS][NCOLS];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int h = 0; h < NT; ++h) {
            red[wk][16*r + g    ][8*h + 2*t] = acc[r][h][0]; red[wk][16*r + g    ][8*h + 2*t + 1] = acc[r][h][1];
            red[wk][16*r + g + 8][8*h + 2*t] = acc[r][h][2]; red[wk][16*r + g + 8][8*h + 2*t + 1] = acc[r][h][3];
        }
    }
    __syncthreads();

    float * wtile = ws + (size_t) tile*nsplit*ROWS*NCOLS;
    for (int i = threadIdx.x; i < ROWS*NCOLS; i += 32*KS) {
        const int r = i % ROWS, col = i / ROWS;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < KS; ++w) {
            s += red[w][r][col];
        }
        if (nsplit == 1) {
            if (row0 + r < M && col < ncols) {
                dst[col*s1 + row0 + r] = s;
            }
        } else {
            wtile[split*ROWS*NCOLS + i] = s;
        }
    }
    if (nsplit > 1) {
        iqs_split_k_finish<ROWS, NCOLS, 32*KS, true>(dst, wtile, counters, tile, nsplit, row0, M, ncols, s1);
    }
}

// 17-32 columns: the KS warps of a CUDA block take KS different RT x 16-row tiles at the same K step and the block
// stages that step's activation frags in shared memory once (double-buffered, one barrier per step).
template <ggml_type type, int NT, int RT, int KS>
static __global__ void __launch_bounds__(32*KS)
iq_small_mul_mat_rows(const char * __restrict__ x, const char * __restrict__ yf, float * __restrict__ dst,
                      float * __restrict__ ws, int * __restrict__ counters, const int M, const int nb, const int64_t s01,
                      const int64_t s1, const int ncols, const int nsplit) {
    typedef iqs_traits<type> tr;
    typedef typename tr::block block;
    constexpr int NCOLS = 8*NT, ROWS = 16*RT*KS, FRAG_INT4 = IQS_FRAG_BYTES/16;
    const int lane = threadIdx.x & 31, wk = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x / nsplit, split = blockIdx.x - tile*nsplit;
    const int wrow0 = ROWS*tile + 16*RT*wk;
    const int kb_begin = split*nb/nsplit, kb_end = (split + 1)*nb/nsplit;

    const block * xr[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        xr[r][0] = (const block *) (x + (int64_t) min(wrow0 + 16*r + g,     M - 1)*s01);
        xr[r][1] = (const block *) (x + (int64_t) min(wrow0 + 16*r + g + 8, M - 1)*s01);
    }

    __shared__ int4 fr[2][NT][FRAG_INT4];
    auto stage = [&](const int buf, const int kb) {
        for (int i = threadIdx.x; i < NT*FRAG_INT4; i += 32*KS) {
            const int h = i / FRAG_INT4, j = i - h*FRAG_INT4;
            fr[buf][h][j] = __ldg((const int4 *) (yf + ((size_t) h*nb + kb)*IQS_FRAG_BYTES) + j);
        }
    };

    float acc[RT][NT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int h = 0; h < NT; ++h) {
            acc[r][h][0] = acc[r][h][1] = acc[r][h][2] = acc[r][h][3] = 0.f;
        }
    }
    iqs_raw<tr::NI> raw[RT][2];
    if (kb_begin < kb_end) {
        stage(0, kb_begin);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            iqs_load(raw[r][0], xr[r][0] + kb_begin, t);
            iqs_load(raw[r][1], xr[r][1] + kb_begin, t);
        }
    }
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const int buf = (kb - kb_begin) & 1;
        __syncthreads();   // fr[buf] is staged, and everyone is done reading fr[buf ^ 1]
        if (kb + 1 < kb_end) {
            stage(buf ^ 1, kb + 1);
        }
        int ai[RT][NT][4];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
#pragma unroll
            for (int h = 0; h < NT; ++h) {
                ai[r][h][0] = ai[r][h][1] = ai[r][h][2] = ai[r][h][3] = 0;
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            iqs_w w[RT][2];
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                w[r][0] = tr::decode(raw[r][0], c, t);
                w[r][1] = tr::decode(raw[r][1], c, t);
            }
#pragma unroll
            for (int h = 0; h < NT; ++h) {
                const int2 bq = ((const int2 *) fr[buf][h])[(32*(c >> 1) + lane)*2 + (c & 1)];
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    iqs_group<tr::two_scales>(ai[r][h], w[r][0], w[r][1], bq, t);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < NT; ++h) {
            const float2 d8 = ((const float2 *) ((const char *) fr[buf][h] + 2048))[t];
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                iqs_flush(acc[r][h], ai[r][h], raw[r][0].d*tr::m, raw[r][1].d*tr::m, d8);
            }
        }
        if (kb + 1 < kb_end) {
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                iqs_load(raw[r][0], xr[r][0] + kb + 1, t);
                iqs_load(raw[r][1], xr[r][1] + kb + 1, t);
            }
        }
    }

    // each lane's C fragments: rows g, g+8 of its warp's tiles, columns 8h+2t, 8h+2t+1
    float * wpart = ws + ((size_t) tile*nsplit + split)*ROWS*NCOLS;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int h = 0; h < NT; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = 16*RT*wk + 16*r + g + 8*(i >> 1), col = 8*h + 2*t + (i & 1);
                if (nsplit == 1) {
                    if (ROWS*tile + row < M && col < ncols) {
                        dst[col*s1 + ROWS*tile + row] = acc[r][h][i];
                    }
                } else {
                    wpart[row*NCOLS + col] = acc[r][h][i];
                }
            }
        }
    }
    if (nsplit > 1) {
        iqs_split_k_finish<ROWS, NCOLS, 32*KS, false>(dst, ws + (size_t) tile*nsplit*ROWS*NCOLS, counters, tile, nsplit,
                                                      ROWS*tile, M, ncols, s1);
    }
}

// the rows kernel's shape: 1 row tile per warp, 8 warps (2 x 4, 2 x 8 and 1 x 4 measured the same or slower)
constexpr int IQS_ROWS_RT = 1, IQS_ROWS_KS = 8;

template <ggml_type type, int NT>
static void iq_small_launch_rows(const char * x, const char * yf, float * dst, float * ws, int * counters, const int M,
                                 const int nb, const int64_t s01, const int64_t s1, const int ncols, const int nsplit,
                                 cudaStream_t stream) {
    constexpr int rows = 16*IQS_ROWS_RT*IQS_ROWS_KS;
    const dim3 grid(((M + rows - 1)/rows)*nsplit);
    iq_small_mul_mat_rows<type, NT, IQS_ROWS_RT, IQS_ROWS_KS><<<grid, 32*IQS_ROWS_KS, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit);
}

template <ggml_type type, int KS>
static void iq_small_launch(const char * x, const char * yf, float * dst, float * ws, int * counters, const int M,
                            const int nb, const int64_t s01, const int64_t s1, const int ncols, const int nsplit,
                            cudaStream_t stream) {
    const dim3 block(32*KS);
    if (ncols > 16) {
        if (ncols <= 24) {
            iq_small_launch_rows<type, 3>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit, stream);
        } else {
            iq_small_launch_rows<type, 4>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit, stream);
        }
        return;
    }
    const dim3 grid(((M + 31)/32)*nsplit);
    if (ncols <= 8) {
        iq_small_mul_mat<type, 1, 2, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit);
    } else {
        iq_small_mul_mat<type, 2, 2, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit);
    }
}

static bool iq_small_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_should_use_iq_small(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const bool disabled = getenv("GGML_CUDA_NO_IQ_SMALL") != nullptr;
    if (disabled || !ampere_mma_available(cc) || !iq_small_type(src0->type)) {
        return false;
    }
    // ne11 == 1 stays on MMVQ (320-470 GB/s at one column on an RTX 4070)
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] >= 2 && src1->ne[1] <= 32 && ggml_is_matrix(src0) && ggml_is_matrix(src1) &&
        src0->ne[0] % QK_K == 0 && src0->nb[0] == ggml_type_size(src0->type) &&
        src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && src1->nb[1] % sizeof(float) == 0;
}

void ggml_cuda_mul_mat_iq_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const int     M     = src0->ne[1];
    const int     K     = src0->ne[0];
    const int     ncols = src1->ne[1];
    const int     nb    = K/QK_K;
    const int     nt    = (ncols + 7)/8;
    const int64_t s01   = src0->nb[1];
    const int64_t s1    = dst->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<char> yf(ctx.pool(), (size_t) nt*nb*IQS_FRAG_BYTES);
    iq_small_quantize<<<dim3(nb, nt), dim3(32, 8), 0, stream>>>((const float *) src1->data, yf.get(), src1->nb[1]/sizeof(float), ncols);

    // up to 16 columns, as the Q2_K kernel: 2 row tiles x 8 warps on 32 rows split K, and ~20 blocks of K per CUDA
    // block for long K. Above, 8 warps on 128 rows; split K until there are ~4 CUDA blocks per SM, >= 4 blocks of K each
    const int rows = ncols > 16 ? 16*IQS_ROWS_RT*IQS_ROWS_KS : 32;
    const int ntiles = (M + rows - 1)/rows;
    int nsplit = nb >= 40 ? nb/20 : 1;
    if (ncols > 16) {
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        nsplit = std::max(1, std::min(nb/4, (4*nsm + ntiles - 1)/ntiles));
    }

    ggml_cuda_pool_alloc<float> ws(ctx.pool());
    ggml_cuda_pool_alloc<int>   counters(ctx.pool());
    if (nsplit > 1) {
        ws.alloc((size_t) ntiles*nsplit*rows*8*nt);
        counters.alloc(ntiles);
        CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, ntiles*sizeof(int), stream));
    }

    const char * x = (const char *) src0->data;
    float * d = (float *) dst->data;
    switch (src0->type) {
        case GGML_TYPE_IQ1_S:   iq_small_launch<GGML_TYPE_IQ1_S,   8>(x, yf.get(), d, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream); break;
        case GGML_TYPE_IQ2_XXS: iq_small_launch<GGML_TYPE_IQ2_XXS, 8>(x, yf.get(), d, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream); break;
        case GGML_TYPE_IQ2_XS:  iq_small_launch<GGML_TYPE_IQ2_XS,  8>(x, yf.get(), d, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream); break;
        case GGML_TYPE_IQ2_S:   iq_small_launch<GGML_TYPE_IQ2_S,   8>(x, yf.get(), d, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream); break;
        case GGML_TYPE_IQ3_XXS: iq_small_launch<GGML_TYPE_IQ3_XXS, 8>(x, yf.get(), d, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream); break;
        case GGML_TYPE_IQ3_S:   iq_small_launch<GGML_TYPE_IQ3_S,   8>(x, yf.get(), d, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream); break;
        default: GGML_ABORT("fatal error");
    }
}
