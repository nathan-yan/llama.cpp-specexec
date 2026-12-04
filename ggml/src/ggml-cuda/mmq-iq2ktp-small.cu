// IQ2_KTP x F32 matmul for 1..16 src1 columns on int8 tensor cores (mma.sync m16n8k32 s8, Ampere+).
//
// Same structure as the Q2_K small-M kernel (mmq-q2k-small.cu): no weight tile, each lane builds its A fragments
// in registers straight from the codes, a CUDA block is KS warps on the same 16 rows splitting K, optional
// deterministic split-K across CUDA blocks. Decoding is ALU work (one integer multiply, a mask and a dp4a per
// weight, plus byte packing), so on an RTX 4070 the kernel runs ~1.15x the Q2_K kernel in weights per second
// (~1.4e12) rather than at the byte ratio (Q2_K 2.625 vs 2.156 bpw); it is issue-bound, not DRAM-bound.
//
//   dst[col][row] = sum_k W[row][k] * src1[col][k]
//
// Per 256-weight block and 32-weight group c (one scale), lane t = lane % 4 of row g holds the code of weights
// 32c + 8t .. +7 (stored at qs position 8t + c, so its 8 codes per block are 16 contiguous bytes). The mma's k
// order inside a group is permuted to match: A k 4t..4t+3 / 16+4t.. = values 0-3 / 4-7 of that code, and the
// activation frag puts the same columns in b0 / b1. Activations are int8 with one scale per 256 and column, so
// the 8 groups' int32 results times their int sub-scales sum in int32 (|sum| < 2^30) before one float FMA per block.
//
// mma.m16n8k32 fragments, lane = 4g + t: A a0/a1 rows g/g+8 k 4t..4t+3, a2/a3 k 16+4t..; B b0/b1 column g;
// C c0,c1 row g cols 2t,2t+1; c2,c3 row g+8.

#include "mmq-iq2ktp-small.cuh"
#include "iq2ktp.cuh"

#define IQ2KTP_SMALL_FRAG_BYTES 2304   // 2048 bytes of int8 B fragments + 8 float scales, padded like the Q2_K frag

// Activation frag per 256 K positions and 8 columns: bytes 0..2047 [group pair p 0..3][lane 0..31] int4
// {b0, b1 of group 2p, b0, b1 of group 2p+1}; bytes 2048..2079 float d of columns 0..7. Columns 8..15 (up to 16
// columns) have their own frags after all nb of the first eight's: frag (h, kb) at (h*nb + kb)*FRAG_BYTES.
// One warp per (block of K, column): grid (nb, halves), block (32, 8). Lane l holds column positions 32c + l.
static __global__ void iq2ktp_small_quantize(const float * __restrict__ x, char * __restrict__ yf, const int64_t ldx, const int ncols) {
    const int kb = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int lcol = threadIdx.y, col = 8*h + lcol;
    char * blk = yf + ((size_t) h*gridDim.x + kb)*IQ2KTP_SMALL_FRAG_BYTES;
    const int t = lane >> 3, hi = (lane >> 2) & 1, i = lane & 3;   // position 32c + 8t + 4hi + i
    float v[8];
    float amax = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        v[c] = col < ncols ? x[col*ldx + kb*QK_K + 32*c + lane] : 0.f;
        amax = fmaxf(amax, fabsf(v[c]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    }
    const float d = amax / 127.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int8_t q = amax == 0.f ? 0 : (int8_t) roundf(v[c] / d);
        blk[(32*(c >> 1) + 4*lcol + t)*16 + 8*(c & 1) + 4*hi + i] = q;
    }
    if (lane == 0) {
        ((float *) (blk + 2048))[lcol] = d;
    }
}

struct iq2ktp_small_a {   // one row's 256-weight block held by one lane
    int sc;               // the block's 4 scale bytes (8 nibbles)
    int q[4];             // codes of groups 0..7 (two per int)
};

struct iq2ktp_small_b {
    int   q[8][2];
    float d8[2];          // columns 2t, 2t+1
};

static __device__ __forceinline__ void iq2ktp_small_mma(int (&c)[4], const int a0, const int a1, const int a2, const int a3,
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

// row: the row's first superblock; kb: 256-weight block within the row.
static __device__ __forceinline__ void iq2ktp_small_load_a(iq2ktp_small_a & a, const block_iq2_ktp_sb * __restrict__ row, const int kb, const int t) {
    const block_iq2_ktp_sb * sb = row + kb/4;
    a.sc = __ldg((const int *) sb->scales + (kb & 3));
    const int * q = (const int *) (sb->qs + 32*(kb & 3) + 8*t);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a.q[i] = __ldg(q + i);
    }
}

static __device__ __forceinline__ void iq2ktp_small_load_b(iq2ktp_small_b & b, const int4 * __restrict__ yf, const int kb, const int lane) {
    const int4 * blk = yf + (size_t) kb*(IQ2KTP_SMALL_FRAG_BYTES/16);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int4 v = __ldg(blk + 32*p + lane);
        b.q[2*p][0] = v.x; b.q[2*p][1] = v.y; b.q[2*p + 1][0] = v.z; b.q[2*p + 1][1] = v.w;
    }
    const float2 d = __ldg((const float2 *) (blk + 128) + (lane & 3));
    b.d8[0] = d.x; b.d8[1] = d.y;
}

// One 256-weight block of a 16-row tile (r0: row g, r1: row g+8) against NH 8-column halves. The decoded A
// fragments are shared by the halves' MMAs: decoding is most of the kernel's work, so 16 columns cost much less
// than two 8-column passes. tab: the 16 iq4k sub-scales in shared memory (lanes index it with different nibbles;
// constant memory would serialize them).
template <int NH>
static __device__ __forceinline__ void iq2ktp_small_tile_block(float (&acc)[NH][4], const iq2ktp_small_a & r0, const iq2ktp_small_a & r1,
                                                               const iq2ktp_small_b (&b)[NH], const int * __restrict__ tab) {
    int ci[NH][4] = {};
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        int a0, a1, a2, a3;
        iq2ktp_decode8((c & 1) ? ((uint32_t) r0.q[c >> 1] >> 16) : (r0.q[c >> 1] & 0xFFFF), a0, a2);
        iq2ktp_decode8((c & 1) ? ((uint32_t) r1.q[c >> 1] >> 16) : (r1.q[c >> 1] & 0xFFFF), a1, a3);
        const int sh = 8*(c & 3) + 4*(c >> 2);
        const int s0 = tab[(r0.sc >> sh) & 0xF], s1 = tab[(r1.sc >> sh) & 0xF];
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            int cq[4] = {0, 0, 0, 0};
            iq2ktp_small_mma(cq, a0, a1, a2, a3, b[h].q[c][0], b[h].q[c][1]);
            ci[h][0] += cq[0]*s0; ci[h][1] += cq[1]*s0; ci[h][2] += cq[2]*s1; ci[h][3] += cq[3]*s1;
        }
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        acc[h][0] = fmaf(b[h].d8[0], (float) ci[h][0], acc[h][0]);
        acc[h][1] = fmaf(b[h].d8[1], (float) ci[h][1], acc[h][1]);
        acc[h][2] = fmaf(b[h].d8[0], (float) ci[h][2], acc[h][2]);
        acc[h][3] = fmaf(b[h].d8[1], (float) ci[h][3], acc[h][3]);
    }
}

// NCOLS: ncols rounded up to even (bounds the epilogue loops; stores check ncols). KS: warps per CUDA block.
// s01: src0 row stride in superblocks; s1: dst column stride in floats.
template <int NCOLS, int KS>
static __global__ void __launch_bounds__(32*KS)
iq2ktp_small_mul_mat(const block_iq2_ktp_sb * __restrict__ x, const int4 * __restrict__ yf, float * __restrict__ dst,
                     float * __restrict__ ws, int * __restrict__ counters, const int M, const int nb, const int64_t s01,
                     const int64_t s1, const int ncols, const int nsplit) {
    const int lane = threadIdx.x & 31, wk = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x / nsplit, split = blockIdx.x - tile*nsplit;
    const int row0 = 16*tile;
    const int kb_end = (split + 1)*nb/nsplit;

    __shared__ int tab[16];
    if (threadIdx.x < 16) {
        tab[threadIdx.x] = iq2ktp_scale_values[threadIdx.x];
    }
    __syncthreads();

    const block_iq2_ktp_sb * x0 = x + min(row0 + g,     M - 1)*s01;
    const block_iq2_ktp_sb * x1 = x + min(row0 + g + 8, M - 1)*s01;

    constexpr int NH = NCOLS > 8 ? 2 : 1;   // 8-column halves
    float acc[NH][4] = {};
    iq2ktp_small_a r0, r1;
    iq2ktp_small_b b[NH];
    int kb = split*nb/nsplit + wk;
    if (kb < kb_end) {
        iq2ktp_small_load_a(r0, x0, kb, t);
        iq2ktp_small_load_a(r1, x1, kb, t);
#pragma unroll
        for (int h = 0; h < NH; ++h) iq2ktp_small_load_b(b[h], yf + (size_t) h*nb*(IQ2KTP_SMALL_FRAG_BYTES/16), kb, lane);
    }
    for (; kb < kb_end; kb += KS) {
        iq2ktp_small_tile_block<NH>(acc, r0, r1, b, tab);
        const int kn = kb + KS;
        if (kn < kb_end) {
            iq2ktp_small_load_a(r0, x0, kn, t);
            iq2ktp_small_load_a(r1, x1, kn, t);
#pragma unroll
            for (int h = 0; h < NH; ++h) iq2ktp_small_load_b(b[h], yf + (size_t) h*nb*(IQ2KTP_SMALL_FRAG_BYTES/16), kn, lane);
        }
    }
    const float d0 = __ldg(&x0->d), d1 = __ldg(&x1->d);

    // Sum the KS warps' partial tiles: red[w][row][col].
    __shared__ float red[KS][16][8*NH];
    __shared__ int   is_last;
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        red[wk][g    ][8*h + 2*t] = acc[h][0]*d0; red[wk][g    ][8*h + 2*t + 1] = acc[h][1]*d0;
        red[wk][g + 8][8*h + 2*t] = acc[h][2]*d1; red[wk][g + 8][8*h + 2*t + 1] = acc[h][3]*d1;
    }
    __syncthreads();

    float * wtile = ws + (size_t) tile*nsplit*16*NCOLS;
    for (int i = threadIdx.x; i < 16*NCOLS; i += 32*KS) {
        const int r = i % 16, col = i / 16;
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
            wtile[split*16*NCOLS + i] = s;
        }
    }
    if (nsplit == 1) {
        return;
    }

    // Split-K: the last block of the tile to arrive adds the partials in split order.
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
    for (int i = threadIdx.x; i < 16*NCOLS; i += 32*KS) {
        const int r = i % 16, col = i / 16;
        float s = 0.f;
        for (int sp = 0; sp < nsplit; ++sp) {
            s += __ldcg(wtile + sp*16*NCOLS + i);
        }
        if (row0 + r < M && col < ncols) {
            dst[col*s1 + row0 + r] = s;
        }
    }
}

template <int KS>
static void iq2ktp_small_launch_ks(const block_iq2_ktp_sb * x, const int4 * yf, float * dst, float * ws, int * counters,
                                   const int M, const int nb, const int64_t s01, const int64_t s1, const int ncols,
                                   const int nsplit, cudaStream_t stream) {
    const dim3 grid(((M + 15)/16)*nsplit);
    const dim3 block(32*KS);
    switch ((ncols + 1)/2) {
        case 1:  iq2ktp_small_mul_mat<2, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit); break;
        case 2:  iq2ktp_small_mul_mat<4, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit); break;
        case 3:  iq2ktp_small_mul_mat<6, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit); break;
        case 4:  iq2ktp_small_mul_mat<8, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit); break;
        default: iq2ktp_small_mul_mat<16, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit); break;
    }
}

bool ggml_cuda_should_use_iq2ktp_small(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (src0->type != GGML_TYPE_IQ2_KTP || !ampere_mma_available(cc)) {
        return false;
    }
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] >= 1 && src1->ne[1] <= 16 && ggml_is_matrix(src0) && ggml_is_matrix(src1) &&
        src0->ne[0] % QK_IQ2_KTP_SB == 0 && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        src0->nb[1] % sizeof(block_iq2_ktp_sb) == 0 && src1->nb[1] % sizeof(float) == 0;
}

void ggml_cuda_mul_mat_iq2ktp_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    // GGML_CUDA_IQ2KTP_SPLIT16=1: 9-16 columns as two 8-column products, which the 16-column kernel must match
    // bit for bit (each column is quantized alone and summed in the same order); a check, not a speed option
    static const bool split16 = getenv("GGML_CUDA_IQ2KTP_SPLIT16") != nullptr;
    if (split16 && src1->ne[1] > 8) {
        for (int64_t c0 = 0; c0 < src1->ne[1]; c0 += 8) {
            ggml_tensor s1v = *src1, dv = *dst;
            s1v.ne[1] = dv.ne[1] = std::min<int64_t>(8, src1->ne[1] - c0);
            s1v.data = (char *) src1->data + c0*src1->nb[1];
            dv.data  = (char *) dst->data  + c0*dst->nb[1];
            ggml_cuda_mul_mat_iq2ktp_small(ctx, src0, &s1v, &dv);
        }
        return;
    }

    const int     M     = src0->ne[1];
    const int     K     = src0->ne[0];
    const int     ncols = src1->ne[1];
    const int     nb    = K/QK_K;
    const int64_t s01   = src0->nb[1] / sizeof(block_iq2_ktp_sb);
    const int64_t s1    = dst->nb[1] / sizeof(float);

    const int nh = ncols > 8 ? 2 : 1;
    ggml_cuda_pool_alloc<char> yf(ctx.pool(), (size_t) nh*nb*IQ2KTP_SMALL_FRAG_BYTES);
    iq2ktp_small_quantize<<<dim3(nb, nh), dim3(32, 8), 0, stream>>>((const float *) src1->data, yf.get(), src1->nb[1]/sizeof(float), ncols);

    // Measured on an RTX 4070: KS and split-K barely matter for this ALU-bound kernel (within ~3% across KS 4/8/12
    // and nsplit 1-6); keep the Q2_K kernel's choice.
    const int ks     = nb % 12 == 0 ? 12 : 8;
    const int nsplit = nb >= 40 ? nb/20 : 1;
    const int ntiles = (M + 15)/16;

    ggml_cuda_pool_alloc<float> ws(ctx.pool());
    ggml_cuda_pool_alloc<int>   counters(ctx.pool());
    if (nsplit > 1) {
        ws.alloc((size_t) ntiles*nsplit*16*16);
        counters.alloc(ntiles);
        CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, ntiles*sizeof(int), stream));
    }

    const block_iq2_ktp_sb * x = (const block_iq2_ktp_sb *) src0->data;
    if (ks == 12) {
        iq2ktp_small_launch_ks<12>(x, (const int4 *) yf.get(), (float *) dst->data, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream);
    } else {
        iq2ktp_small_launch_ks< 8>(x, (const int4 *) yf.get(), (float *) dst->data, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream);
    }
}
