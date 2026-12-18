// Q2_K x F32 matmul for 2..8 src1 columns on int8 tensor cores (mma.sync m16n8k32 s8, Ampere+).
//
// At 8 columns the generic MMQ kernel unpacks its Q2_K tile ~5x into shared memory (53 KB per block, one block
// per SM on Ada) and reaches only 200-270 GB/s from DRAM; MMVQ is dp4a-bound above ~2 columns. This kernel keeps
// no weight tile at all: every lane loads its Q2_K words straight into registers and builds the A operand with a
// shift, a mask and an integer multiply by the sub-block scale. On an RTX 4070 it reads the draft model's Q2_K
// matrices at 400-440 GB/s (90-95% of a plain read) at any column count.
//
//   dst[col][row] = sum_k W[row][k] * src1[col][k]
//
// Per Q2_K block (256 weights = 8 k32 chunks c = 4j+s; weight 128j+32s+l is (qs[32j+l] >> 2s) & 3; scales[i] holds
// the scale (low nibble) and min (high nibble) of weights 16i..16i+15):
//   mma 1: A = q*sc. The 4 bytes a lane feeds to A always lie in one 16-weight sub-block, so the scale is one
//          integer multiply (bytes <= 45, no carry).
//   mma 2: A = m broadcast to all 4 bytes (the sub-block min).
//   Both run against the same B (8 columns x 32 int8 activations), int32 C; then per chunk fd += d8*C1, fm += d8*C2
//   and per block acc += d*fd - dmin*fm. Columns >= ncols are zero in B, so the mma is always 8 wide.
//
// mma.m16n8k32 fragments, lane = 4g + t:
//   A a0/a1: rows g / g+8, k 4t..4t+3   <- qs int 8j+t   (bit plane s)
//     a2/a3: rows g / g+8, k 16+4t..    <- qs int 8j+4+t (bit plane s)
//   B b0/b1: column g, k 4t.. / 16+4t..
//   C c0,c1: row g, cols 2t,2t+1; c2,c3: row g+8
//
// Work decomposition: a CUDA block is KS warps on the same 16 rows; warp wk takes Q2_K blocks wk, wk+KS, ... of
// the block's K range, so the block reads KS consecutive Q2_K blocks of each row per step, and the warps' partial
// tiles are summed through shared memory. With nsplit > 1 the K range of a row tile is also split across nsplit
// CUDA blocks: each writes its partial tile to a workspace and the last block to arrive (per-tile counter) adds the
// partials in split order, so the result does not depend on scheduling.

#include "mmq-q2k-small.cuh"

#define Q2K_SMALL_FRAG_BYTES 2304

// src1 is quantized to the q8_1 values (per 32 activations d = amax/127 rounded to half, q = round(x/d)) but in a
// "frag" layout, Q2K_SMALL_FRAG_BYTES per 256 K positions for all 8 columns, so B is read with wide loads:
//   bytes    0..2047: [chunk pair p 0..3][lane 0..31] int4 {b0, b1 of chunk 2p, b0, b1 of chunk 2p+1},
//                     b0 = q[4t..4t+3], b1 = q[16+4t..16+4t+3] of column g
//   bytes 2048..2303: [t 0..3][chunk 0..7][h 0..1] float d of column 2t+h
// (Reading MMVQ's block_q8_1 layout directly cost 5-20%: four scattered loads per chunk.)
// One warp per (Q2_K block of K, k32 chunk, column): grid (nb, 8), block (32, 8).
static __global__ void q2k_small_quantize(const float * __restrict__ x, char * __restrict__ yf, const int64_t ldx, const int ncols) {
    const int kb = blockIdx.x, c = blockIdx.y, col = threadIdx.y, lane = threadIdx.x;
    char * blk = yf + (size_t) kb*Q2K_SMALL_FRAG_BYTES;
    const int hi = lane >= 16, tt = (lane & 15) >> 2, i = lane & 3;   // byte lane = 16*hi + 4*tt + i of the chunk
    const float v = col < ncols ? x[col*ldx + kb*QK_K + 32*c + lane] : 0.f;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    }
    const float d = amax / 127.f;
    const int8_t q = amax == 0.f ? 0 : (int8_t) roundf(v / d);
    blk[(32*(c >> 1) + 4*col + tt)*16 + 8*(c & 1) + 4*hi + i] = q;
    if (lane == 0) {
        ((float *) (blk + 2048))[((col >> 1)*8 + c)*2 + (col & 1)] = __half2float(__float2half(d));
    }
}

struct q2k_small_a {   // one row's Q2_K words held by one lane
    int qs[4];         // qs ints t, 4+t, 8+t, 12+t
    int sc;            // scale/min bytes 4t..4t+3; the 4 lanes of a row share them via shfl
    int dm;            // half2 {d, dmin}
};

struct q2k_small_b {   // one lane's activations for one Q2_K block
    int   q[8][2];
    float d8[8][2];
};

static __device__ __forceinline__ void q2k_small_mma(int (&c)[4], const int a0, const int a1, const int a2, const int a3,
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

static __device__ __forceinline__ void q2k_small_load_a(q2k_small_a & a, const block_q2_K * __restrict__ blk, const int t) {
    const int * p = (const int *) blk;
    a.sc = __ldg(p + t);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a.qs[i] = __ldg(p + 4 + 4*i + t);
    }
    a.dm = __ldg(p + 20);
}

static __device__ __forceinline__ void q2k_small_load_b(q2k_small_b & b, const int4 * __restrict__ yf, const int kb, const int lane) {
    const int4 * blk = yf + (size_t) kb*(Q2K_SMALL_FRAG_BYTES/16);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int4 v = __ldg(blk + 32*p + lane);
        b.q[2*p][0] = v.x; b.q[2*p][1] = v.y; b.q[2*p + 1][0] = v.z; b.q[2*p + 1][1] = v.w;
    }
    const float4 * d = (const float4 *) (blk + 128) + 4*(lane & 3);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float4 v = __ldg(d + p);
        b.d8[2*p][0] = v.x; b.d8[2*p][1] = v.y; b.d8[2*p + 1][0] = v.z; b.d8[2*p + 1][1] = v.w;
    }
}

// One Q2_K block of a 16-row tile (r0: row g, r1: row g+8).
static __device__ __forceinline__ void q2k_small_tile_block(float (&acc)[4], const q2k_small_a & r0, const q2k_small_a & r1, const q2k_small_b & b) {
    const int quad = (threadIdx.x & 31) & ~3;
    int sc0[4], sc1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sc0[i] = __shfl_sync(0xffffffff, r0.sc, quad + i);
        sc1[i] = __shfl_sync(0xffffffff, r1.sc, quad + i);
    }
    float fd[4] = {0.f, 0.f, 0.f, 0.f};
    float fm[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int c  = 4*j + s;           // sub-blocks 2c (k 0..15) and 2c+1 (k 16..31)
            const int sh = 16*(c & 1);
            const int s0 = sc0[c >> 1] >> sh, s1 = sc1[c >> 1] >> sh;   // byte 0: sub-block 2c, byte 1: 2c+1

            const int a0 = ((r0.qs[2*j + 0] >> (2*s)) & 0x03030303) * (s0 & 0xF);
            const int a1 = ((r1.qs[2*j + 0] >> (2*s)) & 0x03030303) * (s1 & 0xF);
            const int a2 = ((r0.qs[2*j + 1] >> (2*s)) & 0x03030303) * ((s0 >> 8) & 0xF);
            const int a3 = ((r1.qs[2*j + 1] >> (2*s)) & 0x03030303) * ((s1 >> 8) & 0xF);
            int cq[4] = {0, 0, 0, 0};
            q2k_small_mma(cq, a0, a1, a2, a3, b.q[c][0], b.q[c][1]);

            const int m0 = ((s0 >>  4) & 0xF) * 0x01010101, m1 = ((s1 >>  4) & 0xF) * 0x01010101;
            const int m2 = ((s0 >> 12) & 0xF) * 0x01010101, m3 = ((s1 >> 12) & 0xF) * 0x01010101;
            int cm[4] = {0, 0, 0, 0};
            q2k_small_mma(cm, m0, m1, m2, m3, b.q[c][0], b.q[c][1]);

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                fd[i] = fmaf(b.d8[c][i & 1], (float) cq[i], fd[i]);
                fm[i] = fmaf(b.d8[c][i & 1], (float) cm[i], fm[i]);
            }
        }
    }
    const float2 dm0 = __half22float2(*(const half2 *) &r0.dm);
    const float2 dm1 = __half22float2(*(const half2 *) &r1.dm);
    acc[0] += dm0.x*fd[0] - dm0.y*fm[0];
    acc[1] += dm0.x*fd[1] - dm0.y*fm[1];
    acc[2] += dm1.x*fd[2] - dm1.y*fm[2];
    acc[3] += dm1.x*fd[3] - dm1.y*fm[3];
}

// NCOLS: ncols rounded up to even (bounds the epilogue loops; stores check ncols). KS: warps per CUDA block.
// s01: src0 row stride in Q2_K blocks; s1: dst column stride in floats.
template <int NCOLS, int KS>
static __global__ void __launch_bounds__(32*KS)
q2k_small_mul_mat(const block_q2_K * __restrict__ x, const int4 * __restrict__ yf, float * __restrict__ dst,
                  float * __restrict__ ws, int * __restrict__ counters, const int M, const int nb, const int64_t s01,
                  const int64_t s1, const int ncols, const int nsplit) {
    const int lane = threadIdx.x & 31, wk = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x / nsplit, split = blockIdx.x - tile*nsplit;
    const int row0 = 16*tile;
    const int kb_end = (split + 1)*nb/nsplit;

    const block_q2_K * x0 = x + min(row0 + g,     M - 1)*s01;
    const block_q2_K * x1 = x + min(row0 + g + 8, M - 1)*s01;

    // Single register buffer: the next block's loads are issued right after the current block's math and ptxas
    // schedules them ahead of it (80 registers -> 24 warps/SM at KS=8). Explicit double buffers (128 registers,
    // 16 warps/SM) and a cp.async shared-memory pipeline were both slower on an RTX 4070.
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    q2k_small_a r0, r1;
    q2k_small_b b;
    int kb = split*nb/nsplit + wk;
    if (kb < kb_end) {
        q2k_small_load_a(r0, x0 + kb, t);
        q2k_small_load_a(r1, x1 + kb, t);
        q2k_small_load_b(b, yf, kb, lane);
    }
    for (; kb < kb_end; kb += KS) {
        q2k_small_tile_block(acc, r0, r1, b);
        const int kn = kb + KS;
        if (kn < kb_end) {
            q2k_small_load_a(r0, x0 + kn, t);
            q2k_small_load_a(r1, x1 + kn, t);
            q2k_small_load_b(b, yf, kn, lane);
        }
    }

    // Sum the KS warps' partial tiles: red[w][row][col].
    __shared__ float red[KS][16][8];
    __shared__ int   is_last;
    red[wk][g    ][2*t] = acc[0]; red[wk][g    ][2*t + 1] = acc[1];
    red[wk][g + 8][2*t] = acc[2]; red[wk][g + 8][2*t + 1] = acc[3];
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
static void q2k_small_launch_ks(const block_q2_K * x, const int4 * yf, float * dst, float * ws, int * counters,
                                const int M, const int nb, const int64_t s01, const int64_t s1, const int ncols,
                                const int nsplit, cudaStream_t stream) {
    const dim3 grid(((M + 15)/16)*nsplit);
    const dim3 block(32*KS);
    switch ((ncols + 1)/2) {
        case 1:  q2k_small_mul_mat<2, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit); break;
        case 2:  q2k_small_mul_mat<4, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit); break;
        case 3:  q2k_small_mul_mat<6, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit); break;
        default: q2k_small_mul_mat<8, KS><<<grid, block, 0, stream>>>(x, yf, dst, ws, counters, M, nb, s01, s1, ncols, nsplit); break;
    }
}

bool ggml_cuda_should_use_q2k_small(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const bool disabled = getenv("GGML_CUDA_NO_Q2K_SMALL") != nullptr;
    if (disabled || !ampere_mma_available(cc)) {
        return false;
    }
    // ne11 == 1 stays on MMVQ (~450 GB/s at one column on an RTX 4070, the same as this kernel).
    return src0->type == GGML_TYPE_Q2_K && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] >= 2 && src1->ne[1] <= 8 && ggml_is_matrix(src0) && ggml_is_matrix(src1) &&
        src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        src0->nb[1] % sizeof(block_q2_K) == 0 && src1->nb[1] % sizeof(float) == 0;
}

void ggml_cuda_mul_mat_q2k_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const int     M     = src0->ne[1];
    const int     K     = src0->ne[0];
    const int     ncols = src1->ne[1];
    const int     nb    = K/QK_K;
    const int64_t s01   = src0->nb[1] / sizeof(block_q2_K);
    const int64_t s1    = dst->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<char> yf(ctx.pool(), (size_t) nb*Q2K_SMALL_FRAG_BYTES);
    q2k_small_quantize<<<dim3(nb, 8), dim3(32, 8), 0, stream>>>((const float *) src1->data, yf.get(), src1->nb[1]/sizeof(float), ncols);

    // Launch configuration, measured on an RTX 4070 (46 SMs):
    //  - KS = 8 warps per block (24 warps/SM at 80 registers), or 12 when 12 divides nb so every warp gets the
    //    same number of Q2_K blocks (5120x6144: 404 vs 388 GB/s).
    //  - nsplit: ~20 Q2_K blocks per CUDA block for long K (K = 17408 -> 3; 5120x17408: 433 vs 391 GB/s, by
    //    breaking up a 2.3-wave grid of 320 tiles).
    const int ks     = nb % 12 == 0 ? 12 : 8;
    const int nsplit = nb >= 40 ? nb/20 : 1;
    const int ntiles = (M + 15)/16;

    ggml_cuda_pool_alloc<float> ws(ctx.pool());
    ggml_cuda_pool_alloc<int>   counters(ctx.pool());
    if (nsplit > 1) {
        ws.alloc((size_t) ntiles*nsplit*16*8);
        counters.alloc(ntiles);
        CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, ntiles*sizeof(int), stream));
    }

    const block_q2_K * x = (const block_q2_K *) src0->data;
    if (ks == 12) {
        q2k_small_launch_ks<12>(x, (const int4 *) yf.get(), (float *) dst->data, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream);
    } else {
        q2k_small_launch_ks< 8>(x, (const int4 *) yf.get(), (float *) dst->data, ws.ptr, counters.ptr, M, nb, s01, s1, ncols, nsplit, stream);
    }
}
