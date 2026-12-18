#pragma once

// Shared device helpers for GGML_TYPE_IQ2_KTP (layout in ggml-common.h, block_iq2_ktp_sb).

#include "common.cuh"

static __device__ __constant__ int8_t iq2ktp_scale_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// 256-weight block kb of a tensor (rows are whole superblocks, so block kb is block kb%4 of superblock kb/4).
static __device__ __forceinline__ const block_iq2_ktp_sb * iq2ktp_sb(const void * x, const int64_t kb) {
    return (const block_iq2_ktp_sb *) x + kb/4;
}

// The 8 codebook values of a code as two packed int8 words (values 0-3, 4-7). Value i is the byte sum of
// ((code + 4096) * ka^(i+1)) & 0x3f3f3f3f minus 126; the powers are literal (nvcc does not fold a constexpr power).
static __device__ __forceinline__ void iq2ktp_decode8(const uint32_t code, int & lo, int & hi) {
    const uint32_t x = code*0xcbac1fedu + 4096u*0xcbac1fedu;
    const uint32_t y[8] = {x, x*0xcbac1fedu, x*0xc8734169u, x*0xbd2b4535u, x*0xe50c7d11u, x*0x1220d7bdu, x*0x94839cf9u, x*0x58267985u};
    int v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = ggml_cuda_dp4a((int) (y[i] & 0x3f3f3f3fu), 0x01010101, -126);
    }
    lo = __byte_perm(__byte_perm(v[0], v[1], 0x0040), __byte_perm(v[2], v[3], 0x0040), 0x5410);
    hi = __byte_perm(__byte_perm(v[4], v[5], 0x0040), __byte_perm(v[6], v[7], 0x0040), 0x5410);
}

// Sub-scale (iq4k value) of 32-weight group c of block b of a superblock.
static __device__ __forceinline__ int iq2ktp_scale(const block_iq2_ktp_sb * sb, const int b, const int c) {
    return iq2ktp_scale_values[(sb->scales[4*b + (c & 3)] >> 4*(c >> 2)) & 0xF];
}

// TR1K3 (V 1, K 3) / TR2K5 (V 2, K 5), layout in ggml-common.h: superblocks of 1024 weights, {float d; scales[16];
// four 256-weight blocks of (256/V)*K bits}. The state of step t is bits K*t .. K*t+15 of the block's circular bit
// stream (little-endian 32-bit words); value e of the step is the IQ2_KTP codebook value e of the state.
template<int V, int K> struct tr_layout {
    static constexpr int NW = (256 / V) * K / 32;       // 32-bit words per 256-weight block
    static constexpr int SB = 4 + 16 + 4 * NW * 4;      // bytes per superblock
};

// weights 8j .. 8j+7 of 256-weight block b of superblock sb as two packed int8 words
template<int V, int K>
static __device__ __forceinline__ void tr_decode8(const uint8_t * sb, const int b, const int j, int & lo, int & hi) {
    constexpr int NW = tr_layout<V, K>::NW;
    const uint32_t * w = (const uint32_t *) (sb + 20 + b * NW * 4);
    int v8[8];
#pragma unroll
    for (int q = 0; q < 8 / V; ++q) {
        const int t = (8 / V) * j + q, p = K * t, i = p >> 5;
        const uint64_t win = (uint64_t) w[i] | ((uint64_t) w[i + 1 == NW ? 0 : i + 1] << 32);
        uint32_t v = (uint32_t) ((win >> (p & 31)) & 0xFFFF) + 4096u;
#pragma unroll
        for (int e = 0; e < V; ++e) {
            v *= 0xcbac1fedu;
            v8[V * q + e] = ggml_cuda_dp4a((int) (v & 0x3f3f3f3fu), 0x01010101, -126);
        }
    }
    lo = __byte_perm(__byte_perm(v8[0], v8[1], 0x0040), __byte_perm(v8[2], v8[3], 0x0040), 0x5410);
    hi = __byte_perm(__byte_perm(v8[4], v8[5], 0x0040), __byte_perm(v8[6], v8[7], 0x0040), 0x5410);
}

// d * iq4k scale of 32-weight group c of block b
static __device__ __forceinline__ float tr_scale(const uint8_t * sb, const int b, const int c) {
    return *(const float *) sb * iq2ktp_scale_values[(sb[4 + 4*b + (c & 3)] >> 4*(c >> 2)) & 0xF];
}
