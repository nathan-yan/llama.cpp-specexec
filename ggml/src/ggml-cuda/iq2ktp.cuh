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
