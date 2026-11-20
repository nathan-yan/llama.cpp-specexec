#pragma once

#include "common.cuh"

// Q2_K x F32 matmul for 2..8 src1 columns on int8 tensor cores (Ampere+). See mmq-q2k-small.cu.

bool ggml_cuda_should_use_q2k_small(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_q2k_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
