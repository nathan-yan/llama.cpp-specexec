#pragma once

#include "common.cuh"

// I-quant (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) x F32 matmul for 2..32 src1 columns on int8 tensor cores
// (Ampere+). See mmq-iq-small.cu.

bool ggml_cuda_should_use_iq_small(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_iq_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
