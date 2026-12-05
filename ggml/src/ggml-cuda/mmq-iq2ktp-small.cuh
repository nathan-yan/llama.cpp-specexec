#pragma once

#include "common.cuh"

// IQ2_KTP x F32 matmul for 1..16 src1 columns on int8 tensor cores (Ampere+). See mmq-iq2ktp-small.cu.

bool ggml_cuda_should_use_iq2ktp_small(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_iq2ktp_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
