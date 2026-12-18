// specexec-hybrid: q8_0 K/V read in place by the MMA kernel (flash_attn_ext_q8_0_load_raw / _dequantize_tile);
// the dispatch is in ggml_cuda_flash_attn_ext_mma_f16 (fattn.cu)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_Q8_0_CASE(256, 256,  2, 8);
DECL_FATTN_MMA_Q8_0_CASE(256, 256,  4, 8);
DECL_FATTN_MMA_Q8_0_CASE(256, 256,  8, 8);
DECL_FATTN_MMA_Q8_0_CASE(256, 256, 32, 2);
