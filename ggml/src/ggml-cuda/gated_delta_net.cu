#include "gated_delta_net.cuh"
#include "ggml-cuda/common.cuh"

constexpr int gdn_cols_per_warp = 4;

template <int S_v, bool KDA, bool keep_rs_t, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}


// tree mode (ggml_gated_delta_net_tree): one sequence; per token, tree[4*t..] = {in_state, load_stack,
// save_stack, out_slot} picks the starting state and where the result is kept. Same thread layout
// as the chain kernel: a CTA owns some state columns of one head, so the stack slots it writes are
// only read back by itself and no synchronization is needed.
static __device__ __forceinline__ float gdn_load(float x)       { return x; }
static __device__ __forceinline__ float gdn_load(half x)        { return __half2float(x); }
static __device__ __forceinline__ float gdn_load(nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T> static __device__ __forceinline__ T gdn_store(float x);
template <> __device__ __forceinline__ float       gdn_store<float>(float x)       { return x; }
template <> __device__ __forceinline__ half        gdn_store<half>(float x)        { return __float2half(x); }
template <> __device__ __forceinline__ nv_bfloat16 gdn_store<nv_bfloat16>(float x) { return __float2bfloat16(x); }

// T: the type of states_in/states_out (the pool form reads and writes the same pool, any T;
// otherwise states_out is the f32 tail of dst)
template <int S_v, bool KDA, typename T, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, KDA ? 2 : 6)
gated_delta_net_tree_cuda(const float * q,
                          const float * k,
                          const float * v,
                          const float * g,
                          const float * beta,
                          const T *     states_in,
                          const int   * tree,
                          float *       dst,
                          T *           states_out,
                          float *       stack,
                          int64_t       H,
                          int64_t       n_tokens,
                          int64_t       sq1,
                          int64_t       sq2,
                          int64_t       sv1,
                          int64_t       sv2,
                          int64_t       sb1,
                          int64_t       sb2,
                          int64_t       state_in_stride,
                          int64_t       out_stride,
                          const uint3   neqk1_magic,
                          float         scale) {
    const uint32_t h_idx = blockIdx.x;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);

    const int64_t D         = H * S_v * S_v;
    const int64_t head_col  = h_idx * S_v * S_v + col * S_v;   // this thread's column within one state

    float * attn_data = dst + h_idx * S_v;

    float s_shard[rows_per_lane];

    // q8_0 pool, S_v 128: the CTA's columns are one contiguous run of q8_0 blocks (136 B per column), loaded and
    // stored through shared memory with 16-byte accesses instead of each lane's single bytes; same values
    constexpr bool staged = std::is_same<T, block_q8_0>::value && S_v == 128;
    constexpr int max_slab = staged ? 16 * S_v / QK8_0 * (int) sizeof(block_q8_0) : 16;   // bytes, up to 16 columns
    __shared__ int4 slab[max_slab / 16];
    const int cta_cols  = blockDim.y * cols_per_warp;
    const int slab_n    = cta_cols * (S_v / QK8_0) * (int) sizeof(block_q8_0) / 16;
    const int col_local = threadIdx.y * cols_per_warp + col_in_warp;
    const int tid       = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads  = blockDim.x * blockDim.y;
    const int64_t cta_col0 = h_idx * S_v * S_v + (int64_t) (blockIdx.z * blockDim.y) * cols_per_warp * S_v;

    ggml_cuda_pdl_sync();

    for (int t = 0; t < n_tokens; t++) {
        const int4 node = ((const int4 *) tree)[t];

        if (node.x >= 0) {
            if constexpr (staged) {
                const int4 * g = (const int4 *) (states_in + (node.x * state_in_stride + cta_col0) / QK8_0);
                __syncthreads();
                for (int i = tid; i < slab_n; i += nthreads) {
                    slab[i] = g[i];
                }
                __syncthreads();
                const block_q8_0 * src = (const block_q8_0 *) slab + col_local * (S_v / QK8_0);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    s_shard[r] = __half2float(src[i / QK8_0].d) * src[i / QK8_0].qs[i % QK8_0];
                }
            } else if constexpr (std::is_same<T, block_q8_0>::value) {
                // a column is S_v / QK8_0 whole blocks (head_col and the strides are multiples of S_v)
                const block_q8_0 * src = states_in + (node.x * state_in_stride + head_col) / QK8_0;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    s_shard[r] = __half2float(src[i / QK8_0].d) * src[i / QK8_0].qs[i % QK8_0];
                }
            } else if constexpr (std::is_same<T, block_q5_1>::value) {
                const block_q5_1 * src = states_in + (node.x * state_in_stride + head_col) / QK5_1;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i  = r * lanes_per_col + lane_in_col;
                    const int j  = i % QK5_1;
                    const block_q5_1 & blk = src[i / QK5_1];
                    const uint32_t qh = *(const uint32_t *) blk.qh;
                    const int q = ((blk.qs[j % (QK5_1/2)] >> (j < QK5_1/2 ? 0 : 4)) & 0xF) | (((qh >> j) & 1) << 4);
                    const float2 dm = __half22float2(blk.dm);
                    s_shard[r] = dm.x * q + dm.y;
                }
            } else {
                const T * src = states_in + node.x * state_in_stride + head_col;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[r] = gdn_load(src[r * lanes_per_col + lane_in_col]);
                }
            }
        } else if (node.y >= 0) {
            const float * src = stack + node.y * D + head_col;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = src[r * lanes_per_col + lane_in_col];
            }
        }

        const float * q_t = q + t * sq2 + iq1 * sq1;
        const float * k_t = k + t * sq2 + iq1 * sq1;
        const float v_col = v[t * sv2 + h_idx * sv1 + col];

        const int64_t gb_offset = t * sb2 + h_idx * sb1;
        const float beta_val = beta[gb_offset];
        const float * g_t    = g + gb_offset * (KDA ? S_v : 1);

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        float attn_partial = 0.0f;
        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - g_val * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }
        } else {
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }
        }

        const float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);
        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
        }
        attn_data += S_v * H;

        if (node.z >= 0) {
            float * o = stack + node.z * D + head_col;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                o[r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
        if (node.w >= 0) {
            if constexpr (std::is_same<T, block_q8_0>::value) {
                // lane l holds rows r*lanes_per_col + l, so block b is rows r in [b*rpb, (b+1)*rpb) of
                // every lane of the column; its scale is the max over those, reduced across the column's lanes
                static_assert(QK8_0 % lanes_per_col == 0 && S_v % QK8_0 == 0, "q8_0 pool needs whole blocks per column");
                constexpr int rpb = QK8_0 / lanes_per_col;
                if constexpr (staged) {
                    __syncthreads();
                }
                block_q8_0 * o = staged ? (block_q8_0 *) slab + col_local * (S_v / QK8_0)
                                        : states_out + (node.w * out_stride + head_col) / QK8_0;
#pragma unroll
                for (int b = 0; b < S_v / QK8_0; b++) {
                    float amax = 0.0f;
#pragma unroll
                    for (int r = b * rpb; r < (b + 1) * rpb; r++) {
                        amax = fmaxf(amax, fabsf(s_shard[r]));
                    }
                    amax = warp_reduce_max<lanes_per_col>(amax);
                    const float d  = amax / 127.0f;
                    const float id = d > 0.0f ? 1.0f / d : 0.0f;
#pragma unroll
                    for (int r = b * rpb; r < (b + 1) * rpb; r++) {
                        o[b].qs[(r * lanes_per_col + lane_in_col) % QK8_0] = (int8_t) roundf(s_shard[r] * id);
                    }
                    if (lane_in_col == 0) {
                        o[b].d = __float2half(d);
                    }
                }
                if constexpr (staged) {
                    __syncthreads();
                    int4 * g = (int4 *) (states_out + (node.w * out_stride + cta_col0) / QK8_0);
                    for (int i = tid; i < slab_n; i += nthreads) {
                        g[i] = slab[i];
                    }
                }
            } else if constexpr (std::is_same<T, block_q5_1>::value) {
                // as ggml's quantize_f32_q5_1_block, with the block spread over the column's lanes: lane l
                // holds elements l + k*lanes_per_col, so element j and its nibble partner j + 16 are in the
                // same lane (whole qs bytes per lane), and only qh's 32 bits are combined across lanes
                static_assert((QK5_1/2) % lanes_per_col == 0 && S_v % QK5_1 == 0, "q5_1 pool needs whole blocks per column");
                constexpr int rpb  = QK5_1 / lanes_per_col;
                constexpr int half = (QK5_1/2) / lanes_per_col;   // rows between nibble partners
                block_q5_1 * o = states_out + (node.w * out_stride + head_col) / QK5_1;
#pragma unroll
                for (int b = 0; b < S_v / QK5_1; b++) {
                    float mn = s_shard[b * rpb], mx = s_shard[b * rpb];
#pragma unroll
                    for (int r = b * rpb + 1; r < (b + 1) * rpb; r++) {
                        mn = fminf(mn, s_shard[r]);
                        mx = fmaxf(mx, s_shard[r]);
                    }
                    mn = -warp_reduce_max<lanes_per_col>(-mn);
                    mx =  warp_reduce_max<lanes_per_col>(mx);
                    const float d  = (mx - mn) / 31;
                    const float id = d != 0.0f ? 1.0f / d : 0.0f;
                    uint32_t qh = 0;
#pragma unroll
                    for (int r = b * rpb; r < b * rpb + half; r++) {
                        const int j  = (r * lanes_per_col + lane_in_col) % QK5_1;   // < QK5_1/2
                        const int x0 = min(31, (int) ((s_shard[r]        - mn) * id + 0.5f));
                        const int x1 = min(31, (int) ((s_shard[r + half] - mn) * id + 0.5f));
                        o[b].qs[j] = (uint8_t) ((x0 & 0xF) | ((x1 & 0xF) << 4));
                        qh |= (uint32_t) ((x0 >> 4) & 1) << j;
                        qh |= (uint32_t) ((x1 >> 4) & 1) << (j + QK5_1/2);
                    }
#pragma unroll
                    for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
                        qh |= __shfl_xor_sync(0xffffffff, qh, off, lanes_per_col);
                    }
                    if (lane_in_col == 0) {
                        o[b].dm = make_half2(__float2half(d), __float2half(mn));
                        *(uint32_t *) o[b].qh = qh;
                    }
                }
            } else {
                T * o = states_out + node.w * out_stride + head_col;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    o[r * lanes_per_col + lane_in_col] = gdn_store<T>(s_shard[r]);
                }
            }
        }
    }
}

template <bool KDA, typename T>
static void launch_gated_delta_net_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];
    const ggml_tensor * src_tree  = dst->src[6];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_out    = ggml_get_op_params_i32(dst, 1);
    const bool    pool     = ggml_get_op_params_i32(dst, 3) != 0;

    GGML_ASSERT(ggml_are_same_stride(src_q, dst->src[1]));
    GGML_ASSERT(src_q->nb[0] == sizeof(float) && src_v->nb[0] == sizeof(float));

    float * dst_d      = (float *) dst->data;
    float * tail       = dst_d + S_v * H * n_tokens;
    float * stack      = tail + n_out * S_v * S_v * H;
    // pool form: output states go back into the pool (in place), else to the f32 tail of dst
    T *     states_out = pool ? (T *) src_state->data : (T *) tail;
    GGML_ASSERT((pool || std::is_same<T, float>::value));

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    int num_warps = 4;
    while (num_warps > 1 && H*(S_v / (gdn_cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    const dim3 grid_dims(H, 1, (S_v + gdn_cols_per_warp * num_warps - 1) / (gdn_cols_per_warp * num_warps));
    const dim3 block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    // slot stride in elements (q8_0: blocks times QK8_0)
    const int64_t state_stride = (int64_t) (src_state->nb[3] / ggml_type_size(src_state->type)) * ggml_blck_size(src_state->type);

#define GDN_TREE_ARGS \
        (const float *) src_q->data, (const float *) dst->src[1]->data, (const float *) src_v->data, \
        (const float *) src_g->data, (const float *) src_beta->data, (const T *) src_state->data, \
        (const int *) src_tree->data, dst_d, states_out, stack, H, n_tokens, \
        (int64_t) (src_q->nb[1] / sizeof(float)), (int64_t) (src_q->nb[2] / sizeof(float)), \
        (int64_t) (src_v->nb[1] / sizeof(float)), (int64_t) (src_v->nb[2] / sizeof(float)), \
        (int64_t) (src_beta->nb[1] / sizeof(float)), (int64_t) (src_beta->nb[2] / sizeof(float)), \
        state_stride, pool ? state_stride : (int64_t) S_v * S_v * H, \
        init_fastdiv_values(src_q->ne[1]), 1.0f / sqrtf((float) S_v)

    switch (S_v) {
        case 16:  if constexpr (!std::is_same<T, block_q8_0>::value && !std::is_same<T, block_q5_1>::value) { ggml_cuda_kernel_launch(gated_delta_net_tree_cuda<16, KDA, T>, launch_params, GDN_TREE_ARGS); break; }
                  GGML_ABORT("quantized states need S_v >= 32");
        case 32:  ggml_cuda_kernel_launch(gated_delta_net_tree_cuda<32,  KDA, T>, launch_params, GDN_TREE_ARGS); break;
        case 64:  ggml_cuda_kernel_launch(gated_delta_net_tree_cuda<64,  KDA, T>, launch_params, GDN_TREE_ARGS); break;
        case 128: ggml_cuda_kernel_launch(gated_delta_net_tree_cuda<128, KDA, T>, launch_params, GDN_TREE_ARGS); break;
        default:  GGML_ABORT("fatal error");
    }
#undef GDN_TREE_ARGS
}

template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        }
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[6] != nullptr) {
        const bool kda = dst->src[3]->ne[0] == dst->src[2]->ne[0];
        switch (dst->src[5]->type) {
            case GGML_TYPE_F32:  kda ? launch_gated_delta_net_tree<true, float>(ctx, dst)       : launch_gated_delta_net_tree<false, float>(ctx, dst);       break;
            case GGML_TYPE_F16:  kda ? launch_gated_delta_net_tree<true, half>(ctx, dst)        : launch_gated_delta_net_tree<false, half>(ctx, dst);        break;
            case GGML_TYPE_BF16: kda ? launch_gated_delta_net_tree<true, nv_bfloat16>(ctx, dst) : launch_gated_delta_net_tree<false, nv_bfloat16>(ctx, dst); break;
            case GGML_TYPE_Q8_0: kda ? launch_gated_delta_net_tree<true, block_q8_0>(ctx, dst)  : launch_gated_delta_net_tree<false, block_q8_0>(ctx, dst);  break;
            case GGML_TYPE_Q5_1: kda ? launch_gated_delta_net_tree<true, block_q5_1>(ctx, dst)  : launch_gated_delta_net_tree<false, block_q5_1>(ctx, dst);  break;
            default: GGML_ABORT("unsupported state type");
        }
        return;
    }
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
