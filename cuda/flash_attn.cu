// Tiled FlashAttention-2 sm_80 kernels (canonical BHSD [B, H, T, hd] layout)
// with strict FP32 online softmax, log-sum-exp saving, varlen `valid_lens[b]`,
// direct StaticKvArena writes on prefill, and split-K q_len=1 rollout fwd/bwd.
//
// Shared memory budgets (all strictly <= 32 KB, fitting inside 48 KB static default
// without requiring cuFuncSetAttribute opt-in):
// - prefill_fwd: 2 * 32 * 64 * 4 = 16 KB (hd <= 64), 2 * 32 * 128 * 4 = 32 KB (hd <= 128), 0 (> 128).
// - prefill_bwd: 4 * 32 * 64 * 4 = 32 KB (hd <= 64), 4 * 16 * 128 * 4 = 32 KB (hd <= 128), 0 (> 128).
// - step_fwd / step_bwd: (32 + 8 * hd) * 4 bytes (~2.1 KB for hd=64, ~4.2 KB for hd=128).

#include "common.cuh"

#define JEPA_FA_BLOCK_THREADS 256
#define JEPA_FA_NUM_WARPS 8
#define JEPA_FA_ROWS_PER_WARP 4
#define JEPA_FA_BLOCK_M (JEPA_FA_NUM_WARPS * JEPA_FA_ROWS_PER_WARP)

namespace {

template <int BLOCK_N, int MAX_HD>
__device__ void flash_attn_prefill_fwd_tiled(
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    int bi,
    int hi,
    int t,
    int h,
    int hd,
    int vlen,
    int is_causal,
    float scale,
    jepa_f16_t* __restrict__ out,
    float* __restrict__ lse,
    float* smem
    JEPA_WEAVE_STATE_PARAM
) {
    enum { HD_CHUNKS = MAX_HD / JEPA_WARP_SIZE };
    float* s_K = smem;
    float* s_V = smem + BLOCK_N * MAX_HD;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int bdim = static_cast<int>(blockDim.x);
    const int q_block_start = static_cast<int>(blockIdx.x) * JEPA_FA_BLOCK_M;

    const size_t bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, t, hd);
    const size_t lse_bh_base = (static_cast<size_t>(bi) * static_cast<size_t>(h) +
                                static_cast<size_t>(hi)) * static_cast<size_t>(t);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    // Uniform fast path when entire query tile is padding.
    if (q_block_start >= vlen) {
        const int q_end = min(q_block_start + JEPA_FA_BLOCK_M, t);
        for (int row = q_block_start + warp_id; row < q_end; row += JEPA_FA_NUM_WARPS) {
            const size_t row_off = bh_base + static_cast<size_t>(row) * static_cast<size_t>(hd);
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                out[row_off + static_cast<size_t>(d)] = zero_bf16;
            }
            if (lane == 0) {
                lse[lse_bh_base + static_cast<size_t>(row)] = JEPA_NEG_INF;
            }
        }
        return;
    }

    float q_reg[JEPA_FA_ROWS_PER_WARP][HD_CHUNKS];
    float o_acc[JEPA_FA_ROWS_PER_WARP][HD_CHUNKS];
    float m_row[JEPA_FA_ROWS_PER_WARP];
    float l_row[JEPA_FA_ROWS_PER_WARP];
    bool valid_row[JEPA_FA_ROWS_PER_WARP];
    int key_end[JEPA_FA_ROWS_PER_WARP];

    JEPA_WEAVE_BEGIN(t_q_load);
    #pragma unroll
    for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
        const int gq = q_block_start + warp_id * JEPA_FA_ROWS_PER_WARP + r;
        const bool is_valid = (gq < vlen);
        valid_row[r] = is_valid;
        key_end[r] = is_valid ? (is_causal ? min(gq + 1, vlen) : vlen) : 0;
        m_row[r] = JEPA_NEG_INF;
        l_row[r] = 0.0f;
        const size_t q_off = bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        #pragma unroll
        for (int c = 0; c < HD_CHUNKS; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            q_reg[r][c] = (is_valid && d < hd) ? jepa_bf16_to_f32(q[q_off + static_cast<size_t>(d)]) : 0.0f;
            o_acc[r][c] = 0.0f;
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_Q_LOAD, t_q_load);

    const int q_block_end_valid = min(q_block_start + JEPA_FA_BLOCK_M, vlen);
    const int k_limit = is_causal ? min(vlen, q_block_end_valid) : vlen;

    for (int k_start = 0; k_start < k_limit; k_start += BLOCK_N) {
        const int tile_keys = min(BLOCK_N, k_limit - k_start);
        const int tile_elems = tile_keys * hd;

        JEPA_WEAVE_BEGIN(t_kv_load);
        for (int idx = tid; idx < tile_elems; idx += bdim) {
            const int j = idx / hd;
            const int d = idx - j * hd;
            const size_t kv_off = bh_base + static_cast<size_t>(k_start + j) * static_cast<size_t>(hd) +
                                  static_cast<size_t>(d);
            s_K[j * MAX_HD + d] = jepa_bf16_to_f32(k[kv_off]);
            s_V[j * MAX_HD + d] = jepa_bf16_to_f32(v[kv_off]);
        }
        __syncthreads();
        JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_KV_TILE_LOAD_SYNC, t_kv_load);

        JEPA_WEAVE_BEGIN(t_qk);
        float s_row[JEPA_FA_ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
            s_row[r] = JEPA_NEG_INF;
        }

        for (int j = 0; j < tile_keys; ++j) {
            float k_val[HD_CHUNKS];
            #pragma unroll
            for (int c = 0; c < HD_CHUNKS; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                k_val[c] = (d < hd) ? s_K[j * MAX_HD + d] : 0.0f;
            }
            const int gk = k_start + j;
            #pragma unroll
            for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < HD_CHUNKS; ++c) {
                    dot += q_reg[r][c] * k_val[c];
                }
                dot = warp_sum(dot) * scale;
                if (lane == j && valid_row[r] && gk < key_end[r]) {
                    s_row[r] = dot;
                }
            }
        }
        JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_QK_DOT, t_qk);

        JEPA_WEAVE_BEGIN(t_sm);
        float p_val[JEPA_FA_ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
            const float m_tile = warp_max(s_row[r]);
            float p_r = 0.0f;
            if (valid_row[r] && m_tile > JEPA_NEG_INF) {
                const float m_new = fmaxf(m_row[r], m_tile);
                const float alpha = (m_row[r] > JEPA_NEG_INF) ? expf(m_row[r] - m_new) : 0.0f;
                p_r = (s_row[r] > JEPA_NEG_INF) ? expf(s_row[r] - m_new) : 0.0f;
                const float l_tile = warp_sum(p_r);
                l_row[r] = l_row[r] * alpha + l_tile;
                m_row[r] = m_new;
                #pragma unroll
                for (int c = 0; c < HD_CHUNKS; ++c) {
                    o_acc[r][c] *= alpha;
                }
            }
            p_val[r] = p_r;
        }
        JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_SOFTMAX_ONLINE, t_sm);

        JEPA_WEAVE_BEGIN(t_pv);
        for (int j = 0; j < tile_keys; ++j) {
            float v_val[HD_CHUNKS];
            #pragma unroll
            for (int c = 0; c < HD_CHUNKS; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                v_val[c] = (d < hd) ? s_V[j * MAX_HD + d] : 0.0f;
            }
            #pragma unroll
            for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
                const float p_j = __shfl_sync(JEPA_FULL_WARP_MASK, p_val[r], j);
                #pragma unroll
                for (int c = 0; c < HD_CHUNKS; ++c) {
                    o_acc[r][c] += p_j * v_val[c];
                }
            }
        }
        JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_PV_ACCUM, t_pv);
        __syncthreads();
    }

    JEPA_WEAVE_BEGIN(t_out);
    #pragma unroll
    for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
        const int gq = q_block_start + warp_id * JEPA_FA_ROWS_PER_WARP + r;
        if (gq >= t) {
            continue;
        }
        const size_t row_off = bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        if (!valid_row[r] || l_row[r] <= 0.0f || m_row[r] <= JEPA_NEG_INF) {
            #pragma unroll
            for (int c = 0; c < HD_CHUNKS; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                if (d < hd) {
                    out[row_off + static_cast<size_t>(d)] = zero_bf16;
                }
            }
            if (lane == 0) {
                lse[lse_bh_base + static_cast<size_t>(gq)] = JEPA_NEG_INF;
            }
            continue;
        }

        const float inv_l = 1.0f / l_row[r];
        #pragma unroll
        for (int c = 0; c < HD_CHUNKS; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            if (d < hd) {
                out[row_off + static_cast<size_t>(d)] = jepa_f32_to_bf16(o_acc[r][c] * inv_l);
            }
        }
        if (lane == 0) {
            lse[lse_bh_base + static_cast<size_t>(gq)] = m_row[r] + logf(l_row[r]);
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_OUT_STORE, t_out);
}

__device__ void flash_attn_prefill_fwd_fallback(
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    int bi,
    int hi,
    int t,
    int h,
    int hd,
    int vlen,
    int is_causal,
    float scale,
    jepa_f16_t* __restrict__ out,
    float* __restrict__ lse
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int q_block_start = static_cast<int>(blockIdx.x) * JEPA_FA_BLOCK_M;
    const int q_end = min(q_block_start + JEPA_FA_BLOCK_M, t);

    const size_t bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, t, hd);
    const size_t lse_bh_base = (static_cast<size_t>(bi) * static_cast<size_t>(h) +
                                static_cast<size_t>(hi)) * static_cast<size_t>(t);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (int gq = q_block_start + warp_id; gq < q_end; gq += JEPA_FA_NUM_WARPS) {
        const size_t q_off = bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        if (gq >= vlen) {
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                out[q_off + static_cast<size_t>(d)] = zero_bf16;
            }
            if (lane == 0) {
                lse[lse_bh_base + static_cast<size_t>(gq)] = JEPA_NEG_INF;
            }
            continue;
        }
        const int key_end = is_causal ? min(gq + 1, vlen) : vlen;
        float m = JEPA_NEG_INF;
        float l = 0.0f;
        for (int j = 0; j < key_end; ++j) {
            const size_t k_off = bh_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
            float dot = 0.0f;
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                dot += jepa_bf16_to_f32(q[q_off + static_cast<size_t>(d)]) *
                       jepa_bf16_to_f32(k[k_off + static_cast<size_t>(d)]);
            }
            const float s = warp_sum(dot) * scale;
            if (s > JEPA_NEG_INF) {
                const float m_new = fmaxf(m, s);
                const float alpha = (m > JEPA_NEG_INF) ? expf(m - m_new) : 0.0f;
                l = l * alpha + expf(s - m_new);
                m = m_new;
            }
        }
        if (lane == 0) {
            lse[lse_bh_base + static_cast<size_t>(gq)] = (l > 0.0f) ? (m + logf(l)) : JEPA_NEG_INF;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d_base = 0; d_base < hd; d_base += JEPA_WARP_SIZE) {
            const int d_out_idx = d_base + lane;
            float acc = 0.0f;
            for (int j = 0; j < key_end; ++j) {
                const size_t k_off = bh_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
                float dot = 0.0f;
                for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                    dot += jepa_bf16_to_f32(q[q_off + static_cast<size_t>(d)]) *
                           jepa_bf16_to_f32(k[k_off + static_cast<size_t>(d)]);
                }
                const float s = warp_sum(dot) * scale;
                const float p = (m > JEPA_NEG_INF && s > JEPA_NEG_INF) ? expf(s - m) : 0.0f;
                if (d_out_idx < hd) {
                    acc += p * jepa_bf16_to_f32(v[k_off + static_cast<size_t>(d_out_idx)]);
                }
            }
            if (d_out_idx < hd) {
                out[q_off + static_cast<size_t>(d_out_idx)] = jepa_f32_to_bf16(acc * inv_l);
            }
        }
    }
}

template <int BLOCK_N, int MAX_HD>
__device__ void flash_attn_prefill_bwd_tiled(
    const jepa_f16_t* __restrict__ d_out,
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    const jepa_f16_t* __restrict__ out,
    const float* __restrict__ lse,
    int bi,
    int hi,
    int t,
    int h,
    int hd,
    int vlen,
    int is_causal,
    int dk_dv_seq_stride,
    float scale,
    jepa_f16_t* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    float* smem
    JEPA_WEAVE_STATE_PARAM
) {
    enum { HD_CHUNKS = MAX_HD / JEPA_WARP_SIZE };
    float* s_K = smem;
    float* s_V = smem + BLOCK_N * MAX_HD;
    float* s_dK = smem + 2 * BLOCK_N * MAX_HD;
    float* s_dV = smem + 3 * BLOCK_N * MAX_HD;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int bdim = static_cast<int>(blockDim.x);
    const int q_block_start = static_cast<int>(blockIdx.x) * JEPA_FA_BLOCK_M;

    const size_t bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, t, hd);
    const size_t dkv_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, dk_dv_seq_stride, hd);
    const size_t lse_bh_base = (static_cast<size_t>(bi) * static_cast<size_t>(h) +
                                static_cast<size_t>(hi)) * static_cast<size_t>(t);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    if (q_block_start >= vlen) {
        const int q_end = min(q_block_start + JEPA_FA_BLOCK_M, t);
        for (int row = q_block_start + warp_id; row < q_end; row += JEPA_FA_NUM_WARPS) {
            const size_t row_off = bh_base + static_cast<size_t>(row) * static_cast<size_t>(hd);
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                d_q[row_off + static_cast<size_t>(d)] = zero_bf16;
            }
        }
        return;
    }

    float q_reg[JEPA_FA_ROWS_PER_WARP][HD_CHUNKS];
    float do_reg[JEPA_FA_ROWS_PER_WARP][HD_CHUNKS];
    float dq_acc[JEPA_FA_ROWS_PER_WARP][HD_CHUNKS];
    float d_row[JEPA_FA_ROWS_PER_WARP];
    float lse_row[JEPA_FA_ROWS_PER_WARP];
    bool valid_row[JEPA_FA_ROWS_PER_WARP];
    int key_end[JEPA_FA_ROWS_PER_WARP];

    #pragma unroll
    for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
        const int gq = q_block_start + warp_id * JEPA_FA_ROWS_PER_WARP + r;
        const bool is_valid = (gq < vlen);
        valid_row[r] = is_valid;
        key_end[r] = is_valid ? (is_causal ? min(gq + 1, vlen) : vlen) : 0;
        lse_row[r] = is_valid ? lse[lse_bh_base + static_cast<size_t>(gq)] : JEPA_NEG_INF;
        const size_t q_off = bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        float d_local = 0.0f;
        #pragma unroll
        for (int c = 0; c < HD_CHUNKS; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            if (is_valid && d < hd) {
                const float qv = jepa_bf16_to_f32(q[q_off + static_cast<size_t>(d)]);
                const float dov = jepa_bf16_to_f32(d_out[q_off + static_cast<size_t>(d)]);
                const float ov = jepa_bf16_to_f32(out[q_off + static_cast<size_t>(d)]);
                q_reg[r][c] = qv;
                do_reg[r][c] = dov;
                d_local += dov * ov;
            } else {
                q_reg[r][c] = 0.0f;
                do_reg[r][c] = 0.0f;
            }
            dq_acc[r][c] = 0.0f;
        }
        d_row[r] = warp_sum(d_local);
    }

    const int q_block_end_valid = min(q_block_start + JEPA_FA_BLOCK_M, vlen);
    const int k_limit = is_causal ? min(vlen, q_block_end_valid) : vlen;

    for (int k_start = 0; k_start < k_limit; k_start += BLOCK_N) {
        const int tile_keys = min(BLOCK_N, k_limit - k_start);
        const int tile_elems = tile_keys * hd;

        JEPA_WEAVE_BEGIN(t_bwd_kv);
        for (int idx = tid; idx < tile_elems; idx += bdim) {
            const int j = idx / hd;
            const int d = idx - j * hd;
            const size_t kv_off = bh_base + static_cast<size_t>(k_start + j) * static_cast<size_t>(hd) +
                                  static_cast<size_t>(d);
            s_K[j * MAX_HD + d] = jepa_bf16_to_f32(k[kv_off]);
            s_V[j * MAX_HD + d] = jepa_bf16_to_f32(v[kv_off]);
            s_dK[j * MAX_HD + d] = 0.0f;
            s_dV[j * MAX_HD + d] = 0.0f;
        }
        __syncthreads();
        JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_BWD, WEAVE_PID_KV_LOAD_SYNC, t_bwd_kv);

        JEPA_WEAVE_BEGIN(t_bwd_ds);
        float p_val[JEPA_FA_ROWS_PER_WARP];
        float ds_val[JEPA_FA_ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
            p_val[r] = 0.0f;
            ds_val[r] = 0.0f;
        }

        for (int j = 0; j < tile_keys; ++j) {
            float k_val[HD_CHUNKS];
            float v_val[HD_CHUNKS];
            #pragma unroll
            for (int c = 0; c < HD_CHUNKS; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                k_val[c] = (d < hd) ? s_K[j * MAX_HD + d] : 0.0f;
                v_val[c] = (d < hd) ? s_V[j * MAX_HD + d] : 0.0f;
            }
            const int gk = k_start + j;
            #pragma unroll
            for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
                float dot = 0.0f;
                float dp = 0.0f;
                #pragma unroll
                for (int c = 0; c < HD_CHUNKS; ++c) {
                    dot += q_reg[r][c] * k_val[c];
                    dp += do_reg[r][c] * v_val[c];
                }
                dot = warp_sum(dot);
                dp = warp_sum(dp);
                if (lane == j && valid_row[r] && gk < key_end[r] && lse_row[r] > JEPA_NEG_INF) {
                    const float p_ij = expf(dot * scale - lse_row[r]);
                    p_val[r] = p_ij;
                    ds_val[r] = p_ij * (dp - d_row[r]) * scale;
                }
            }
        }
        JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_BWD, WEAVE_PID_DS_COMPUTE, t_bwd_ds);

        JEPA_WEAVE_BEGIN(t_bwd_dq);
        for (int j = 0; j < tile_keys; ++j) {
            float p_j[JEPA_FA_ROWS_PER_WARP];
            float ds_j[JEPA_FA_ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
                p_j[r] = __shfl_sync(JEPA_FULL_WARP_MASK, p_val[r], j);
                ds_j[r] = __shfl_sync(JEPA_FULL_WARP_MASK, ds_val[r], j);
            }
            #pragma unroll
            for (int c = 0; c < HD_CHUNKS; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                const float kv = (d < hd) ? s_K[j * MAX_HD + d] : 0.0f;
                float dk_acc = 0.0f;
                float dv_acc = 0.0f;
                #pragma unroll
                for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
                    dq_acc[r][c] += ds_j[r] * kv;
                    dk_acc += ds_j[r] * q_reg[r][c];
                    dv_acc += p_j[r] * do_reg[r][c];
                }
                if (d < hd) {
                    if (dk_acc != 0.0f) {
                        atomicAdd(&s_dK[j * MAX_HD + d], dk_acc);
                    }
                    if (dv_acc != 0.0f) {
                        atomicAdd(&s_dV[j * MAX_HD + d], dv_acc);
                    }
                }
            }
        }
        JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_BWD, WEAVE_PID_DQ_ACCUM, t_bwd_dq);
        __syncthreads();

        JEPA_WEAVE_BEGIN(t_bwd_dkv);
        for (int idx = tid; idx < tile_elems; idx += bdim) {
            const int j = idx / hd;
            const int d = idx - j * hd;
            const size_t g_off = dkv_bh_base +
                                 static_cast<size_t>(k_start + j) * static_cast<size_t>(hd) +
                                 static_cast<size_t>(d);
            const float dk_val = s_dK[j * MAX_HD + d];
            const float dv_val = s_dV[j * MAX_HD + d];
            if (dk_val != 0.0f) {
                atomicAdd(&d_k[g_off], dk_val);
            }
            if (dv_val != 0.0f) {
                atomicAdd(&d_v[g_off], dv_val);
            }
        }
        JEPA_WEAVE_END(WEAVE_KID_FA_PREFILL_BWD, WEAVE_PID_DKV_ACCUM, t_bwd_dkv);
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < JEPA_FA_ROWS_PER_WARP; ++r) {
        const int gq = q_block_start + warp_id * JEPA_FA_ROWS_PER_WARP + r;
        if (gq >= t) {
            continue;
        }
        const size_t row_off = bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        #pragma unroll
        for (int c = 0; c < HD_CHUNKS; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            if (d < hd) {
                d_q[row_off + static_cast<size_t>(d)] =
                    valid_row[r] ? jepa_f32_to_bf16(dq_acc[r][c]) : zero_bf16;
            }
        }
    }
}

__device__ void flash_attn_prefill_bwd_fallback(
    const jepa_f16_t* __restrict__ d_out,
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    const jepa_f16_t* __restrict__ out,
    const float* __restrict__ lse,
    int bi,
    int hi,
    int t,
    int h,
    int hd,
    int vlen,
    int is_causal,
    int dk_dv_seq_stride,
    float scale,
    jepa_f16_t* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int q_block_start = static_cast<int>(blockIdx.x) * JEPA_FA_BLOCK_M;
    const int q_end = min(q_block_start + JEPA_FA_BLOCK_M, t);

    const size_t bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, t, hd);
    const size_t dkv_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, dk_dv_seq_stride, hd);
    const size_t lse_bh_base = (static_cast<size_t>(bi) * static_cast<size_t>(h) +
                                static_cast<size_t>(hi)) * static_cast<size_t>(t);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (int gq = q_block_start + warp_id; gq < q_end; gq += JEPA_FA_NUM_WARPS) {
        const size_t q_off = bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        const float lse_i = lse[lse_bh_base + static_cast<size_t>(gq)];
        if (gq >= vlen || lse_i <= JEPA_NEG_INF) {
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                d_q[q_off + static_cast<size_t>(d)] = zero_bf16;
            }
            continue;
        }
        const int key_end = is_causal ? min(gq + 1, vlen) : vlen;
        float d_local = 0.0f;
        for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
            d_local += jepa_bf16_to_f32(d_out[q_off + static_cast<size_t>(d)]) *
                       jepa_bf16_to_f32(out[q_off + static_cast<size_t>(d)]);
        }
        const float d_i = warp_sum(d_local);

        // Pass 1: accumulate d_k and d_v via FP32 atomicAdd.
        for (int j = 0; j < key_end; ++j) {
            const size_t k_off = bh_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
            const size_t dkv_off = dkv_bh_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
            float dot = 0.0f;
            float dp = 0.0f;
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                dot += jepa_bf16_to_f32(q[q_off + static_cast<size_t>(d)]) *
                       jepa_bf16_to_f32(k[k_off + static_cast<size_t>(d)]);
                dp += jepa_bf16_to_f32(d_out[q_off + static_cast<size_t>(d)]) *
                      jepa_bf16_to_f32(v[k_off + static_cast<size_t>(d)]);
            }
            const float p_ij = expf(warp_sum(dot) * scale - lse_i);
            const float ds_ij = p_ij * (warp_sum(dp) - d_i) * scale;
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                const float dv_inc = p_ij * jepa_bf16_to_f32(d_out[q_off + static_cast<size_t>(d)]);
                const float dk_inc = ds_ij * jepa_bf16_to_f32(q[q_off + static_cast<size_t>(d)]);
                if (dv_inc != 0.0f) {
                    atomicAdd(&d_v[dkv_off + static_cast<size_t>(d)], dv_inc);
                }
                if (dk_inc != 0.0f) {
                    atomicAdd(&d_k[dkv_off + static_cast<size_t>(d)], dk_inc);
                }
            }
        }

        // Pass 2: compute d_q in registers without needing an FP32 d_q workspace.
        for (int d_base = 0; d_base < hd; d_base += JEPA_WARP_SIZE) {
            const int d_out_idx = d_base + lane;
            float dq_acc = 0.0f;
            for (int j = 0; j < key_end; ++j) {
                const size_t k_off = bh_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
                float dot = 0.0f;
                float dp = 0.0f;
                for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                    dot += jepa_bf16_to_f32(q[q_off + static_cast<size_t>(d)]) *
                           jepa_bf16_to_f32(k[k_off + static_cast<size_t>(d)]);
                    dp += jepa_bf16_to_f32(d_out[q_off + static_cast<size_t>(d)]) *
                          jepa_bf16_to_f32(v[k_off + static_cast<size_t>(d)]);
                }
                const float p_ij = expf(warp_sum(dot) * scale - lse_i);
                const float ds_ij = p_ij * (warp_sum(dp) - d_i) * scale;
                if (d_out_idx < hd) {
                    dq_acc += ds_ij * jepa_bf16_to_f32(k[k_off + static_cast<size_t>(d_out_idx)]);
                }
            }
            if (d_out_idx < hd) {
                d_q[q_off + static_cast<size_t>(d_out_idx)] = jepa_f32_to_bf16(dq_acc);
            }
        }
    }
}

}  // namespace

// Grid: (ceil(t / 32), h, b), Block: (256, 1, 1).
// Dynamic smem bytes:
//   hd <= 64  -> 2 * 32 * 64 * 4  = 16384
//   hd <= 128 -> 2 * 32 * 128 * 4 = 32768
//   hd > 128  -> 0
// `valid_lens` (const int [B]): optional; nullptr treats all rows as length `t`.
// `k_cache`, `v_cache` (BF16 [B, H, cache_cap, hd]): optional; when both non-null,
// writes valid K/V [0..valid_len] and zeros [valid_len..t].
extern "C" __global__ void flash_attn_prefill_fwd_kernel(
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    int b,
    int t,
    int h,
    int hd,
    int is_causal,
    const int* __restrict__ valid_lens,
    int cache_cap,
    jepa_f16_t* __restrict__ k_cache,
    jepa_f16_t* __restrict__ v_cache,
    float scale,
    jepa_f16_t* __restrict__ out,
    float* __restrict__ lse
    JEPA_WEAVE_PARAMS
) {
    if (b <= 0 || t <= 0 || h <= 0 || hd <= 0) {
        return;
    }
    const int bi = static_cast<int>(blockIdx.z);
    const int hi = static_cast<int>(blockIdx.y);
    if (bi >= b || hi >= h) {
        return;
    }
    JEPA_WEAVE_INIT();
    const int raw_vlen = (valid_lens != nullptr) ? valid_lens[bi] : t;
    const int vlen = min(max(raw_vlen, 0), t);

    if (k_cache != nullptr && v_cache != nullptr) {
        if (cache_cap < t) {
            return;
        }
        const int q_block_start = static_cast<int>(blockIdx.x) * JEPA_FA_BLOCK_M;
        const int q_end = min(q_block_start + JEPA_FA_BLOCK_M, t);
        if (q_block_start < q_end) {
            const int count = (q_end - q_block_start) * hd;
            const size_t src_bh = JEPA_IDX_BHSD(bi, hi, 0, 0, h, t, hd);
            const size_t dst_bh = JEPA_IDX_BHSD(bi, hi, 0, 0, h, cache_cap, hd);
            const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);
            for (int idx = static_cast<int>(threadIdx.x); idx < count; idx += static_cast<int>(blockDim.x)) {
                const int row_local = idx / hd;
                const int d = idx - row_local * hd;
                const int row = q_block_start + row_local;
                const size_t c_off = dst_bh + static_cast<size_t>(row) * static_cast<size_t>(hd) +
                                     static_cast<size_t>(d);
                if (row < vlen) {
                    const size_t s_off = src_bh + static_cast<size_t>(row) * static_cast<size_t>(hd) +
                                         static_cast<size_t>(d);
                    k_cache[c_off] = k[s_off];
                    v_cache[c_off] = v[s_off];
                } else {
                    k_cache[c_off] = zero_bf16;
                    v_cache[c_off] = zero_bf16;
                }
            }
            __syncthreads();
        }
    }

    extern __shared__ float smem[];
    if (hd <= 64) {
        flash_attn_prefill_fwd_tiled<32, 64>(q, k, v, bi, hi, t, h, hd, vlen, is_causal, scale, out, lse, smem JEPA_WEAVE_STATE_ARG);
    } else if (hd <= 128) {
        flash_attn_prefill_fwd_tiled<32, 128>(q, k, v, bi, hi, t, h, hd, vlen, is_causal, scale, out, lse, smem JEPA_WEAVE_STATE_ARG);
    } else {
        flash_attn_prefill_fwd_fallback(q, k, v, bi, hi, t, h, hd, vlen, is_causal, scale, out, lse);
    }
}

// Grid: (ceil(t / 32), h, b), Block: (256, 1, 1).
// Dynamic smem bytes:
//   hd <= 64  -> 4 * 32 * 64 * 4  = 32768
//   hd <= 128 -> 4 * 16 * 128 * 4 = 32768
//   hd > 128  -> 0
// `d_q` (BF16 [B, H, T, hd]) is overwritten (=; 0 on pad rows).
// `d_k`, `d_v` (FP32 [B, H, dk_dv_seq_stride, hd]) are accumulated (+= via atomicAdd).
// Pass dk_dv_seq_stride == t for packed tensors or cache_cap for StaticKvArena slices.
extern "C" __global__ void flash_attn_prefill_bwd_kernel(
    const jepa_f16_t* __restrict__ d_out,
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    const jepa_f16_t* __restrict__ out,
    const float* __restrict__ lse,
    int b,
    int t,
    int h,
    int hd,
    int is_causal,
    const int* __restrict__ valid_lens,
    int dk_dv_seq_stride,
    float scale,
    jepa_f16_t* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v
    JEPA_WEAVE_PARAMS
) {
    if (b <= 0 || t <= 0 || h <= 0 || hd <= 0 || dk_dv_seq_stride < t) {
        return;
    }
    const int bi = static_cast<int>(blockIdx.z);
    const int hi = static_cast<int>(blockIdx.y);
    if (bi >= b || hi >= h) {
        return;
    }
    JEPA_WEAVE_INIT();
    const int raw_vlen = (valid_lens != nullptr) ? valid_lens[bi] : t;
    const int vlen = min(max(raw_vlen, 0), t);

    extern __shared__ float smem[];
    if (hd <= 64) {
        flash_attn_prefill_bwd_tiled<32, 64>(
            d_out, q, k, v, out, lse, bi, hi, t, h, hd, vlen, is_causal, dk_dv_seq_stride, scale, d_q, d_k, d_v, smem JEPA_WEAVE_STATE_ARG
        );
    } else if (hd <= 128) {
        flash_attn_prefill_bwd_tiled<16, 128>(
            d_out, q, k, v, out, lse, bi, hi, t, h, hd, vlen, is_causal, dk_dv_seq_stride, scale, d_q, d_k, d_v, smem JEPA_WEAVE_STATE_ARG
        );
    } else {
        flash_attn_prefill_bwd_fallback(
            d_out, q, k, v, out, lse, bi, hi, t, h, hd, vlen, is_causal, dk_dv_seq_stride, scale, d_q, d_k, d_v
        );
    }
}

// Single-step (q_len = 1) rollout forward over StaticKvArena [B, H, cache_cap, hd].
// Grid: (num_splits, h, b), Block: (256, 1, 1).
// Dynamic smem bytes: (JEPA_MAX_WARPS_PER_BLOCK + JEPA_FA_NUM_WARPS * hd) * sizeof(float).
// - When num_splits == 1: writes final `out_step` (BF16) and `lse_step` (FP32) directly,
//   and if `k_step`/`v_step` are non-null (and row is active), writes them to slot `pos`.
// - When num_splits > 1: `k_step`/`v_step` MUST be nullptr (enforced by cuda.rs to avoid
//   cross-block races); writes normalized `partial_out [B, H, num_splits, hd]` (FP32) and
//   `partial_lse [B, H, num_splits]` (FP32), merged by flash_attn_step_fwd_reduce_kernel.
// - `active` (const int [B]): optional; active[b] == 0 skips cache write and emits 0 / -inf.
extern "C" __global__ void flash_attn_step_fwd_kernel(
    const jepa_f16_t* __restrict__ q_step,
    const jepa_f16_t* __restrict__ k_step,
    const jepa_f16_t* __restrict__ v_step,
    jepa_f16_t* __restrict__ k_cache,
    jepa_f16_t* __restrict__ v_cache,
    const int* __restrict__ pos_offsets,
    const int* __restrict__ active,
    int b,
    int cache_cap,
    int h,
    int hd,
    int num_splits,
    float scale,
    jepa_f16_t* __restrict__ out_step,
    float* __restrict__ lse_step,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse
    JEPA_WEAVE_PARAMS
) {
    if (b <= 0 || cache_cap <= 0 || h <= 0 || hd <= 0 || num_splits <= 0) {
        return;
    }
    const int split_idx = static_cast<int>(blockIdx.x);
    const int hi = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    if (split_idx >= num_splits || hi >= h || bi >= b) {
        return;
    }
    JEPA_WEAVE_INIT();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & (JEPA_WARP_SIZE - 1);

    const bool is_active = (active == nullptr) || (active[bi] != 0);
    const int pos = pos_offsets[bi];
    const bool valid_pos = (pos >= 0 && pos < cache_cap);

    const size_t bh = static_cast<size_t>(bi) * static_cast<size_t>(h) + static_cast<size_t>(hi);
    const size_t q_off = bh * static_cast<size_t>(hd);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    if (!is_active || !valid_pos) {
        if (num_splits == 1) {
            for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
                out_step[q_off + static_cast<size_t>(d)] = zero_bf16;
            }
            if (tid == 0) {
                lse_step[bh] = JEPA_NEG_INF;
            }
        } else {
            const size_t p_off = (bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)) *
                                 static_cast<size_t>(hd);
            for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
                partial_out[p_off + static_cast<size_t>(d)] = 0.0f;
            }
            if (tid == 0) {
                partial_lse[bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)] = JEPA_NEG_INF;
            }
        }
        return;
    }

    const size_t c_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, cache_cap, hd);
    if (num_splits == 1 && k_step != nullptr && v_step != nullptr) {
        const size_t slot_off = c_base + static_cast<size_t>(pos) * static_cast<size_t>(hd);
        for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
            k_cache[slot_off + static_cast<size_t>(d)] = k_step[q_off + static_cast<size_t>(d)];
            v_cache[slot_off + static_cast<size_t>(d)] = v_step[q_off + static_cast<size_t>(d)];
        }
        __syncthreads();
    }

    const int total_keys = pos + 1;
    const int keys_per_split = (total_keys + num_splits - 1) / num_splits;
    const int split_start = split_idx * keys_per_split;
    const int split_end = min(split_start + keys_per_split, total_keys);

    if (split_start >= split_end) {
        if (num_splits > 1) {
            const size_t p_off = (bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)) *
                                 static_cast<size_t>(hd);
            for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
                partial_out[p_off + static_cast<size_t>(d)] = 0.0f;
            }
            if (tid == 0) {
                partial_lse[bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)] = JEPA_NEG_INF;
            }
        }
        return;
    }

    extern __shared__ float smem[];
    float* s_m = smem;                                       // [JEPA_FA_NUM_WARPS]
    float* s_l = smem + JEPA_FA_NUM_WARPS;                   // [JEPA_FA_NUM_WARPS]
    float* s_o = smem + JEPA_MAX_WARPS_PER_BLOCK;            // [JEPA_FA_NUM_WARPS * hd]
    float* w_o = s_o + static_cast<size_t>(warp_id) * static_cast<size_t>(hd);

    float m_w = JEPA_NEG_INF;
    float l_w = 0.0f;
    JEPA_WEAVE_BEGIN(t_sf_scan);

    if (hd <= 128) {
        float q_reg[4];
        float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            q_reg[c] = (d < hd) ? (jepa_bf16_to_f32(q_step[q_off + static_cast<size_t>(d)]) * scale) : 0.0f;
        }
        for (int j = split_start + warp_id; j < split_end; j += JEPA_FA_NUM_WARPS) {
            const size_t k_off = c_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                if (d < hd) {
                    dot += q_reg[c] * jepa_bf16_to_f32(k_cache[k_off + static_cast<size_t>(d)]);
                }
            }
            const float s = warp_sum(dot);
            if (s > JEPA_NEG_INF) {
                const float m_new = fmaxf(m_w, s);
                const float alpha = (m_w > JEPA_NEG_INF) ? expf(m_w - m_new) : 0.0f;
                const float p = expf(s - m_new);
                l_w = l_w * alpha + p;
                m_w = m_new;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int d = lane + c * JEPA_WARP_SIZE;
                    if (d < hd) {
                        o_reg[c] = o_reg[c] * alpha + p * jepa_bf16_to_f32(v_cache[k_off + static_cast<size_t>(d)]);
                    }
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            if (d < hd) {
                w_o[d] = o_reg[c];
            }
        }
    } else {
        for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
            w_o[d] = 0.0f;
        }
        for (int j = split_start + warp_id; j < split_end; j += JEPA_FA_NUM_WARPS) {
            const size_t k_off = c_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
            float dot = 0.0f;
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                dot += jepa_bf16_to_f32(q_step[q_off + static_cast<size_t>(d)]) * scale *
                       jepa_bf16_to_f32(k_cache[k_off + static_cast<size_t>(d)]);
            }
            const float s = warp_sum(dot);
            if (s > JEPA_NEG_INF) {
                const float m_new = fmaxf(m_w, s);
                const float alpha = (m_w > JEPA_NEG_INF) ? expf(m_w - m_new) : 0.0f;
                const float p = expf(s - m_new);
                l_w = l_w * alpha + p;
                m_w = m_new;
                for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                    w_o[d] = w_o[d] * alpha + p * jepa_bf16_to_f32(v_cache[k_off + static_cast<size_t>(d)]);
                }
            }
        }
    }

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    __syncthreads();
    JEPA_WEAVE_END(WEAVE_KID_FA_STEP_SPLITK, WEAVE_PID_SPLITK_SCAN, t_sf_scan);

    JEPA_WEAVE_BEGIN(t_sf_red);
    float m_block = JEPA_NEG_INF;
    float w_scale[JEPA_FA_NUM_WARPS];
    float l_block = 0.0f;
    #pragma unroll
    for (int w = 0; w < JEPA_FA_NUM_WARPS; ++w) {
        m_block = fmaxf(m_block, s_m[w]);
    }
    if (m_block <= JEPA_NEG_INF) {
        if (num_splits == 1) {
            for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
                out_step[q_off + static_cast<size_t>(d)] = zero_bf16;
            }
            if (tid == 0) {
                lse_step[bh] = JEPA_NEG_INF;
            }
        } else {
            const size_t p_off = (bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)) *
                                 static_cast<size_t>(hd);
            for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
                partial_out[p_off + static_cast<size_t>(d)] = 0.0f;
            }
            if (tid == 0) {
                partial_lse[bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)] = JEPA_NEG_INF;
            }
        }
        return;
    }

    #pragma unroll
    for (int w = 0; w < JEPA_FA_NUM_WARPS; ++w) {
        const float ws = (s_m[w] > JEPA_NEG_INF && s_l[w] > 0.0f) ? expf(s_m[w] - m_block) : 0.0f;
        w_scale[w] = ws;
        l_block += s_l[w] * ws;
    }
    const float inv_l = (l_block > 0.0f) ? (1.0f / l_block) : 0.0f;
    const float lse_val = (l_block > 0.0f) ? (m_block + logf(l_block)) : JEPA_NEG_INF;

    if (num_splits == 1) {
        for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < JEPA_FA_NUM_WARPS; ++w) {
                acc += s_o[static_cast<size_t>(w) * static_cast<size_t>(hd) + static_cast<size_t>(d)] * w_scale[w];
            }
            out_step[q_off + static_cast<size_t>(d)] = jepa_f32_to_bf16(acc * inv_l);
        }
        if (tid == 0) {
            lse_step[bh] = lse_val;
        }
    } else {
        const size_t p_off = (bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)) *
                             static_cast<size_t>(hd);
        for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < JEPA_FA_NUM_WARPS; ++w) {
                acc += s_o[static_cast<size_t>(w) * static_cast<size_t>(hd) + static_cast<size_t>(d)] * w_scale[w];
            }
            partial_out[p_off + static_cast<size_t>(d)] = acc * inv_l;
        }
        if (tid == 0) {
            partial_lse[bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)] = lse_val;
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_FA_STEP_SPLITK, WEAVE_PID_SPLITK_REDUCE, t_sf_red);
}

// Split-K LSE merge for flash_attn_step_fwd_kernel when num_splits > 1.
// Grid: (1, h, b), Block: (128, 1, 1).
extern "C" __global__ void flash_attn_step_fwd_reduce_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    const int* __restrict__ active,
    int b,
    int h,
    int hd,
    int num_splits,
    jepa_f16_t* __restrict__ out_step,
    float* __restrict__ lse_step
) {
    if (b <= 0 || h <= 0 || hd <= 0 || num_splits <= 0) {
        return;
    }
    const int hi = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    if (hi >= h || bi >= b) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const size_t bh = static_cast<size_t>(bi) * static_cast<size_t>(h) + static_cast<size_t>(hi);
    const size_t out_off = bh * static_cast<size_t>(hd);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    if (active != nullptr && active[bi] == 0) {
        for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
            out_step[out_off + static_cast<size_t>(d)] = zero_bf16;
        }
        if (tid == 0) {
            lse_step[bh] = JEPA_NEG_INF;
        }
        return;
    }

    const size_t lse_base = bh * static_cast<size_t>(num_splits);
    float m_all = JEPA_NEG_INF;
    for (int s = 0; s < num_splits; ++s) {
        m_all = fmaxf(m_all, partial_lse[lse_base + static_cast<size_t>(s)]);
    }
    if (m_all <= JEPA_NEG_INF) {
        for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
            out_step[out_off + static_cast<size_t>(d)] = zero_bf16;
        }
        if (tid == 0) {
            lse_step[bh] = JEPA_NEG_INF;
        }
        return;
    }

    float l_all = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float lse_s = partial_lse[lse_base + static_cast<size_t>(s)];
        if (lse_s > JEPA_NEG_INF) {
            l_all += expf(lse_s - m_all);
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    if (tid == 0) {
        lse_step[bh] = (l_all > 0.0f) ? (m_all + logf(l_all)) : JEPA_NEG_INF;
    }

    for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float lse_s = partial_lse[lse_base + static_cast<size_t>(s)];
            if (lse_s > JEPA_NEG_INF) {
                const float w_s = expf(lse_s - m_all);
                const size_t p_off = (lse_base + static_cast<size_t>(s)) * static_cast<size_t>(hd) +
                                     static_cast<size_t>(d);
                acc += partial_out[p_off] * w_s;
            }
        }
        out_step[out_off + static_cast<size_t>(d)] = jepa_f32_to_bf16(acc * inv_l);
    }
}

// Single-step (q_len = 1) split-K backward over StaticKvArena [B, H, cache_cap, hd].
// Grid: (num_splits, h, b), Block: (256, 1, 1).
// Dynamic smem bytes: (JEPA_MAX_WARPS_PER_BLOCK + JEPA_FA_NUM_WARPS * hd) * sizeof(float).
// Splits partition keys [0..=pos] into pairwise-disjoint ranges, and warps stride
// keys within each range, so d_k_cache / d_v_cache FP32 (+=) updates are race-free
// without atomics.
// - When num_splits == 1: overwrites BF16 `d_q_step` directly.
// - When num_splits > 1: writes FP32 `d_q_partial [B, H, num_splits, hd]`, summed by
//   flash_attn_step_bwd_reduce_kernel.
// - Inactive rows (active[b] == 0) leave d_k_cache/d_v_cache untouched and emit 0.
extern "C" __global__ void flash_attn_step_bwd_kernel(
    const jepa_f16_t* __restrict__ d_out_step,
    const jepa_f16_t* __restrict__ q_step,
    const jepa_f16_t* __restrict__ k_cache,
    const jepa_f16_t* __restrict__ v_cache,
    const jepa_f16_t* __restrict__ out_step,
    const float* __restrict__ lse_step,
    const int* __restrict__ pos_offsets,
    const int* __restrict__ active,
    int b,
    int cache_cap,
    int h,
    int hd,
    int num_splits,
    float scale,
    jepa_f16_t* __restrict__ d_q_step,
    float* __restrict__ d_q_partial,
    float* __restrict__ d_k_cache,
    float* __restrict__ d_v_cache
    JEPA_WEAVE_PARAMS
) {
    if (b <= 0 || cache_cap <= 0 || h <= 0 || hd <= 0 || num_splits <= 0) {
        return;
    }
    const int split_idx = static_cast<int>(blockIdx.x);
    const int hi = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    if (split_idx >= num_splits || hi >= h || bi >= b) {
        return;
    }
    JEPA_WEAVE_INIT();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & (JEPA_WARP_SIZE - 1);

    const size_t bh = static_cast<size_t>(bi) * static_cast<size_t>(h) + static_cast<size_t>(hi);
    const size_t q_off = bh * static_cast<size_t>(hd);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    const bool is_active = (active == nullptr) || (active[bi] != 0);
    const int pos = pos_offsets[bi];
    const bool valid_pos = (pos >= 0 && pos < cache_cap);
    const float lse_i = lse_step[bh];

    if (!is_active || !valid_pos || lse_i <= JEPA_NEG_INF) {
        if (num_splits == 1) {
            for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
                d_q_step[q_off + static_cast<size_t>(d)] = zero_bf16;
            }
        } else {
            const size_t p_off = (bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)) *
                                 static_cast<size_t>(hd);
            for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
                d_q_partial[p_off + static_cast<size_t>(d)] = 0.0f;
            }
        }
        return;
    }

    const int total_keys = pos + 1;
    const int keys_per_split = (total_keys + num_splits - 1) / num_splits;
    const int split_start = split_idx * keys_per_split;
    const int split_end = min(split_start + keys_per_split, total_keys);

    if (split_start >= split_end) {
        if (num_splits > 1) {
            const size_t p_off = (bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)) *
                                 static_cast<size_t>(hd);
            for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
                d_q_partial[p_off + static_cast<size_t>(d)] = 0.0f;
            }
        }
        return;
    }

    extern __shared__ float smem[];
    float* s_red = smem;                                     // [JEPA_MAX_WARPS_PER_BLOCK]
    float* s_dq = smem + JEPA_MAX_WARPS_PER_BLOCK;           // [JEPA_FA_NUM_WARPS * hd]
    float* w_dq = s_dq + static_cast<size_t>(warp_id) * static_cast<size_t>(hd);

    float d_local = 0.0f;
    for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
        d_local += jepa_bf16_to_f32(d_out_step[q_off + static_cast<size_t>(d)]) *
                   jepa_bf16_to_f32(out_step[q_off + static_cast<size_t>(d)]);
    }
    const float d_i = block_sum(d_local, s_red);

    const size_t c_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, cache_cap, hd);
    JEPA_WEAVE_BEGIN(t_sb_scan);

    if (hd <= 128) {
        float q_reg[4];
        float do_reg[4];
        float dq_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            if (d < hd) {
                q_reg[c] = jepa_bf16_to_f32(q_step[q_off + static_cast<size_t>(d)]);
                do_reg[c] = jepa_bf16_to_f32(d_out_step[q_off + static_cast<size_t>(d)]);
            } else {
                q_reg[c] = 0.0f;
                do_reg[c] = 0.0f;
            }
        }
        for (int j = split_start + warp_id; j < split_end; j += JEPA_FA_NUM_WARPS) {
            const size_t k_off = c_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
            float dot = 0.0f;
            float dp = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                if (d < hd) {
                    dot += q_reg[c] * jepa_bf16_to_f32(k_cache[k_off + static_cast<size_t>(d)]);
                    dp += do_reg[c] * jepa_bf16_to_f32(v_cache[k_off + static_cast<size_t>(d)]);
                }
            }
            const float p_ij = expf(warp_sum(dot) * scale - lse_i);
            const float ds_ij = p_ij * (warp_sum(dp) - d_i) * scale;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                if (d < hd) {
                    const float kv = jepa_bf16_to_f32(k_cache[k_off + static_cast<size_t>(d)]);
                    dq_reg[c] += ds_ij * kv;
                    d_v_cache[k_off + static_cast<size_t>(d)] += p_ij * do_reg[c];
                    d_k_cache[k_off + static_cast<size_t>(d)] += ds_ij * q_reg[c];
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            if (d < hd) {
                w_dq[d] = dq_reg[c];
            }
        }
    } else {
        for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
            w_dq[d] = 0.0f;
        }
        for (int j = split_start + warp_id; j < split_end; j += JEPA_FA_NUM_WARPS) {
            const size_t k_off = c_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
            float dot = 0.0f;
            float dp = 0.0f;
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                dot += jepa_bf16_to_f32(q_step[q_off + static_cast<size_t>(d)]) *
                       jepa_bf16_to_f32(k_cache[k_off + static_cast<size_t>(d)]);
                dp += jepa_bf16_to_f32(d_out_step[q_off + static_cast<size_t>(d)]) *
                      jepa_bf16_to_f32(v_cache[k_off + static_cast<size_t>(d)]);
            }
            const float p_ij = expf(warp_sum(dot) * scale - lse_i);
            const float ds_ij = p_ij * (warp_sum(dp) - d_i) * scale;
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                const float qv = jepa_bf16_to_f32(q_step[q_off + static_cast<size_t>(d)]);
                const float dov = jepa_bf16_to_f32(d_out_step[q_off + static_cast<size_t>(d)]);
                const float kv = jepa_bf16_to_f32(k_cache[k_off + static_cast<size_t>(d)]);
                w_dq[d] += ds_ij * kv;
                d_v_cache[k_off + static_cast<size_t>(d)] += p_ij * dov;
                d_k_cache[k_off + static_cast<size_t>(d)] += ds_ij * qv;
            }
        }
    }
    __syncthreads();
    JEPA_WEAVE_END(WEAVE_KID_FA_STEP_SPLITK, WEAVE_PID_SPLITK_SCAN, t_sb_scan);

    JEPA_WEAVE_BEGIN(t_sb_red);
    if (num_splits == 1) {
        for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < JEPA_FA_NUM_WARPS; ++w) {
                acc += s_dq[static_cast<size_t>(w) * static_cast<size_t>(hd) + static_cast<size_t>(d)];
            }
            d_q_step[q_off + static_cast<size_t>(d)] = jepa_f32_to_bf16(acc);
        }
    } else {
        const size_t p_off = (bh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)) *
                             static_cast<size_t>(hd);
        for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < JEPA_FA_NUM_WARPS; ++w) {
                acc += s_dq[static_cast<size_t>(w) * static_cast<size_t>(hd) + static_cast<size_t>(d)];
            }
            d_q_partial[p_off + static_cast<size_t>(d)] = acc;
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_FA_STEP_SPLITK, WEAVE_PID_SPLITK_REDUCE, t_sb_red);
}

// Split-K d_q_step reduction for flash_attn_step_bwd_kernel when num_splits > 1.
// Grid: (1, h, b), Block: (128, 1, 1).
extern "C" __global__ void flash_attn_step_bwd_reduce_kernel(
    const float* __restrict__ d_q_partial,
    const int* __restrict__ active,
    int b,
    int h,
    int hd,
    int num_splits,
    jepa_f16_t* __restrict__ d_q_step
) {
    if (b <= 0 || h <= 0 || hd <= 0 || num_splits <= 0) {
        return;
    }
    const int hi = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    if (hi >= h || bi >= b) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const size_t bh = static_cast<size_t>(bi) * static_cast<size_t>(h) + static_cast<size_t>(hi);
    const size_t out_off = bh * static_cast<size_t>(hd);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    if (active != nullptr && active[bi] == 0) {
        for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
            d_q_step[out_off + static_cast<size_t>(d)] = zero_bf16;
        }
        return;
    }

    const size_t base = bh * static_cast<size_t>(num_splits);
    for (int d = tid; d < hd; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            acc += d_q_partial[(base + static_cast<size_t>(s)) * static_cast<size_t>(hd) +
                               static_cast<size_t>(d)];
        }
        d_q_step[out_off + static_cast<size_t>(d)] = jepa_f32_to_bf16(acc);
    }
}
