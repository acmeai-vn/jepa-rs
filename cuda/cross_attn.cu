// Non-causal tiled FlashAttention-2 cross-attention kernels for sm_80.
//
// Canonical BHSD layout (matching src/backend/mod.rs and cpu.rs):
// - q, out, d_out, d_q: [B, H, t_q, hd]  (BF16)
// - k, v:               [B, H, m_kv, hd] (BF16)
// - lse:                [B, H, t_q]      (FP32)
// - d_k, d_v:           [B, H, m_kv, hd] (FP32, accumulated += via atomicAdd)
//
// Shared memory budgets (all strictly <= 32 KB, fitting inside 48 KB static default):
// - cross_attn_fwd: 2 * 32 * 64 * 4 = 16 KB (hd <= 64), 2 * 32 * 128 * 4 = 32 KB (hd <= 128), 0 (> 128).
// - cross_attn_bwd: 4 * 32 * 64 * 4 = 32 KB (hd <= 64), 4 * 16 * 128 * 4 = 32 KB (hd <= 128), 0 (> 128).

#include "common.cuh"

#define JEPA_CA_BLOCK_THREADS 256
#define JEPA_CA_NUM_WARPS 8
#define JEPA_CA_ROWS_PER_WARP 4
#define JEPA_CA_BLOCK_M (JEPA_CA_NUM_WARPS * JEPA_CA_ROWS_PER_WARP)

namespace {

template <int BLOCK_N, int MAX_HD>
__device__ void cross_attn_fwd_tiled(
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    int bi,
    int hi,
    int t_q,
    int m_kv,
    int h,
    int hd,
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
    const int q_block_start = static_cast<int>(blockIdx.x) * JEPA_CA_BLOCK_M;

    const size_t q_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, t_q, hd);
    const size_t kv_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, m_kv, hd);
    const size_t lse_bh_base = (static_cast<size_t>(bi) * static_cast<size_t>(h) +
                                static_cast<size_t>(hi)) * static_cast<size_t>(t_q);

    float q_reg[JEPA_CA_ROWS_PER_WARP][HD_CHUNKS];
    float o_acc[JEPA_CA_ROWS_PER_WARP][HD_CHUNKS];
    float m_row[JEPA_CA_ROWS_PER_WARP];
    float l_row[JEPA_CA_ROWS_PER_WARP];
    bool valid_row[JEPA_CA_ROWS_PER_WARP];

    #pragma unroll
    for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
        const int gq = q_block_start + warp_id * JEPA_CA_ROWS_PER_WARP + r;
        const bool is_valid = (gq < t_q);
        valid_row[r] = is_valid;
        m_row[r] = JEPA_NEG_INF;
        l_row[r] = 0.0f;
        const size_t q_off = q_bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        #pragma unroll
        for (int c = 0; c < HD_CHUNKS; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            q_reg[r][c] = (is_valid && d < hd) ? jepa_bf16_to_f32(q[q_off + static_cast<size_t>(d)]) : 0.0f;
            o_acc[r][c] = 0.0f;
        }
    }

    for (int k_start = 0; k_start < m_kv; k_start += BLOCK_N) {
        const int tile_keys = min(BLOCK_N, m_kv - k_start);
        const int tile_elems = tile_keys * hd;

        JEPA_WEAVE_BEGIN(t_ca_kv);
        for (int idx = tid; idx < tile_elems; idx += bdim) {
            const int j = idx / hd;
            const int d = idx - j * hd;
            const size_t kv_off = kv_bh_base + static_cast<size_t>(k_start + j) * static_cast<size_t>(hd) +
                                  static_cast<size_t>(d);
            s_K[j * MAX_HD + d] = jepa_bf16_to_f32(k[kv_off]);
            s_V[j * MAX_HD + d] = jepa_bf16_to_f32(v[kv_off]);
        }
        __syncthreads();
        JEPA_WEAVE_END(WEAVE_KID_CA_FWD, WEAVE_PID_KV_TILE_LOAD_SYNC, t_ca_kv);

        JEPA_WEAVE_BEGIN(t_ca_qk);
        float s_row[JEPA_CA_ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
            s_row[r] = JEPA_NEG_INF;
        }

        for (int j = 0; j < tile_keys; ++j) {
            float k_val[HD_CHUNKS];
            #pragma unroll
            for (int c = 0; c < HD_CHUNKS; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                k_val[c] = (d < hd) ? s_K[j * MAX_HD + d] : 0.0f;
            }
            #pragma unroll
            for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < HD_CHUNKS; ++c) {
                    dot += q_reg[r][c] * k_val[c];
                }
                dot = warp_sum(dot) * scale;
                if (lane == j && valid_row[r]) {
                    s_row[r] = dot;
                }
            }
        }
        JEPA_WEAVE_END(WEAVE_KID_CA_FWD, WEAVE_PID_QK_DOT, t_ca_qk);

        JEPA_WEAVE_BEGIN(t_ca_sm);
        float p_val[JEPA_CA_ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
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
        JEPA_WEAVE_END(WEAVE_KID_CA_FWD, WEAVE_PID_SOFTMAX_ONLINE, t_ca_sm);

        JEPA_WEAVE_BEGIN(t_ca_pv);
        for (int j = 0; j < tile_keys; ++j) {
            float v_val[HD_CHUNKS];
            #pragma unroll
            for (int c = 0; c < HD_CHUNKS; ++c) {
                const int d = lane + c * JEPA_WARP_SIZE;
                v_val[c] = (d < hd) ? s_V[j * MAX_HD + d] : 0.0f;
            }
            #pragma unroll
            for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
                const float p_j = __shfl_sync(JEPA_FULL_WARP_MASK, p_val[r], j);
                #pragma unroll
                for (int c = 0; c < HD_CHUNKS; ++c) {
                    o_acc[r][c] += p_j * v_val[c];
                }
            }
        }
        JEPA_WEAVE_END(WEAVE_KID_CA_FWD, WEAVE_PID_PV_ACCUM, t_ca_pv);
        __syncthreads();
    }

    JEPA_WEAVE_BEGIN(t_ca_out);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);
    #pragma unroll
    for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
        const int gq = q_block_start + warp_id * JEPA_CA_ROWS_PER_WARP + r;
        if (!valid_row[r]) {
            continue;
        }
        const size_t row_off = q_bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        #pragma unroll
        for (int c = 0; c < HD_CHUNKS; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            if (d < hd) {
                out[row_off + static_cast<size_t>(d)] =
                    (l_row[r] > 0.0f) ? jepa_f32_to_bf16(o_acc[r][c] * inv_l) : zero_bf16;
            }
        }
        if (lane == 0) {
            lse[lse_bh_base + static_cast<size_t>(gq)] =
                (l_row[r] > 0.0f && m_row[r] > JEPA_NEG_INF) ? (m_row[r] + logf(l_row[r])) : JEPA_NEG_INF;
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_CA_FWD, WEAVE_PID_OUT_STORE, t_ca_out);
}

__device__ void cross_attn_fwd_fallback(
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    int bi,
    int hi,
    int t_q,
    int m_kv,
    int h,
    int hd,
    float scale,
    jepa_f16_t* __restrict__ out,
    float* __restrict__ lse
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int q_block_start = static_cast<int>(blockIdx.x) * JEPA_CA_BLOCK_M;
    const int q_end = min(q_block_start + JEPA_CA_BLOCK_M, t_q);

    const size_t q_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, t_q, hd);
    const size_t kv_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, m_kv, hd);
    const size_t lse_bh_base = (static_cast<size_t>(bi) * static_cast<size_t>(h) +
                                static_cast<size_t>(hi)) * static_cast<size_t>(t_q);

    for (int gq = q_block_start + warp_id; gq < q_end; gq += JEPA_CA_NUM_WARPS) {
        const size_t q_off = q_bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        float m = JEPA_NEG_INF;
        float l = 0.0f;
        for (int j = 0; j < m_kv; ++j) {
            const size_t k_off = kv_bh_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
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
            for (int j = 0; j < m_kv; ++j) {
                const size_t k_off = kv_bh_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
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
__device__ void cross_attn_bwd_tiled(
    const jepa_f16_t* __restrict__ d_out,
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    const jepa_f16_t* __restrict__ out,
    const float* __restrict__ lse,
    int bi,
    int hi,
    int t_q,
    int m_kv,
    int h,
    int hd,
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
    const int q_block_start = static_cast<int>(blockIdx.x) * JEPA_CA_BLOCK_M;

    const size_t q_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, t_q, hd);
    const size_t kv_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, m_kv, hd);
    const size_t lse_bh_base = (static_cast<size_t>(bi) * static_cast<size_t>(h) +
                                static_cast<size_t>(hi)) * static_cast<size_t>(t_q);

    float q_reg[JEPA_CA_ROWS_PER_WARP][HD_CHUNKS];
    float do_reg[JEPA_CA_ROWS_PER_WARP][HD_CHUNKS];
    float dq_acc[JEPA_CA_ROWS_PER_WARP][HD_CHUNKS];
    float d_row[JEPA_CA_ROWS_PER_WARP];
    float lse_row[JEPA_CA_ROWS_PER_WARP];
    bool valid_row[JEPA_CA_ROWS_PER_WARP];

    #pragma unroll
    for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
        const int gq = q_block_start + warp_id * JEPA_CA_ROWS_PER_WARP + r;
        const bool is_valid = (gq < t_q);
        valid_row[r] = is_valid;
        lse_row[r] = is_valid ? lse[lse_bh_base + static_cast<size_t>(gq)] : JEPA_NEG_INF;
        const size_t q_off = q_bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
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

    for (int k_start = 0; k_start < m_kv; k_start += BLOCK_N) {
        const int tile_keys = min(BLOCK_N, m_kv - k_start);
        const int tile_elems = tile_keys * hd;

        JEPA_WEAVE_BEGIN(t_cab_kv);
        for (int idx = tid; idx < tile_elems; idx += bdim) {
            const int j = idx / hd;
            const int d = idx - j * hd;
            const size_t kv_off = kv_bh_base + static_cast<size_t>(k_start + j) * static_cast<size_t>(hd) +
                                  static_cast<size_t>(d);
            s_K[j * MAX_HD + d] = jepa_bf16_to_f32(k[kv_off]);
            s_V[j * MAX_HD + d] = jepa_bf16_to_f32(v[kv_off]);
            s_dK[j * MAX_HD + d] = 0.0f;
            s_dV[j * MAX_HD + d] = 0.0f;
        }
        __syncthreads();
        JEPA_WEAVE_END(WEAVE_KID_CA_BWD, WEAVE_PID_KV_LOAD_SYNC, t_cab_kv);

        JEPA_WEAVE_BEGIN(t_cab_ds);
        float p_val[JEPA_CA_ROWS_PER_WARP];
        float ds_val[JEPA_CA_ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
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
            #pragma unroll
            for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
                float dot = 0.0f;
                float dp = 0.0f;
                #pragma unroll
                for (int c = 0; c < HD_CHUNKS; ++c) {
                    dot += q_reg[r][c] * k_val[c];
                    dp += do_reg[r][c] * v_val[c];
                }
                dot = warp_sum(dot);
                dp = warp_sum(dp);
                if (lane == j && valid_row[r] && lse_row[r] > JEPA_NEG_INF) {
                    const float p_ij = expf(dot * scale - lse_row[r]);
                    p_val[r] = p_ij;
                    ds_val[r] = p_ij * (dp - d_row[r]) * scale;
                }
            }
        }
        JEPA_WEAVE_END(WEAVE_KID_CA_BWD, WEAVE_PID_DS_COMPUTE, t_cab_ds);

        JEPA_WEAVE_BEGIN(t_cab_dkv);
        for (int j = 0; j < tile_keys; ++j) {
            float p_j[JEPA_CA_ROWS_PER_WARP];
            float ds_j[JEPA_CA_ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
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
                for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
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
        __syncthreads();

        for (int idx = tid; idx < tile_elems; idx += bdim) {
            const int j = idx / hd;
            const int d = idx - j * hd;
            const size_t g_off = kv_bh_base +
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
        JEPA_WEAVE_END(WEAVE_KID_CA_BWD, WEAVE_PID_DKV_ATOMIC, t_cab_dkv);
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < JEPA_CA_ROWS_PER_WARP; ++r) {
        const int gq = q_block_start + warp_id * JEPA_CA_ROWS_PER_WARP + r;
        if (!valid_row[r]) {
            continue;
        }
        const size_t row_off = q_bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        #pragma unroll
        for (int c = 0; c < HD_CHUNKS; ++c) {
            const int d = lane + c * JEPA_WARP_SIZE;
            if (d < hd) {
                d_q[row_off + static_cast<size_t>(d)] = jepa_f32_to_bf16(dq_acc[r][c]);
            }
        }
    }
}

__device__ void cross_attn_bwd_fallback(
    const jepa_f16_t* __restrict__ d_out,
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    const jepa_f16_t* __restrict__ out,
    const float* __restrict__ lse,
    int bi,
    int hi,
    int t_q,
    int m_kv,
    int h,
    int hd,
    float scale,
    jepa_f16_t* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int q_block_start = static_cast<int>(blockIdx.x) * JEPA_CA_BLOCK_M;
    const int q_end = min(q_block_start + JEPA_CA_BLOCK_M, t_q);

    const size_t q_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, t_q, hd);
    const size_t kv_bh_base = JEPA_IDX_BHSD(bi, hi, 0, 0, h, m_kv, hd);
    const size_t lse_bh_base = (static_cast<size_t>(bi) * static_cast<size_t>(h) +
                                static_cast<size_t>(hi)) * static_cast<size_t>(t_q);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (int gq = q_block_start + warp_id; gq < q_end; gq += JEPA_CA_NUM_WARPS) {
        const size_t q_off = q_bh_base + static_cast<size_t>(gq) * static_cast<size_t>(hd);
        const float lse_i = lse[lse_bh_base + static_cast<size_t>(gq)];
        if (lse_i <= JEPA_NEG_INF) {
            for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
                d_q[q_off + static_cast<size_t>(d)] = zero_bf16;
            }
            continue;
        }
        float d_local = 0.0f;
        for (int d = lane; d < hd; d += JEPA_WARP_SIZE) {
            d_local += jepa_bf16_to_f32(d_out[q_off + static_cast<size_t>(d)]) *
                       jepa_bf16_to_f32(out[q_off + static_cast<size_t>(d)]);
        }
        const float d_i = warp_sum(d_local);

        for (int j = 0; j < m_kv; ++j) {
            const size_t k_off = kv_bh_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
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
                    atomicAdd(&d_v[k_off + static_cast<size_t>(d)], dv_inc);
                }
                if (dk_inc != 0.0f) {
                    atomicAdd(&d_k[k_off + static_cast<size_t>(d)], dk_inc);
                }
            }
        }

        for (int d_base = 0; d_base < hd; d_base += JEPA_WARP_SIZE) {
            const int d_out_idx = d_base + lane;
            float dq_acc = 0.0f;
            for (int j = 0; j < m_kv; ++j) {
                const size_t k_off = kv_bh_base + static_cast<size_t>(j) * static_cast<size_t>(hd);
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

// Grid: (ceil(t_q / 32), h, b), Block: (256, 1, 1).
// Dynamic smem bytes:
//   hd <= 64  -> 2 * 32 * 64 * 4  = 16384
//   hd <= 128 -> 2 * 32 * 128 * 4 = 32768
//   hd > 128  -> 0
extern "C" __global__ void cross_attn_fwd_kernel(
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    int b,
    int t_q,
    int m_kv,
    int h,
    int hd,
    float scale,
    jepa_f16_t* __restrict__ out,
    float* __restrict__ lse
    JEPA_WEAVE_PARAMS
) {
    if (b <= 0 || t_q <= 0 || m_kv <= 0 || h <= 0 || hd <= 0) {
        return;
    }
    const int bi = static_cast<int>(blockIdx.z);
    const int hi = static_cast<int>(blockIdx.y);
    if (bi >= b || hi >= h) {
        return;
    }
    JEPA_WEAVE_INIT();
    extern __shared__ float smem[];
    if (hd <= 64) {
        cross_attn_fwd_tiled<32, 64>(q, k, v, bi, hi, t_q, m_kv, h, hd, scale, out, lse, smem JEPA_WEAVE_STATE_ARG);
    } else if (hd <= 128) {
        cross_attn_fwd_tiled<32, 128>(q, k, v, bi, hi, t_q, m_kv, h, hd, scale, out, lse, smem JEPA_WEAVE_STATE_ARG);
    } else {
        cross_attn_fwd_fallback(q, k, v, bi, hi, t_q, m_kv, h, hd, scale, out, lse);
    }
}

// Grid: (ceil(t_q / 32), h, b), Block: (256, 1, 1).
// Dynamic smem bytes:
//   hd <= 64  -> 4 * 32 * 64 * 4  = 32768
//   hd <= 128 -> 4 * 16 * 128 * 4 = 32768
//   hd > 128  -> 0
// `d_q` (BF16) is overwritten (=); `d_k`, `d_v` (FP32) are accumulated (+= via atomicAdd).
extern "C" __global__ void cross_attn_bwd_kernel(
    const jepa_f16_t* __restrict__ d_out,
    const jepa_f16_t* __restrict__ q,
    const jepa_f16_t* __restrict__ k,
    const jepa_f16_t* __restrict__ v,
    const jepa_f16_t* __restrict__ out,
    const float* __restrict__ lse,
    int b,
    int t_q,
    int m_kv,
    int h,
    int hd,
    float scale,
    jepa_f16_t* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v
    JEPA_WEAVE_PARAMS
) {
    if (b <= 0 || t_q <= 0 || m_kv <= 0 || h <= 0 || hd <= 0) {
        return;
    }
    const int bi = static_cast<int>(blockIdx.z);
    const int hi = static_cast<int>(blockIdx.y);
    if (bi >= b || hi >= h) {
        return;
    }
    JEPA_WEAVE_INIT();
    extern __shared__ float smem[];
    if (hd <= 64) {
        cross_attn_bwd_tiled<32, 64>(d_out, q, k, v, out, lse, bi, hi, t_q, m_kv, h, hd, scale, d_q, d_k, d_v, smem JEPA_WEAVE_STATE_ARG);
    } else if (hd <= 128) {
        cross_attn_bwd_tiled<16, 128>(d_out, q, k, v, out, lse, bi, hi, t_q, m_kv, h, hd, scale, d_q, d_k, d_v, smem JEPA_WEAVE_STATE_ARG);
    } else {
        cross_attn_bwd_fallback(d_out, q, k, v, out, lse, bi, hi, t_q, m_kv, h, hd, scale, d_q, d_k, d_v);
    }
}
