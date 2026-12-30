// Optimizer, EMA, and GPU-resident device glue kernels for sm_80.
//
// Optimizer & EMA kernels:
// - global_grad_norm_sq_kernel
// - grad_clip_scale_kernel
// - adamw_step_and_cast_bf16_kernel
// - ema_update_kernel
//
// Device glue kernels (zero D2H syncs in GPU-resident training):
// - f32_to_bf16_kernel
// - bf16_to_f32_kernel
// - add_bf16_kernel
// - add_scaled_f32_to_bf16_kernel
// - add_scaled_f32_kernel
// - bshd_to_bhsd_bf16_kernel
// - bhsd_to_bshd_bf16_kernel
// - bhsd_f32_to_bshd_bf16_kernel
// - accumulate_kv_prefix_f32_kernel
// - gather_prefix_last_bf16_kernel
// - scatter_add_prefix_last_bf16_kernel
// - context_dropout_bf16_kernel
// - pack_multilayer_bf16_kernel
// - unpack_multilayer_grad_kernel
// - add_radial_grad_bf16_kernel
// - scatter_rollout_scalar_f32_kernel
// - muon_momentum_and_norm_sq_kernel
// - muon_scale_to_bf16_kernel
// - bf16_norm_sq_kernel
// - asm_muon_update_and_cast_bf16_kernel

#include "common.cuh"

namespace {

__device__ __forceinline__ double warp_sum_f64(double val) {
    #pragma unroll
    for (int offset = JEPA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(JEPA_FULL_WARP_MASK, val, offset);
    }
    return val;
}

__device__ __forceinline__ double block_sum_f64(double val, double* smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int warp = tid >> 5;
    const int num_warps = (static_cast<int>(blockDim.x) + JEPA_WARP_SIZE - 1) >> 5;

    val = warp_sum_f64(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();

    double out = 0.0;
    if (warp == 0) {
        out = (lane < num_warps) ? smem[lane] : 0.0;
        out = warp_sum_f64(out);
        if (lane == 0) {
            smem[0] = out;
        }
    }
    __syncthreads();
    out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ double warp_max_f64(double val) {
    #pragma unroll
    for (int offset = JEPA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_xor_sync(JEPA_FULL_WARP_MASK, val, offset));
    }
    return val;
}

__device__ __forceinline__ double block_max_f64(double val, double* smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int warp = tid >> 5;
    const int num_warps = (static_cast<int>(blockDim.x) + JEPA_WARP_SIZE - 1) >> 5;

    val = warp_max_f64(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();

    double out = 0.0;
    if (warp == 0) {
        out = (lane < num_warps) ? smem[lane] : 0.0;
        out = warp_max_f64(out);
        if (lane == 0) {
            smem[0] = out;
        }
    }
    __syncthreads();
    out = smem[0];
    __syncthreads();
    return out;
}

// Standard Philox-4x32-10 counter-based PRNG matching swiglu.cu.
__device__ __forceinline__ uint4 philox4x32_10(
    uint32_t c0,
    uint32_t c1,
    uint32_t c2,
    uint32_t c3,
    uint32_t k0,
    uint32_t k1
) {
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, c0);
        const uint32_t lo0 = M0 * c0;
        const uint32_t hi1 = __umulhi(M1, c2);
        const uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ float philox_u32_to_unit_f32(uint32_t r) {
    return static_cast<float>(r >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint4 philox_sample(
    uint64_t idx,
    uint64_t seed,
    uint64_t step,
    uint64_t offset
) {
    const uint32_t c0 = static_cast<uint32_t>(idx);
    const uint32_t c1 = static_cast<uint32_t>(step);
    const uint32_t c2 = static_cast<uint32_t>(offset);
    const uint32_t c3 = static_cast<uint32_t>(
        (idx >> 32) ^ ((step >> 32) << 11) ^ ((offset >> 32) << 21)
    );
    const uint32_t k0 = static_cast<uint32_t>(seed);
    const uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    return philox4x32_10(c0, c1, c2, c3, k0, k1);
}

}  // namespace

// ---------------------------------------------------------------------------
// Optimizer & EMA kernels
// ---------------------------------------------------------------------------

// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(double) (256 bytes).
// Accumulates sum(grad[i]^2) into `norm_sq_out` via atomicAdd (+=).
// Caller must zero `norm_sq_out` once before accumulating across all parameter tensors.
extern "C" __global__ void global_grad_norm_sq_kernel(
    const float* __restrict__ grad,
    uint64_t n,
    float* __restrict__ norm_sq_out
) {
    if (n == 0u) {
        return;
    }
    extern __shared__ double s_red[];
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    double local_sq = 0.0;
    for (uint64_t i = tid; i < n; i += stride) {
        const double g = static_cast<double>(grad[i]);
        local_sq += g * g;
    }
    const double block_sq = block_sum_f64(local_sq, s_red);
    if (threadIdx.x == 0) {
        atomicAdd(norm_sq_out, static_cast<float>(block_sq));
    }
}

// Scales `grad[i]` in-place by clip_coef = min(1, max_norm / (sqrt(*norm_sq_ptr) + eps)).
// Matches `torch.nn.utils.clip_grad_norm_` / `src/optim/adamw.rs`.
extern "C" __global__ void grad_clip_scale_kernel(
    float* __restrict__ grad,
    uint64_t n,
    const float* __restrict__ norm_sq_ptr,
    float max_norm,
    float eps
) {
    if (n == 0u) {
        return;
    }
    const double max_n = static_cast<double>(max_norm);
    const double raw_sq = static_cast<double>(*norm_sq_ptr);
    if (!isfinite(max_n) || max_n < 0.0 || !isfinite(raw_sq)) {
        return;
    }
    const double total_norm = (raw_sq > 0.0) ? sqrt(raw_sq) : 0.0;
    if (!isfinite(total_norm)) {
        return;
    }
    const double clip_coef = max_n / (total_norm + static_cast<double>(eps));
    if (!isfinite(clip_coef) || clip_coef >= 1.0 || clip_coef < 0.0) {
        return;
    }

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = tid; i < n; i += stride) {
        grad[i] = static_cast<float>(static_cast<double>(grad[i]) * clip_coef);
    }
}

// Decoupled AdamW FP32 master update with optional fused BF16 shadow sync.
// `betas = (0.9, 0.95)`, `eps = 1e-8`, `step` is 1-indexed (after increment).
// `param_bf16` may be nullptr when `write_bf16 == 0`.
extern "C" __global__ void adamw_step_and_cast_bf16_kernel(
    float* __restrict__ param_f32,
    jepa_f16_t* __restrict__ param_bf16,
    const float* __restrict__ grad_f32,
    float* __restrict__ m_f32,
    float* __restrict__ v_f32,
    uint64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int64_t step,
    int write_bf16
) {
    if (n == 0u || step <= 0) {
        return;
    }

    const double b1 = static_cast<double>(beta1);
    const double b2 = static_cast<double>(beta2);
    const double one_minus_b1 = 1.0 - b1;
    const double one_minus_b2 = 1.0 - b2;
    const double eps_d = static_cast<double>(eps);
    const double lr_d = static_cast<double>(lr);
    const double wd_d = static_cast<double>(weight_decay);
    const double t_d = static_cast<double>(step);

    const double bias_corr1 = 1.0 - pow(b1, t_d);
    const double bias_corr2 = 1.0 - pow(b2, t_d);
    const double bias_corr2_sqrt = sqrt(fmax(bias_corr2, 1e-30));
    const double decay_factor = 1.0 - lr_d * wd_d;
    const double step_size = lr_d / bias_corr1;
    const bool do_bf16 = (write_bf16 != 0) && (param_bf16 != nullptr);

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t i = tid; i < n; i += stride) {
        const double g = static_cast<double>(grad_f32[i]);
        const double m_new = b1 * static_cast<double>(m_f32[i]) + one_minus_b1 * g;
        const double v_new = b2 * static_cast<double>(v_f32[i]) + one_minus_b2 * g * g;
        m_f32[i] = static_cast<float>(m_new);
        v_f32[i] = static_cast<float>(v_new);
        const double denom = sqrt(fmax(v_new, 0.0)) / bias_corr2_sqrt + eps_d;
        const float p_new = static_cast<float>(
            static_cast<double>(param_f32[i]) * decay_factor - step_size * (m_new / denom)
        );
        param_f32[i] = p_new;
        if (do_bf16) {
            param_bf16[i] = jepa_f32_to_bf16(p_new);
        }
    }
}

// target = momentum * target + (1 - momentum) * online (FP32 master + optional BF16 sync).
extern "C" __global__ void ema_update_kernel(
    const float* __restrict__ online_f32,
    float* __restrict__ target_f32,
    jepa_f16_t* __restrict__ target_bf16,
    uint64_t n,
    float momentum,
    int write_bf16
) {
    if (n == 0u) {
        return;
    }
    const double m = static_cast<double>(momentum);
    const double one_minus_m = 1.0 - m;
    const bool do_bf16 = (write_bf16 != 0) && (target_bf16 != nullptr);

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t i = tid; i < n; i += stride) {
        const float t_new = static_cast<float>(
            m * static_cast<double>(target_f32[i]) + one_minus_m * static_cast<double>(online_f32[i])
        );
        target_f32[i] = t_new;
        if (do_bf16) {
            target_bf16[i] = jepa_f32_to_bf16(t_new);
        }
    }
}

// ---------------------------------------------------------------------------
// Device glue kernels for GPU-resident training
// ---------------------------------------------------------------------------

extern "C" __global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    uint64_t n,
    jepa_f16_t* __restrict__ dst
) {
    if (n == 0u) {
        return;
    }
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = tid; i < n; i += stride) {
        dst[i] = jepa_f32_to_bf16(src[i]);
    }
}

extern "C" __global__ void bf16_to_f32_kernel(
    const jepa_f16_t* __restrict__ src,
    uint64_t n,
    float* __restrict__ dst
) {
    if (n == 0u) {
        return;
    }
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = tid; i < n; i += stride) {
        dst[i] = jepa_bf16_to_f32(src[i]);
    }
}

// out = a + b (aliasing `out == a` or `out == b` is allowed).
extern "C" __global__ void add_bf16_kernel(
    const jepa_f16_t* a,
    const jepa_f16_t* b,
    uint64_t n,
    jepa_f16_t* out
) {
    if (n == 0u) {
        return;
    }
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = tid; i < n; i += stride) {
        out[i] = jepa_f32_to_bf16(jepa_bf16_to_f32(a[i]) + jepa_bf16_to_f32(b[i]));
    }
}

// out_bf16 = a_bf16 + scale * b_f32 (aliasing `out == a` is allowed).
extern "C" __global__ void add_scaled_f32_to_bf16_kernel(
    const jepa_f16_t* a,
    const float* __restrict__ b,
    float scale,
    uint64_t n,
    jepa_f16_t* out
) {
    if (n == 0u) {
        return;
    }
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = tid; i < n; i += stride) {
        out[i] = jepa_f32_to_bf16(jepa_bf16_to_f32(a[i]) + scale * b[i]);
    }
}

// out += scale * src (FP32).
extern "C" __global__ void add_scaled_f32_kernel(
    float* out,
    const float* __restrict__ src,
    float scale,
    uint64_t n
) {
    if (n == 0u) {
        return;
    }
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = tid; i < n; i += stride) {
        out[i] += scale * src[i];
    }
}

// Transpose [B, T, H*hd] -> [B, H, T, hd] (BF16).
extern "C" __global__ void bshd_to_bhsd_bf16_kernel(
    const jepa_f16_t* __restrict__ src,
    int b,
    int t,
    int h,
    int hd,
    jepa_f16_t* __restrict__ dst
) {
    if (b <= 0 || t <= 0 || h <= 0 || hd <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(b) * static_cast<size_t>(t) *
                         static_cast<size_t>(h) * static_cast<size_t>(hd);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const size_t u_t = static_cast<size_t>(t);
    const size_t u_h = static_cast<size_t>(h);
    const size_t u_hd = static_cast<size_t>(hd);
    const size_t h_hd = u_h * u_hd;

    for (; idx < total; idx += stride) {
        const size_t di = idx % u_hd;
        size_t tmp = idx / u_hd;
        const size_t hi = tmp % u_h;
        tmp /= u_h;
        const size_t ti = tmp % u_t;
        const size_t bi = tmp / u_t;
        const size_t src_off = (bi * u_t + ti) * h_hd + hi * u_hd + di;
        const size_t dst_off = JEPA_IDX_BHSD(bi, hi, ti, di, u_h, u_t, u_hd);
        dst[dst_off] = src[src_off];
    }
}

// Transpose [B, H, T, hd] -> [B, T, H*hd] (BF16).
extern "C" __global__ void bhsd_to_bshd_bf16_kernel(
    const jepa_f16_t* __restrict__ src,
    int b,
    int h,
    int t,
    int hd,
    jepa_f16_t* __restrict__ dst
) {
    if (b <= 0 || h <= 0 || t <= 0 || hd <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(b) * static_cast<size_t>(h) *
                         static_cast<size_t>(t) * static_cast<size_t>(hd);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const size_t u_h = static_cast<size_t>(h);
    const size_t u_t = static_cast<size_t>(t);
    const size_t u_hd = static_cast<size_t>(hd);
    const size_t h_hd = u_h * u_hd;

    for (; idx < total; idx += stride) {
        const size_t di = idx % u_hd;
        size_t tmp = idx / u_hd;
        const size_t ti = tmp % u_t;
        tmp /= u_t;
        const size_t hi = tmp % u_h;
        const size_t bi = tmp / u_h;
        const size_t src_off = JEPA_IDX_BHSD(bi, hi, ti, di, u_h, u_t, u_hd);
        const size_t dst_off = (bi * u_t + ti) * h_hd + hi * u_hd + di;
        dst[dst_off] = src[src_off];
    }
}

// Slice [0..limit] (where limit = row_lens ? clamp(row_lens[bi], 0, valid_len) : valid_len)
// from cache_cap-strided FP32 BHSD [B, H, cache_cap, hd] -> packed BF16 BSHD [B, valid_len, H*hd].
// Positions ti >= limit are written as BF16 zero.
extern "C" __global__ void bhsd_f32_to_bshd_bf16_kernel(
    const float* __restrict__ src,
    int b,
    int h,
    int cache_cap,
    int valid_len,
    int hd,
    const int32_t* __restrict__ row_lens,
    jepa_f16_t* __restrict__ dst
) {
    if (b <= 0 || h <= 0 || cache_cap <= 0 || valid_len <= 0 || hd <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(b) * static_cast<size_t>(valid_len) *
                         static_cast<size_t>(h) * static_cast<size_t>(hd);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const size_t u_h = static_cast<size_t>(h);
    const size_t u_cap = static_cast<size_t>(cache_cap);
    const size_t u_vlen = static_cast<size_t>(valid_len);
    const size_t u_hd = static_cast<size_t>(hd);
    const size_t h_hd = u_h * u_hd;
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (; idx < total; idx += stride) {
        const size_t di = idx % u_hd;
        size_t tmp = idx / u_hd;
        const size_t hi = tmp % u_h;
        tmp /= u_h;
        const size_t ti = tmp % u_vlen;
        const size_t bi = tmp / u_vlen;

        int limit = valid_len;
        if (row_lens != nullptr) {
            limit = row_lens[bi];
            if (limit < 0) {
                limit = 0;
            }
            if (limit > valid_len) {
                limit = valid_len;
            }
        }
        const size_t dst_off = (bi * u_vlen + ti) * h_hd + hi * u_hd + di;
        if (static_cast<int>(ti) < limit && static_cast<int>(ti) < cache_cap) {
            const size_t src_off = JEPA_IDX_BHSD(bi, hi, ti, di, u_h, u_cap, u_hd);
            dst[dst_off] = jepa_f32_to_bf16(src[src_off]);
        } else {
            dst[dst_off] = zero_bf16;
        }
    }
}

// Accumulates (+=) [0..limit] from FP32 BHSD `src` (seq stride `src_cap`) into FP32 BHSD `dst`
// (seq stride `dst_cap`). `limit = row_lens ? clamp(row_lens[bi], 0, valid_len) : valid_len`.
extern "C" __global__ void accumulate_kv_prefix_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int b,
    int h,
    int dst_cap,
    int src_cap,
    int valid_len,
    int hd,
    const int32_t* __restrict__ row_lens
) {
    if (b <= 0 || h <= 0 || dst_cap <= 0 || src_cap <= 0 || valid_len <= 0 || hd <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(b) * static_cast<size_t>(h) *
                         static_cast<size_t>(valid_len) * static_cast<size_t>(hd);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const size_t u_h = static_cast<size_t>(h);
    const size_t u_dcap = static_cast<size_t>(dst_cap);
    const size_t u_scap = static_cast<size_t>(src_cap);
    const size_t u_vlen = static_cast<size_t>(valid_len);
    const size_t u_hd = static_cast<size_t>(hd);

    for (; idx < total; idx += stride) {
        const size_t di = idx % u_hd;
        size_t tmp = idx / u_hd;
        const size_t ti = tmp % u_vlen;
        tmp /= u_vlen;
        const size_t hi = tmp % u_h;
        const size_t bi = tmp / u_h;

        int limit = valid_len;
        if (row_lens != nullptr) {
            limit = row_lens[bi];
            if (limit < 0) {
                limit = 0;
            }
            if (limit > valid_len) {
                limit = valid_len;
            }
        }
        if (static_cast<int>(ti) < limit &&
            static_cast<int>(ti) < dst_cap &&
            static_cast<int>(ti) < src_cap) {
            const size_t dst_off = JEPA_IDX_BHSD(bi, hi, ti, di, u_h, u_dcap, u_hd);
            const size_t src_off = JEPA_IDX_BHSD(bi, hi, ti, di, u_h, u_scap, u_hd);
            dst[dst_off] += src[src_off];
        }
    }
}

// Extracts z_cur[bi, j] = p_prefix[bi, t0s[bi] - 1, j] (BF16).
extern "C" __global__ void gather_prefix_last_bf16_kernel(
    const jepa_f16_t* __restrict__ p_prefix,
    const int32_t* __restrict__ t0s,
    int b,
    int t_max,
    int d,
    jepa_f16_t* __restrict__ z_cur
) {
    if (b <= 0 || t_max <= 0 || d <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(b) * static_cast<size_t>(d);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const size_t u_d = static_cast<size_t>(d);
    const size_t u_t = static_cast<size_t>(t_max);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (; idx < total; idx += stride) {
        const size_t bi = idx / u_d;
        const size_t di = idx - bi * u_d;
        const int t0 = t0s[bi];
        if (t0 <= 0 || t0 > t_max) {
            z_cur[idx] = zero_bf16;
            continue;
        }
        const size_t pos = static_cast<size_t>(t0 - 1);
        z_cur[idx] = p_prefix[(bi * u_t + pos) * u_d + di];
    }
}

// Routes d_p_prefix[bi, t0s[bi] - 1, j] += d_z_cur[bi, j] in FP32 -> BF16.
extern "C" __global__ void scatter_add_prefix_last_bf16_kernel(
    const jepa_f16_t* __restrict__ d_z_cur,
    const int32_t* __restrict__ t0s,
    int b,
    int t_max,
    int d,
    jepa_f16_t* __restrict__ d_p_prefix
) {
    if (b <= 0 || t_max <= 0 || d <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(b) * static_cast<size_t>(d);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const size_t u_d = static_cast<size_t>(d);
    const size_t u_t = static_cast<size_t>(t_max);

    for (; idx < total; idx += stride) {
        const size_t bi = idx / u_d;
        const size_t di = idx - bi * u_d;
        const int t0 = t0s[bi];
        if (t0 <= 0 || t0 > t_max) {
            continue;
        }
        const size_t pos = static_cast<size_t>(t0 - 1);
        const size_t dst_off = (bi * u_t + pos) * u_d + di;
        const float sum = jepa_bf16_to_f32(d_p_prefix[dst_off]) + jepa_bf16_to_f32(d_z_cur[idx]);
        d_p_prefix[dst_off] = jepa_f32_to_bf16(sum);
    }
}

// Deterministic Philox-4x32-10 row+token context dropout on prompt_mask for DualTalker.
// Matches src/model/dual_talker.rs:975-1002 semantics:
//   eligible = prompt_mask ? (prompt_mask[idx] != 0) : (targets ? (targets[idx] == -100) : false)
// Zeros x[idx, 0..d] for dropped positions (and optionally records drop_mask_out[idx] = 1/0).
// Re-invoking with the same (seed, step, offset) masks backward d_x identically.
extern "C" __global__ void context_dropout_bf16_kernel(
    jepa_f16_t* __restrict__ x,
    const uint8_t* __restrict__ prompt_mask,
    const int32_t* __restrict__ targets,
    uint8_t* __restrict__ drop_mask_out,
    int b,
    int t,
    int d,
    float p,
    uint64_t seed,
    uint64_t step,
    uint64_t offset
) {
    if (b <= 0 || t <= 0 || d <= 0) {
        return;
    }
    const int q_rows = b * t;
    const size_t u_d = static_cast<size_t>(d);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (int idx = static_cast<int>(blockIdx.x); idx < q_rows; idx += static_cast<int>(gridDim.x)) {
        const int bi = idx / t;
        bool eligible = false;
        if (prompt_mask != nullptr) {
            eligible = (prompt_mask[idx] != 0u);
        } else if (targets != nullptr) {
            eligible = (targets[idx] == -100);
        }

        bool drop = false;
        if (p > 0.0f && eligible) {
            if (p >= 1.0f) {
                drop = true;
            } else {
                const uint4 rr = philox_sample(static_cast<uint64_t>(bi), seed, step, offset);
                const uint4 rt = philox_sample(static_cast<uint64_t>(idx), seed, step, offset + 1u);
                const bool row_drop = (philox_u32_to_unit_f32(rr.x) < p);
                const bool tok_drop = (philox_u32_to_unit_f32(rt.y) < p);
                drop = row_drop || tok_drop;
            }
        }

        if (drop_mask_out != nullptr && threadIdx.x == 0) {
            drop_mask_out[idx] = drop ? 1u : 0u;
        }
        if (drop) {
            const size_t off = static_cast<size_t>(idx) * u_d;
            for (int j = static_cast<int>(threadIdx.x); j < d; j += static_cast<int>(blockDim.x)) {
                x[off + static_cast<size_t>(j)] = zero_bf16;
            }
        }
    }
}

// Packs [z_mid, p_rollout] each [B, M, D] into [B, 2*M, D] (BF16).
extern "C" __global__ void pack_multilayer_bf16_kernel(
    const jepa_f16_t* __restrict__ z_mid,
    const jepa_f16_t* __restrict__ p_rollout,
    int b,
    int m_steps,
    int d,
    jepa_f16_t* __restrict__ out
) {
    if (b <= 0 || m_steps <= 0 || d <= 0) {
        return;
    }
    const size_t span = static_cast<size_t>(m_steps) * static_cast<size_t>(d);
    const size_t total = static_cast<size_t>(b) * 2u * span;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);

    for (; idx < total; idx += stride) {
        const size_t bi = idx / (2u * span);
        const size_t rem = idx - bi * (2u * span);
        if (rem < span) {
            out[idx] = z_mid[bi * span + rem];
        } else {
            out[idx] = p_rollout[bi * span + (rem - span)];
        }
    }
}

// Unpacks [B, 2*M, D] FP32 gradient into (d_z_mid, d_p_rollout) each [B, M, D] FP32 (=).
extern "C" __global__ void unpack_multilayer_grad_kernel(
    const float* __restrict__ d_latents,
    int b,
    int m_steps,
    int d,
    float* __restrict__ d_z_mid,
    float* __restrict__ d_p_rollout
) {
    if (b <= 0 || m_steps <= 0 || d <= 0) {
        return;
    }
    const size_t span = static_cast<size_t>(m_steps) * static_cast<size_t>(d);
    const size_t total = static_cast<size_t>(b) * 2u * span;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);

    for (; idx < total; idx += stride) {
        const size_t bi = idx / (2u * span);
        const size_t rem = idx - bi * (2u * span);
        if (rem < span) {
            d_z_mid[bi * span + rem] = d_latents[idx];
        } else {
            d_p_rollout[bi * span + (rem - span)] = d_latents[idx];
        }
    }
}

// Extracts d_k_step[bi, hi, di] = bf16(cache[bi, hi, pos_offsets[bi], di]) from FP32 StaticKvArena.
// Inactive rows (active != nullptr && active[bi] == 0) or out-of-range positions emit BF16 zero.
extern "C" __global__ void gather_kv_pos_f32_to_bf16_kernel(
    const float* __restrict__ cache,
    const int32_t* __restrict__ pos_offsets,
    const int32_t* __restrict__ active,
    int b,
    int h,
    int cache_cap,
    int hd,
    jepa_f16_t* __restrict__ out
) {
    if (b <= 0 || h <= 0 || cache_cap <= 0 || hd <= 0) {
        return;
    }
    const size_t u_h = static_cast<size_t>(h);
    const size_t u_cap = static_cast<size_t>(cache_cap);
    const size_t u_hd = static_cast<size_t>(hd);
    const size_t total = static_cast<size_t>(b) * u_h * u_hd;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (; idx < total; idx += stride) {
        const size_t di = idx % u_hd;
        const size_t bh = idx / u_hd;
        const size_t bi = bh / u_h;
        const size_t hi = bh - bi * u_h;
        const bool is_active = (active == nullptr) || (active[bi] != 0);
        const int pos = pos_offsets[bi];
        if (!is_active || pos < 0 || pos >= cache_cap) {
            out[idx] = zero_bf16;
            continue;
        }
        const size_t src_off = JEPA_IDX_BHSD(bi, hi, static_cast<size_t>(pos), di, u_h, u_cap, u_hd);
        out[idx] = jepa_f32_to_bf16(cache[src_off]);
    }
}

// Zeros x[bi, ti, di] for ti >= clamp(lens[bi], 0, t_max) (BF16 [B, t_max, D]).
extern "C" __global__ void mask_prefix_rows_bf16_kernel(
    jepa_f16_t* __restrict__ x,
    const int32_t* __restrict__ lens,
    int b,
    int t_max,
    int d
) {
    if (b <= 0 || t_max <= 0 || d <= 0) {
        return;
    }
    const size_t u_t = static_cast<size_t>(t_max);
    const size_t u_d = static_cast<size_t>(d);
    const size_t total = static_cast<size_t>(b) * u_t * u_d;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (; idx < total; idx += stride) {
        const size_t bt = idx / u_d;
        const size_t bi = bt / u_t;
        const size_t ti = bt - bi * u_t;
        int limit = lens[bi];
        if (limit < 0) {
            limit = 0;
        }
        if (limit > t_max) {
            limit = t_max;
        }
        if (static_cast<int>(ti) >= limit) {
            x[idx] = zero_bf16;
        }
    }
}

// Zeros x[bi, di] where active[bi] == 0 (BF16 [B, D]).
extern "C" __global__ void mask_active_rows_bf16_kernel(
    jepa_f16_t* __restrict__ x,
    const int32_t* __restrict__ active,
    int b,
    int d
) {
    if (b <= 0 || d <= 0) {
        return;
    }
    const size_t u_d = static_cast<size_t>(d);
    const size_t total = static_cast<size_t>(b) * u_d;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (; idx < total; idx += stride) {
        const size_t bi = idx / u_d;
        if (active[bi] == 0) {
            x[idx] = zero_bf16;
        }
    }
}

// Zeros x[bi, di] where active[bi] == 0 (FP32 [B, D]).
extern "C" __global__ void mask_active_rows_f32_kernel(
    float* __restrict__ x,
    const int32_t* __restrict__ active,
    int b,
    int d
) {
    if (b <= 0 || d <= 0) {
        return;
    }
    const size_t u_d = static_cast<size_t>(d);
    const size_t total = static_cast<size_t>(b) * u_d;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);

    for (; idx < total; idx += stride) {
        const size_t bi = idx / u_d;
        if (active[bi] == 0) {
            x[idx] = 0.0f;
        }
    }
}

// dst[i] = bf16(f32(src[i]) * (*alpha_ptr)). Aliasing `dst == src` is allowed.
extern "C" __global__ void scale_by_f32_ptr_bf16_kernel(
    const jepa_f16_t* src,
    const float* __restrict__ alpha_ptr,
    uint64_t n,
    jepa_f16_t* dst
) {
    if (n == 0u) {
        return;
    }
    const float alpha = *alpha_ptr;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = tid; i < n; i += stride) {
        dst[i] = jepa_f32_to_bf16(jepa_bf16_to_f32(src[i]) * alpha);
    }
}

// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(double) (256 bytes).
// Accumulates dot(a, b) in FP64 into FP32 `*out` via atomicAdd (+=).
extern "C" __global__ void dot_bf16_accum_f32_kernel(
    const jepa_f16_t* __restrict__ a,
    const jepa_f16_t* __restrict__ b,
    uint64_t n,
    float* __restrict__ out
) {
    if (n == 0u) {
        return;
    }
    extern __shared__ double s_red[];
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    double local_dot = 0.0;
    for (uint64_t i = tid; i < n; i += stride) {
        local_dot += static_cast<double>(jepa_bf16_to_f32(a[i])) *
                     static_cast<double>(jepa_bf16_to_f32(b[i]));
    }
    const double block_dot = block_sum_f64(local_dot, s_red);
    if (threadIdx.x == 0) {
        atomicAdd(out, static_cast<float>(block_dot));
    }
}

// Writes dst_rollout[bi, step_idx, di] = active[bi] ? src_step[bi, di] : 0 (BF16).
extern "C" __global__ void scatter_rollout_step_bf16_kernel(
    const jepa_f16_t* __restrict__ src_step,
    const int32_t* __restrict__ active,
    int b,
    int max_steps,
    int step_idx,
    int d,
    jepa_f16_t* __restrict__ dst_rollout
) {
    if (b <= 0 || max_steps <= 0 || step_idx < 0 || step_idx >= max_steps || d <= 0) {
        return;
    }
    const size_t u_m = static_cast<size_t>(max_steps);
    const size_t u_s = static_cast<size_t>(step_idx);
    const size_t u_d = static_cast<size_t>(d);
    const size_t total = static_cast<size_t>(b) * u_d;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (; idx < total; idx += stride) {
        const size_t bi = idx / u_d;
        const size_t di = idx - bi * u_d;
        const size_t dst_off = (bi * u_m + u_s) * u_d + di;
        dst_rollout[dst_off] = (active[bi] != 0) ? src_step[idx] : zero_bf16;
    }
}

// Adds FP32 src_rollout[bi, step_idx, di] into BF16 dst_step[bi, di] for active rows; zeros inactive.
extern "C" __global__ void gather_add_rollout_step_f32_to_bf16_kernel(
    const float* __restrict__ src_rollout,
    const int32_t* __restrict__ active,
    int b,
    int max_steps,
    int step_idx,
    int d,
    jepa_f16_t* __restrict__ dst_step
) {
    if (b <= 0 || max_steps <= 0 || step_idx < 0 || step_idx >= max_steps || d <= 0) {
        return;
    }
    const size_t u_m = static_cast<size_t>(max_steps);
    const size_t u_s = static_cast<size_t>(step_idx);
    const size_t u_d = static_cast<size_t>(d);
    const size_t total = static_cast<size_t>(b) * u_d;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (; idx < total; idx += stride) {
        const size_t bi = idx / u_d;
        const size_t di = idx - bi * u_d;
        if (active[bi] != 0) {
            const size_t src_off = (bi * u_m + u_s) * u_d + di;
            dst_step[idx] = jepa_f32_to_bf16(jepa_bf16_to_f32(dst_step[idx]) + src_rollout[src_off]);
        } else {
            dst_step[idx] = zero_bf16;
        }
    }
}

// Copies shifted target rows from BF16 z_target [B, t_max, D] to FP32 tgt_out [B, out_steps, D]:
// tgt_out[bi, s, di] = f32(z_target[bi, offsets[bi] + s, di]) for s < lens[bi] (else 0.0f).
extern "C" __global__ void build_shifted_targets_f32_kernel(
    const jepa_f16_t* __restrict__ z_target,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ lens,
    int b,
    int t_max,
    int out_steps,
    int d,
    float* __restrict__ tgt_out
) {
    if (b <= 0 || t_max <= 0 || out_steps <= 0 || d <= 0) {
        return;
    }
    const size_t u_t = static_cast<size_t>(t_max);
    const size_t u_out = static_cast<size_t>(out_steps);
    const size_t u_d = static_cast<size_t>(d);
    const size_t total = static_cast<size_t>(b) * u_out * u_d;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);

    for (; idx < total; idx += stride) {
        const size_t di = idx % u_d;
        const size_t bs = idx / u_d;
        const size_t bi = bs / u_out;
        const size_t si = bs - bi * u_out;
        const int src_pos = offsets[bi] + static_cast<int>(si);
        if (static_cast<int>(si) < lens[bi] && src_pos >= 0 && src_pos < t_max) {
            const size_t src_off = (bi * u_t + static_cast<size_t>(src_pos)) * u_d + di;
            tgt_out[idx] = jepa_bf16_to_f32(z_target[src_off]);
        } else {
            tgt_out[idx] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// PolarReg pre-L2 radial gradient glue kernels
// ---------------------------------------------------------------------------

// Adds pre-L2 radial gradient into BF16 d_sum:
//   d_sum[r, j] = bf16(f32(d_sum[r, j]) + (r_norm > 0 ? (d_l2[r * d_l2_stride + d_l2_offset] / r_norm) * f32(sum_zh[r, j]) : 0))
extern "C" __global__ void add_radial_grad_bf16_kernel(
    jepa_f16_t* __restrict__ d_sum,
    const jepa_f16_t* __restrict__ sum_zh,
    const float* __restrict__ l2_norm,
    const float* __restrict__ d_l2_norm,
    int rows,
    int dim,
    int d_l2_stride,
    int d_l2_offset
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t total = static_cast<size_t>(rows) * u_dim;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);

    for (; idx < total; idx += stride) {
        const int r = static_cast<int>(idx / u_dim);
        const float dr = d_l2_norm[static_cast<size_t>(r) * static_cast<size_t>(d_l2_stride) +
                                   static_cast<size_t>(d_l2_offset)];
        const float r_norm = l2_norm[r];
        if (dr != 0.0f && r_norm > 0.0f) {
            const float scale = dr / r_norm;
            const float updated = jepa_bf16_to_f32(d_sum[idx]) +
                                  jepa_bf16_to_f32(sum_zh[idx]) * scale;
            d_sum[idx] = jepa_f32_to_bf16(updated);
        }
    }
}

// Writes dst[bi * max_steps + step_idx] = src[bi] (FP32 scalar pack for rollout l2_norm).
extern "C" __global__ void scatter_rollout_scalar_f32_kernel(
    const float* __restrict__ src,
    int b,
    int max_steps,
    int step_idx,
    float* __restrict__ dst
) {
    if (b <= 0 || max_steps <= 0 || step_idx < 0 || step_idx >= max_steps) {
        return;
    }
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int bi = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
         bi < b;
         bi += stride) {
        dst[static_cast<size_t>(bi) * static_cast<size_t>(max_steps) +
            static_cast<size_t>(step_idx)] = src[bi];
    }
}

// ---------------------------------------------------------------------------
// Hybrid ASM-Muon optimizer kernels (zero D2H sync)
// ---------------------------------------------------------------------------

// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(double) (256 bytes).
// Updates momentum m_f32 in-place, writes optional Nesterov lookahead into h_f32,
// and accumulates ||h_f32||_F^2 into h_norm_sq_out via atomicAdd (+=).
// Caller must zero h_norm_sq_out before launching.
extern "C" __global__ void muon_momentum_and_norm_sq_kernel(
    const float* __restrict__ grad_f32,
    float* __restrict__ m_f32,
    float* __restrict__ h_f32,
    uint64_t n,
    float momentum,
    int nesterov,
    float* __restrict__ h_norm_sq_out
) {
    if (n == 0u) {
        return;
    }
    extern __shared__ double s_red[];
    const float one_minus_mu = 1.0f - momentum;
    const bool use_nesterov = (nesterov != 0);
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    double local_sq = 0.0;
    for (uint64_t i = tid; i < n; i += stride) {
        const float g = grad_f32[i];
        const float mj = momentum * m_f32[i] + one_minus_mu * g;
        m_f32[i] = mj;
        const float hj = use_nesterov ? (momentum * mj + one_minus_mu * g) : mj;
        h_f32[i] = hj;
        const double hd = static_cast<double>(hj);
        local_sq += hd * hd;
    }
    const double block_sq = block_sum_f64(local_sq, s_red);
    if (threadIdx.x == 0) {
        atomicAdd(h_norm_sq_out, static_cast<float>(block_sq));
    }
}

// Normalizes FP32 h_f32 by (sqrt(*h_norm_sq_ptr) + 1e-7) and writes BF16 x0_bf16.
// Writes zeros if *h_norm_sq_ptr == 0 or non-finite.
extern "C" __global__ void muon_scale_to_bf16_kernel(
    const float* __restrict__ h_f32,
    const float* __restrict__ h_norm_sq_ptr,
    uint64_t n,
    jepa_f16_t* __restrict__ x0_bf16
) {
    if (n == 0u) {
        return;
    }
    const double raw_sq = static_cast<double>(*h_norm_sq_ptr);
    const bool valid = (raw_sq > 0.0) && isfinite(raw_sq);
    const double inv_norm = valid ? (1.0 / (sqrt(raw_sq) + 1e-7)) : 0.0;
    const jepa_f16_t zero_bf16 = jepa_f32_to_bf16(0.0f);

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = tid; i < n; i += stride) {
        if (valid) {
            x0_bf16[i] = jepa_f32_to_bf16(static_cast<float>(static_cast<double>(h_f32[i]) * inv_norm));
        } else {
            x0_bf16[i] = zero_bf16;
        }
    }
}

// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(double) (256 bytes).
// Accumulates ||x_bf16||_F^2 into norm_sq_out via atomicAdd (+=).
// Caller must zero norm_sq_out before launching.
extern "C" __global__ void bf16_norm_sq_kernel(
    const jepa_f16_t* __restrict__ x_bf16,
    uint64_t n,
    float* __restrict__ norm_sq_out
) {
    if (n == 0u) {
        return;
    }
    extern __shared__ double s_red[];
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    double local_sq = 0.0;
    for (uint64_t i = tid; i < n; i += stride) {
        const double v = static_cast<double>(jepa_bf16_to_f32(x_bf16[i]));
        local_sq += v * v;
    }
    const double block_sq = block_sum_f64(local_sq, s_red);
    if (threadIdx.x == 0) {
        atomicAdd(norm_sq_out, static_cast<float>(block_sq));
    }
}

// Explicit angle-scheduled ASM-Muon FP32 master update + decoupled weight decay + BF16 shadow sync.
// `decay_lr_wd = lr_eff * weight_decay` so `decay_factor = 1.0 - double(decay_lr_wd)` avoids cancellation.
// `w_norm_sq_ptr` is populated by reusing `global_grad_norm_sq_kernel` on `param_f32`.
extern "C" __global__ void asm_muon_update_and_cast_bf16_kernel(
    float* __restrict__ param_f32,
    jepa_f16_t* __restrict__ param_bf16,
    const jepa_f16_t* __restrict__ y_bf16,
    uint64_t n,
    const float* __restrict__ w_norm_sq_ptr,
    const float* __restrict__ y_norm_sq_ptr,
    float theta,
    float decay_lr_wd,
    int write_bf16
) {
    if (n == 0u) {
        return;
    }
    const double w_sq = static_cast<double>(*w_norm_sq_ptr);
    const double y_sq = static_cast<double>(*y_norm_sq_ptr);
    const double w_norm_floor = 1e-4 * sqrt(static_cast<double>(n));
    const double w_norm = (w_sq > 0.0 && isfinite(w_sq)) ? sqrt(w_sq) : 0.0;
    const double w_norm_eff = fmax(w_norm, w_norm_floor);
    const double y_norm = (y_sq > 0.0 && isfinite(y_sq)) ? sqrt(y_sq) : 0.0;
    const bool apply_step = (y_norm > 1e-12) && isfinite(y_norm);
    const double step_scale = apply_step ? (static_cast<double>(theta) * (w_norm_eff / y_norm)) : 0.0;
    const double decay_factor = 1.0 - static_cast<double>(decay_lr_wd);
    const bool do_bf16 = (write_bf16 != 0) && (param_bf16 != nullptr);

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t i = tid; i < n; i += stride) {
        const double p_old = static_cast<double>(param_f32[i]);
        const float p_new = apply_step
            ? static_cast<float>(p_old * decay_factor - step_scale * static_cast<double>(jepa_bf16_to_f32(y_bf16[i])))
            : static_cast<float>(p_old * decay_factor);
        param_f32[i] = p_new;
        if (do_bf16) {
            param_bf16[i] = jepa_f32_to_bf16(p_new);
        }
    }
}

// In-place FP32 scaling for single-pass DynamicGradScaler unscale + clip.
extern "C" __global__ void scale_f32_inplace_kernel(
    float* __restrict__ data,
    uint64_t n,
    float scale
) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = tid; i < n; i += stride) {
        data[i] *= scale;
    }
}

// ---------------------------------------------------------------------------
// AF-Muon AdamW-Free optimizer kernels (arXiv:2610.01395)
// ---------------------------------------------------------------------------

// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(double) (256 bytes).
// Launch geometry: gridDim.x = rows, blockDim.x = 128 (1 CTA per vocabulary row).
// Solves support-aware finite-cap LMO per row with 28-step KKT bisection in f64.
extern "C" __global__ void af_muon_vocab_lmo_step_and_cast_bf16_kernel(
    float* __restrict__ param_f32,
    jepa_f16_t* __restrict__ param_bf16,
    const float* __restrict__ grad_f32,
    float* __restrict__ m_f32,
    int rows,
    int cols,
    float momentum,
    int nesterov,
    float cap,
    float eps,
    float lr_eff,
    float decay_lr_wd,
    int write_bf16
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows || cols <= 0) {
        return;
    }
    extern __shared__ double s_red[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(cols);

    const float one_minus_mu = 1.0f - momentum;
    const bool use_nesterov = (nesterov != 0);
    const bool do_bf16 = (write_bf16 != 0) && (param_bf16 != nullptr);
    const double decay_factor = 1.0 - static_cast<double>(decay_lr_wd);
    const double lr_d = static_cast<double>(lr_eff);
    const double cap_d = static_cast<double>(cap);
    const double cols_d = static_cast<double>(cols);

    // Pass 1: update momentum m_f32 and accumulate support count, sum_sq, and amax of h.
    double local_support = 0.0;
    double local_sq = 0.0;
    double local_max = 0.0;
    for (int j = tid; j < cols; j += bdim) {
        const size_t idx = row_base + static_cast<size_t>(j);
        const float g = grad_f32[idx];
        const float mj = momentum * m_f32[idx] + one_minus_mu * g;
        m_f32[idx] = mj;
        const float hj = use_nesterov ? (momentum * mj + one_minus_mu * g) : mj;
        const double ah = fabs(static_cast<double>(hj));
        if (ah > 0.0) {
            local_support += 1.0;
            local_sq += ah * ah;
            local_max = fmax(local_max, ah);
        }
    }

    const double support_cnt = block_sum_f64(local_support, s_red);
    const double sum_sq = block_sum_f64(local_sq, s_red);
    const double amax = block_max_f64(local_max, s_red);
    const double rms = sqrt(sum_sq / cols_d);

    // Branch 0: inactive row -> only apply decoupled weight decay.
    if (support_cnt <= 0.0 || !isfinite(rms) || rms <= 1e-30) {
        for (int j = tid; j < cols; j += bdim) {
            const size_t idx = row_base + static_cast<size_t>(j);
            const float p_new = static_cast<float>(static_cast<double>(param_f32[idx]) * decay_factor);
            param_f32[idx] = p_new;
            if (do_bf16) {
                param_bf16[idx] = jepa_f32_to_bf16(p_new);
            }
        }
        return;
    }

    // Branch 1: Sign endpoint (cap <= 1.0).
    if (cap <= 1.0f) {
        for (int j = tid; j < cols; j += bdim) {
            const size_t idx = row_base + static_cast<size_t>(j);
            const float hj = use_nesterov ? (momentum * m_f32[idx] + one_minus_mu * grad_f32[idx]) : m_f32[idx];
            const double u = (hj > 0.0f) ? 1.0 : ((hj < 0.0f) ? -1.0 : 0.0);
            const float p_new = static_cast<float>(static_cast<double>(param_f32[idx]) * decay_factor - lr_d * u);
            param_f32[idx] = p_new;
            if (do_bf16) {
                param_bf16[idx] = jepa_f32_to_bf16(p_new);
            }
        }
        return;
    }

    // Branch 2: Uncapped RMS fast path.
    const double tau0 = 1.0 / fmax(rms, static_cast<double>(eps));
    if (tau0 * amax <= cap_d) {
        for (int j = tid; j < cols; j += bdim) {
            const size_t idx = row_base + static_cast<size_t>(j);
            const float hj = use_nesterov ? (momentum * m_f32[idx] + one_minus_mu * grad_f32[idx]) : m_f32[idx];
            const double u = static_cast<double>(hj) * tau0;
            const float p_new = static_cast<float>(static_cast<double>(param_f32[idx]) * decay_factor - lr_d * u);
            param_f32[idx] = p_new;
            if (do_bf16) {
                param_bf16[idx] = jepa_f32_to_bf16(p_new);
            }
        }
        return;
    }

    // Branch 3: Sparse saturated support (s * cap^2 <= d).
    if (support_cnt * cap_d * cap_d <= cols_d) {
        for (int j = tid; j < cols; j += bdim) {
            const size_t idx = row_base + static_cast<size_t>(j);
            const float hj = use_nesterov ? (momentum * m_f32[idx] + one_minus_mu * grad_f32[idx]) : m_f32[idx];
            const double u = (hj > 0.0f) ? cap_d : ((hj < 0.0f) ? -cap_d : 0.0);
            const float p_new = static_cast<float>(static_cast<double>(param_f32[idx]) * decay_factor - lr_d * u);
            param_f32[idx] = p_new;
            if (do_bf16) {
                param_bf16[idx] = jepa_f32_to_bf16(p_new);
            }
        }
        return;
    }

    // Branch 4: Interior finite-cap KKT bisection (28 steps in f64).
    double lo = tau0;
    double hi = fmax(tau0 * 2.0, (cap_d / fmax(amax, 1e-30)) * 2.0);
    for (int iter = 0; iter < 64; ++iter) {
        double local_f = 0.0;
        for (int j = tid; j < cols; j += bdim) {
            const size_t idx = row_base + static_cast<size_t>(j);
            const float hj = use_nesterov ? (momentum * m_f32[idx] + one_minus_mu * grad_f32[idx]) : m_f32[idx];
            const double ah = fabs(static_cast<double>(hj));
            if (ah > 0.0) {
                const double c = fmin(hi * ah, cap_d);
                local_f += c * c;
            }
        }
        const double f_hi = block_sum_f64(local_f, s_red);
        if (f_hi >= cols_d) {
            break;
        }
        hi *= 2.0;
    }

    for (int iter = 0; iter < 28; ++iter) {
        const double mid = 0.5 * (lo + hi);
        double local_f = 0.0;
        for (int j = tid; j < cols; j += bdim) {
            const size_t idx = row_base + static_cast<size_t>(j);
            const float hj = use_nesterov ? (momentum * m_f32[idx] + one_minus_mu * grad_f32[idx]) : m_f32[idx];
            const double ah = fabs(static_cast<double>(hj));
            if (ah > 0.0) {
                const double c = fmin(mid * ah, cap_d);
                local_f += c * c;
            }
        }
        const double f_mid = block_sum_f64(local_f, s_red);
        if (f_mid < cols_d) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    const double tau = 0.5 * (lo + hi);
    for (int j = tid; j < cols; j += bdim) {
        const size_t idx = row_base + static_cast<size_t>(j);
        const float hj = use_nesterov ? (momentum * m_f32[idx] + one_minus_mu * grad_f32[idx]) : m_f32[idx];
        double u = 0.0;
        if (hj != 0.0f) {
            const double mag = fmin(tau * fabs(static_cast<double>(hj)), cap_d);
            u = (hj > 0.0f) ? mag : -mag;
        }
        const float p_new = static_cast<float>(static_cast<double>(param_f32[idx]) * decay_factor - lr_d * u);
        param_f32[idx] = p_new;
        if (do_bf16) {
            param_bf16[idx] = jepa_f32_to_bf16(p_new);
        }
    }
}

// AF-Muon 1D / scalar / LoRA RMS-normalized update + decoupled weight decay + shadow sync.
// Caller populates `h_f32` and `h_norm_sq_ptr` via `muon_momentum_and_norm_sq_kernel` (0 D2H syncs).
extern "C" __global__ void af_muon_rms1d_update_and_cast_bf16_kernel(
    float* __restrict__ param_f32,
    jepa_f16_t* __restrict__ param_bf16,
    const float* __restrict__ h_f32,
    const float* __restrict__ h_norm_sq_ptr,
    uint64_t n,
    float eps,
    float lr_eff,
    float decay_lr_wd,
    int write_bf16
) {
    if (n == 0u) {
        return;
    }
    const double raw_sq = static_cast<double>(*h_norm_sq_ptr);
    const double rms = (raw_sq > 0.0 && isfinite(raw_sq))
        ? sqrt(raw_sq / static_cast<double>(n))
        : 0.0;
    const bool apply_step = (rms > 0.0) && isfinite(rms);
    const double inv_denom = apply_step ? (1.0 / fmax(rms, static_cast<double>(eps))) : 0.0;
    const double lr_scale = static_cast<double>(lr_eff) * inv_denom;
    const double decay_factor = 1.0 - static_cast<double>(decay_lr_wd);
    const bool do_bf16 = (write_bf16 != 0) && (param_bf16 != nullptr);

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t i = tid; i < n; i += stride) {
        const double p_old = static_cast<double>(param_f32[i]);
        const float p_new = apply_step
            ? static_cast<float>(p_old * decay_factor - lr_scale * static_cast<double>(h_f32[i]))
            : static_cast<float>(p_old * decay_factor);
        param_f32[i] = p_new;
        if (do_bf16) {
            param_bf16[i] = jepa_f32_to_bf16(p_new);
        }
    }
}
