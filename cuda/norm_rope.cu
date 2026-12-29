// Core normalization and GPT-NeoX half-split RoPE kernels for sm_80.
//
// Precision contract:
// - Activations (x, out, d_out, d_x, d_res) are BF16 (__nv_bfloat16); all
//   reductions, normalizations, and intermediate gradients are computed in FP32.
// - Norm weights (w) and accumulated weight gradients (d_w) are FP32.
// - RMSNorm uses exact rsqrtf(mean_sq + eps) (matching PyTorch layers.py:29-31).
//   Do NOT substitute jepa_rsqrt_safe (which clamps with fmaxf instead of adding eps).
// - HybridNorm uses n = RMSNorm_f32(x, w, eps) then out = n / (sqrtf(sum_sq) + eps)
//   (matching layers.py:42-45), keeping FP32 rms_out between fwd and bwd and using
//   the exact r_norm == 0.0f derivative (d_out / eps).

#include "common.cuh"

namespace {

__device__ __forceinline__ float jepa_rmsnorm_inv(float sum_sq, int dim, float eps) {
    const float mean_sq = sum_sq / static_cast<float>(dim);
    return rsqrtf(mean_sq + eps);
}

__device__ __forceinline__ float jepa_l2_norm_from_sum_sq(float sum_sq) {
    return (sum_sq > 0.0f) ? sqrtf(sum_sq) : 0.0f;
}

__device__ __forceinline__ void rope_inplace_impl(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int* __restrict__ pos_offsets,
    int b,
    int t,
    int h,
    int hd,
    int max_len,
    bool inverse
) {
    if (b <= 0 || t <= 0 || h <= 0 || hd <= 0 || (hd & 1) != 0 || max_len <= 0) {
        return;
    }
    const int half = hd >> 1;
    const size_t total = static_cast<size_t>(b) *
                         static_cast<size_t>(h) *
                         static_cast<size_t>(t) *
                         static_cast<size_t>(half);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);

    const size_t u_half = static_cast<size_t>(half);
    const size_t u_t = static_cast<size_t>(t);
    const size_t u_h = static_cast<size_t>(h);

    for (; idx < total; idx += stride) {
        const size_t i = idx % u_half;
        size_t tmp = idx / u_half;
        const size_t ti = tmp % u_t;
        tmp /= u_t;
        const size_t hi = tmp % u_h;
        const size_t bi = tmp / u_h;

        const int64_t pos = static_cast<int64_t>(pos_offsets[bi]) + static_cast<int64_t>(ti);
        if (pos < 0 || pos >= static_cast<int64_t>(max_len)) {
            continue;
        }

        const size_t tab_off = static_cast<size_t>(pos) * static_cast<size_t>(hd) + i;
        const size_t base = JEPA_IDX_BHSD(bi, hi, ti, 0, h, t, hd);

        const float x1 = jepa_bf16_to_f32(x[base + i]);
        const float x2 = jepa_bf16_to_f32(x[base + u_half + i]);
        const float c = cos_tab[tab_off];
        const float s_raw = sin_tab[tab_off];
        const float s = inverse ? -s_raw : s_raw;

        x[base + i] = jepa_f32_to_bf16(x1 * c - x2 * s);
        x[base + u_half + i] = jepa_f32_to_bf16(x2 * c + x1 * s);
    }
}

}  // namespace

// Threshold for block-local FP32 d_w accumulation in dynamic shared memory.
// Must match cuda.rs launch wrapper shared memory sizing.
#define JEPA_NORM_SMEM_DW_MAX_DIM 4096

// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(float) (128 bytes).
// Block: 1D, multiple of 32 (<= 1024). Grid: (grid_x, 1, 1).
extern "C" __global__ void rmsnorm_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    int rows,
    int dim,
    float eps,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    extern __shared__ float s_red[];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t u_dim = static_cast<size_t>(dim);

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(r) * u_dim;
        const __nv_bfloat16* row_x = x + row_off;
        __nv_bfloat16* row_out = out + row_off;

        float sum_sq = 0.0f;
        for (int j = tid; j < dim; j += static_cast<int>(blockDim.x)) {
            const float v = jepa_bf16_to_f32(row_x[j]);
            sum_sq += v * v;
        }
        sum_sq = block_sum(sum_sq, s_red);

        const float inv = jepa_rmsnorm_inv(sum_sq, dim, eps);
        if (tid == 0) {
            inv_rms[r] = inv;
        }
        for (int j = tid; j < dim; j += static_cast<int>(blockDim.x)) {
            const float v = jepa_bf16_to_f32(row_x[j]);
            row_out[j] = jepa_f32_to_bf16(v * inv * w[j]);
        }
    }
}

// Dynamic smem required:
//   (JEPA_MAX_WARPS_PER_BLOCK + (dim <= 4096 ? dim : 0)) * sizeof(float).
// `d_res` is optional (may be nullptr) and may alias `d_x` for fused residual add.
// `d_x` is overwritten (=), `d_w` is accumulated (+= via atomicAdd).
extern "C" __global__ void rmsnorm_bwd_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    const __nv_bfloat16* d_res,
    int rows,
    int dim,
    __nv_bfloat16* d_x,
    float* __restrict__ d_w
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    extern __shared__ float smem[];
    float* s_red = smem;
    float* s_dw = smem + JEPA_MAX_WARPS_PER_BLOCK;

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const float inv_dim = 1.0f / static_cast<float>(dim);
    const bool use_smem_dw = (dim <= JEPA_NORM_SMEM_DW_MAX_DIM);

    // Each thread owns disjoint columns j = tid, tid + bdim, ... so no smem atomics needed.
    if (use_smem_dw) {
        for (int j = tid; j < dim; j += bdim) {
            s_dw[j] = 0.0f;
        }
    }

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(r) * u_dim;
        const __nv_bfloat16* row_dy = d_out + row_off;
        const __nv_bfloat16* row_x = x + row_off;
        __nv_bfloat16* row_dx = d_x + row_off;
        const __nv_bfloat16* row_dres = (d_res != nullptr) ? (d_res + row_off) : nullptr;
        const float inv = inv_rms[r];

        float local_mean = 0.0f;
        for (int j = tid; j < dim; j += bdim) {
            const float x_hat = jepa_bf16_to_f32(row_x[j]) * inv;
            const float dy = jepa_bf16_to_f32(row_dy[j]);
            const float dw_term = dy * x_hat;
            if (use_smem_dw) {
                s_dw[j] += dw_term;
            } else {
                atomicAdd(&d_w[j], dw_term);
            }
            local_mean += dy * w[j] * x_hat;
        }

        const float mean_g_xhat = block_sum(local_mean, s_red) * inv_dim;
        for (int j = tid; j < dim; j += bdim) {
            const float x_hat = jepa_bf16_to_f32(row_x[j]) * inv;
            const float g = jepa_bf16_to_f32(row_dy[j]) * w[j];
            float dx_val = inv * (g - x_hat * mean_g_xhat);
            if (row_dres != nullptr) {
                dx_val += jepa_bf16_to_f32(row_dres[j]);
            }
            row_dx[j] = jepa_f32_to_bf16(dx_val);
        }
    }

    if (use_smem_dw) {
        for (int j = tid; j < dim; j += bdim) {
            atomicAdd(&d_w[j], s_dw[j]);
        }
    }
}

// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(float) (128 bytes).
// Saves FP32 `rms_out`, `inv_rms`, and `l2_norm` for exact HybridNorm backward.
extern "C" __global__ void hybridnorm_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    int rows,
    int dim,
    float eps,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ rms_out,
    float* __restrict__ inv_rms,
    float* __restrict__ l2_norm
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    extern __shared__ float s_red[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(r) * u_dim;
        const __nv_bfloat16* row_x = x + row_off;
        float* row_rms = rms_out + row_off;
        __nv_bfloat16* row_out = out + row_off;

        float sum_sq = 0.0f;
        for (int j = tid; j < dim; j += bdim) {
            const float v = jepa_bf16_to_f32(row_x[j]);
            sum_sq += v * v;
        }
        sum_sq = block_sum(sum_sq, s_red);

        const float inv = jepa_rmsnorm_inv(sum_sq, dim, eps);
        if (tid == 0) {
            inv_rms[r] = inv;
        }

        float norm_sq = 0.0f;
        for (int j = tid; j < dim; j += bdim) {
            const float n = jepa_bf16_to_f32(row_x[j]) * inv * w[j];
            row_rms[j] = n;
            norm_sq += n * n;
        }
        norm_sq = block_sum(norm_sq, s_red);

        const float r_norm = jepa_l2_norm_from_sum_sq(norm_sq);
        if (tid == 0) {
            l2_norm[r] = r_norm;
        }
        const float denom = r_norm + eps;

        for (int j = tid; j < dim; j += bdim) {
            row_out[j] = jepa_f32_to_bf16(row_rms[j] / denom);
        }
    }
}

// Dynamic smem required:
//   (JEPA_MAX_WARPS_PER_BLOCK + (dim <= 4096 ? dim : 0)) * sizeof(float).
// Fuses L2Norm backward (exact d_out / eps when r_norm == 0) -> RMSNorm backward.
// `d_x` is overwritten (=), `d_w` is accumulated (+= via atomicAdd).
extern "C" __global__ void hybridnorm_bwd_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ rms_out,
    const float* __restrict__ inv_rms,
    const float* __restrict__ l2_norm,
    int rows,
    int dim,
    float eps,
    __nv_bfloat16* __restrict__ d_x,
    float* __restrict__ d_w
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    extern __shared__ float smem[];
    float* s_red = smem;
    float* s_dw = smem + JEPA_MAX_WARPS_PER_BLOCK;

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const float inv_dim = 1.0f / static_cast<float>(dim);
    const bool use_smem_dw = (dim <= JEPA_NORM_SMEM_DW_MAX_DIM);

    if (use_smem_dw) {
        for (int j = tid; j < dim; j += bdim) {
            s_dw[j] = 0.0f;
        }
    }

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(r) * u_dim;
        const __nv_bfloat16* row_dy = d_out + row_off;
        const __nv_bfloat16* row_x = x + row_off;
        const float* row_rms = rms_out + row_off;
        __nv_bfloat16* row_dx = d_x + row_off;
        const float inv = inv_rms[r];
        const float r_norm = l2_norm[r];
        const float denom = r_norm + eps;

        float local_dot_y = 0.0f;
        if (r_norm != 0.0f) {
            for (int j = tid; j < dim; j += bdim) {
                const float dy = jepa_bf16_to_f32(row_dy[j]);
                const float y = row_rms[j] / denom;
                local_dot_y += dy * y;
            }
        }
        const float dot_y = block_sum(local_dot_y, s_red);

        float local_mean = 0.0f;
        for (int j = tid; j < dim; j += bdim) {
            const float dy = jepa_bf16_to_f32(row_dy[j]);
            const float d_rms = (r_norm == 0.0f)
                ? (dy / eps)
                : ((dy - dot_y * (row_rms[j] / r_norm)) / denom);
            const float x_hat = jepa_bf16_to_f32(row_x[j]) * inv;
            const float dw_term = d_rms * x_hat;
            if (use_smem_dw) {
                s_dw[j] += dw_term;
            } else {
                atomicAdd(&d_w[j], dw_term);
            }
            local_mean += d_rms * w[j] * x_hat;
        }
        const float mean_g_xhat = block_sum(local_mean, s_red) * inv_dim;

        for (int j = tid; j < dim; j += bdim) {
            const float dy = jepa_bf16_to_f32(row_dy[j]);
            const float d_rms = (r_norm == 0.0f)
                ? (dy / eps)
                : ((dy - dot_y * (row_rms[j] / r_norm)) / denom);
            const float x_hat = jepa_bf16_to_f32(row_x[j]) * inv;
            row_dx[j] = jepa_f32_to_bf16(inv * (d_rms * w[j] - x_hat * mean_g_xhat));
        }
    }

    if (use_smem_dw) {
        for (int j = tid; j < dim; j += bdim) {
            atomicAdd(&d_w[j], s_dw[j]);
        }
    }
}

// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(float) (128 bytes).
// Computes out = x / (||x||_2 + eps) in FP32.
extern "C" __global__ void l2_norm_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    int rows,
    int dim,
    float eps,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ norm
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    extern __shared__ float s_red[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(r) * u_dim;
        const __nv_bfloat16* row_x = x + row_off;
        __nv_bfloat16* row_out = out + row_off;

        float sum_sq = 0.0f;
        for (int j = tid; j < dim; j += bdim) {
            const float v = jepa_bf16_to_f32(row_x[j]);
            sum_sq += v * v;
        }
        sum_sq = block_sum(sum_sq, s_red);

        const float r_norm = jepa_l2_norm_from_sum_sq(sum_sq);
        if (tid == 0) {
            norm[r] = r_norm;
        }
        const float denom = r_norm + eps;

        for (int j = tid; j < dim; j += bdim) {
            row_out[j] = jepa_f32_to_bf16(jepa_bf16_to_f32(row_x[j]) / denom);
        }
    }
}

// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(float) (128 bytes).
// Overwrites d_x (=). Exact limit d_out / eps when norm[r] == 0.0f.
extern "C" __global__ void l2_norm_bwd_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ norm,
    int rows,
    int dim,
    float eps,
    __nv_bfloat16* __restrict__ d_x
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    extern __shared__ float s_red[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(r) * u_dim;
        const __nv_bfloat16* row_dy = d_out + row_off;
        const __nv_bfloat16* row_x = x + row_off;
        __nv_bfloat16* row_dx = d_x + row_off;
        const float r_norm = norm[r];
        const float denom = r_norm + eps;

        float local_dot_y = 0.0f;
        if (r_norm != 0.0f) {
            for (int j = tid; j < dim; j += bdim) {
                const float dy = jepa_bf16_to_f32(row_dy[j]);
                const float y = jepa_bf16_to_f32(row_x[j]) / denom;
                local_dot_y += dy * y;
            }
        }
        const float dot_y = block_sum(local_dot_y, s_red);

        for (int j = tid; j < dim; j += bdim) {
            const float dy = jepa_bf16_to_f32(row_dy[j]);
            const float dx_val = (r_norm == 0.0f)
                ? (dy / eps)
                : ((dy - dot_y * (jepa_bf16_to_f32(row_x[j]) / r_norm)) / denom);
            row_dx[j] = jepa_f32_to_bf16(dx_val);
        }
    }
}

// In-place GPT-NeoX half-split RoPE on canonical BHSD [B, H, T, hd].
// `cos_tab`, `sin_tab`: FP32 [max_len, hd]; `pos_offsets`: [B].
extern "C" __global__ void rope_inplace_fwd_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int* __restrict__ pos_offsets,
    int b,
    int t,
    int h,
    int hd,
    int max_len
) {
    rope_inplace_impl(x, cos_tab, sin_tab, pos_offsets, b, t, h, hd, max_len, false);
}

// Inverse in-place GPT-NeoX half-split RoPE (flips sine sign).
extern "C" __global__ void rope_inplace_bwd_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int* __restrict__ pos_offsets,
    int b,
    int t,
    int h,
    int hd,
    int max_len
) {
    rope_inplace_impl(x, cos_tab, sin_tab, pos_offsets, b, t, h, hd, max_len, true);
}
