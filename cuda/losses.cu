// Loss kernels for sm_80 (strict FP32 inputs/outputs with FP64 reductions and
// critical transcendental paths so `--use_fast_math` never degrades parity or stability).
//
// Kernels exported:
// - chunked_ce_fwd_bwd_kernel
// - cosine_sst_fwd_bwd_kernel
// - sigreg_epps_pulley_fwd_bwd_kernel
// - vicreg_prep_mask_kernel / vicreg_center_and_var_kernel / vicreg_cov_* / vicreg_unif_*
// - adaptive_avg_pool1d_varlen_fwd_kernel
// - infonce_fwd_bwd_kernel
// - latent_anchor_fwd_bwd_kernel

#include "common.cuh"

namespace {

// Warp/block butterfly reductions in FP64.
// `blockDim.x` must be a multiple of 32 (<= 1024); `smem` must hold at least
// `JEPA_MAX_WARPS_PER_BLOCK` (32) doubles. Trailing `__syncthreads()` ensures
// safe reuse of `smem` across loop iterations.
__device__ __forceinline__ double warp_sum_f64(double val) {
    #pragma unroll
    for (int offset = JEPA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(JEPA_FULL_WARP_MASK, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_max_f64(double val) {
    #pragma unroll
    for (int offset = JEPA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_xor_sync(JEPA_FULL_WARP_MASK, val, offset));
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

    double out = -static_cast<double>(INFINITY);
    if (warp == 0) {
        out = (lane < num_warps) ? smem[lane] : -static_cast<double>(INFINITY);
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

__device__ __forceinline__ int count_valid_rows(
    const uint8_t* __restrict__ valid_mask,
    int rows,
    double* s_red
) {
    if (valid_mask == nullptr) {
        return rows;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    int local = 0;
    for (int r = tid; r < rows; r += bdim) {
        if (valid_mask[r] != 0u) {
            local += 1;
        }
    }
    const double total = block_sum_f64(static_cast<double>(local), s_red);
    return static_cast<int>(total + 0.5);
}

__device__ __forceinline__ void accumulate_metric(
    float* metrics,
    int slot,
    float val
) {
    if (metrics != nullptr && slot >= 0) {
        atomicAdd(&metrics[slot], val);
    }
}

__device__ __forceinline__ void cosine_sst_impl(
    const float* __restrict__ pred,
    const float* __restrict__ tgt,
    const uint8_t* __restrict__ valid_mask,
    int rows,
    int dim,
    float k,
    float eps,
    float* __restrict__ d_pred,
    float* loss_out,
    float* mean_cos_out,
    float* metrics,
    int metric_loss_slot,
    double* s_red
) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);

    const int valid_count = count_valid_rows(valid_mask, rows, s_red);
    if (valid_count <= 0) {
        for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
            const size_t off = static_cast<size_t>(r) * u_dim;
            for (int j = tid; j < dim; j += bdim) {
                d_pred[off + static_cast<size_t>(j)] = 0.0f;
            }
        }
        return;
    }

    const double k_d = static_cast<double>(k);
    const double eps_d = static_cast<double>(eps);
    const double eps_sq = eps_d * eps_d;
    const double inv_valid = 1.0 / static_cast<double>(valid_count);
    const double grad_scale = -k_d * inv_valid;

    double block_cos_sum = 0.0;
    int block_valid_rows = 0;

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t off = static_cast<size_t>(r) * u_dim;
        if (valid_mask != nullptr && valid_mask[r] == 0u) {
            for (int j = tid; j < dim; j += bdim) {
                d_pred[off + static_cast<size_t>(j)] = 0.0f;
            }
            continue;
        }

        double local_w12 = 0.0;
        double local_w1 = 0.0;
        double local_w2 = 0.0;
        for (int j = tid; j < dim; j += bdim) {
            const double xj = static_cast<double>(pred[off + static_cast<size_t>(j)]);
            const double yj = static_cast<double>(tgt[off + static_cast<size_t>(j)]);
            local_w12 += xj * yj;
            local_w1 += xj * xj;
            local_w2 += yj * yj;
        }
        const double w12 = block_sum_f64(local_w12, s_red);
        const double w1 = block_sum_f64(local_w1, s_red);
        const double w2 = block_sum_f64(local_w2, s_red);

        const double prod_sq = w1 * w2;
        if (prod_sq > eps_sq) {
            const double denom = sqrt(prod_sq);
            const double inv_denom = 1.0 / denom;
            const double cos_val = w12 * inv_denom;
            const double cos_over_w1 = cos_val / w1;
            if (tid == 0) {
                block_cos_sum += cos_val;
                block_valid_rows += 1;
            }
            for (int j = tid; j < dim; j += bdim) {
                const double xj = static_cast<double>(pred[off + static_cast<size_t>(j)]);
                const double yj = static_cast<double>(tgt[off + static_cast<size_t>(j)]);
                d_pred[off + static_cast<size_t>(j)] =
                    static_cast<float>(grad_scale * (yj * inv_denom - xj * cos_over_w1));
            }
        } else {
            const double inv_eps = 1.0 / eps_d;
            const double cos_val = w12 * inv_eps;
            if (tid == 0) {
                block_cos_sum += cos_val;
                block_valid_rows += 1;
            }
            for (int j = tid; j < dim; j += bdim) {
                const double yj = static_cast<double>(tgt[off + static_cast<size_t>(j)]);
                d_pred[off + static_cast<size_t>(j)] =
                    static_cast<float>(grad_scale * yj * inv_eps);
            }
        }
    }

    if (tid == 0 && block_valid_rows > 0) {
        const double cos_part = block_cos_sum * inv_valid;
        const double loss_part = k_d * (static_cast<double>(block_valid_rows) * inv_valid - cos_part);
        const float loss_f = static_cast<float>(loss_part);
        if (loss_out != nullptr) {
            atomicAdd(loss_out, loss_f);
        }
        if (mean_cos_out != nullptr) {
            atomicAdd(mean_cos_out, static_cast<float>(cos_part));
        }
        accumulate_metric(metrics, metric_loss_slot, loss_f);
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Chunked (streaming online-softmax) Cross-Entropy fwd+bwd
// ---------------------------------------------------------------------------
// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(double) (256 bytes).
// Block: 1D multiple of 32 (<= 1024). Grid: (grid_x, 1, 1).
// Never materializes [B*T, V] FP32 probabilities; handles ignore_index & label_smoothing.
// `d_logits` may alias `logits` for in-place gradient overwrite.
// `loss_out` and `metrics[metric_*_slot]` are accumulated (+= via atomicAdd).
extern "C" __global__ void chunked_ce_fwd_bwd_kernel(
    const float* logits,
    const int32_t* __restrict__ targets,
    int n_tokens,
    int vocab_size,
    int ignore_index,
    float label_smoothing,
    float grad_scale,
    float* d_logits,
    float* loss_out,
    int* valid_count_out,
    float* metrics,
    int metric_loss_slot,
    int metric_valid_slot
) {
    if (n_tokens <= 0 || vocab_size <= 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0 && valid_count_out != nullptr) {
            *valid_count_out = 0;
        }
        return;
    }

    extern __shared__ double s_red[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_vocab = static_cast<size_t>(vocab_size);

    int local_valid = 0;
    for (int i = tid; i < n_tokens; i += bdim) {
        const int32_t tgt = targets[i];
        if (tgt != ignore_index && tgt >= 0 && tgt < vocab_size) {
            local_valid += 1;
        }
    }
    const int valid_count = static_cast<int>(block_sum_f64(static_cast<double>(local_valid), s_red) + 0.5);

    if (blockIdx.x == 0 && tid == 0) {
        if (valid_count_out != nullptr) {
            *valid_count_out = valid_count;
        }
        if (valid_count > 0) {
            accumulate_metric(metrics, metric_valid_slot, static_cast<float>(valid_count));
        }
    }

    if (valid_count <= 0) {
        for (int r = static_cast<int>(blockIdx.x); r < n_tokens; r += static_cast<int>(gridDim.x)) {
            const size_t off = static_cast<size_t>(r) * u_vocab;
            for (int v = tid; v < vocab_size; v += bdim) {
                d_logits[off + static_cast<size_t>(v)] = 0.0f;
            }
        }
        return;
    }

    const double ls = static_cast<double>(label_smoothing);
    const double one_minus_ls = 1.0 - ls;
    const double inv_v = 1.0 / static_cast<double>(vocab_size);
    const double ls_over_v = ls * inv_v;
    const double scale_d = static_cast<double>(grad_scale);
    const double inv_valid = 1.0 / static_cast<double>(valid_count);
    const double inv_valid_scaled = scale_d * inv_valid;

    double block_loss_sum = 0.0;

    for (int r = static_cast<int>(blockIdx.x); r < n_tokens; r += static_cast<int>(gridDim.x)) {
        const size_t off = static_cast<size_t>(r) * u_vocab;
        const int32_t tgt = targets[r];
        if (tgt == ignore_index || tgt < 0 || tgt >= vocab_size) {
            for (int v = tid; v < vocab_size; v += bdim) {
                d_logits[off + static_cast<size_t>(v)] = 0.0f;
            }
            continue;
        }

        const float* row_logits = logits + off;
        float* row_dlogits = d_logits + off;

        // Pass 1: online max, exp-sum, and raw logit sum in FP64 (zero V-sized buffer).
        double local_max = -static_cast<double>(INFINITY);
        double local_sum_exp = 0.0;
        double local_sum_val = 0.0;
        for (int v = tid; v < vocab_size; v += bdim) {
            const double x = static_cast<double>(row_logits[v]);
            local_sum_val += x;
            if (x > local_max) {
                local_sum_exp = (local_sum_exp > 0.0)
                    ? (local_sum_exp * exp(local_max - x) + 1.0)
                    : 1.0;
                local_max = x;
            } else {
                local_sum_exp += exp(x - local_max);
            }
        }

        const double row_max = block_max_f64(local_max, s_red);
        const double scaled_exp = (local_sum_exp > 0.0)
            ? (local_sum_exp * exp(local_max - row_max))
            : 0.0;
        const double sum_exp = block_sum_f64(scaled_exp, s_red);
        const double sum_val = block_sum_f64(local_sum_val, s_red);
        const double y_val = static_cast<double>(row_logits[tgt]);

        // Ensure all threads finish reading row_logits[tgt] before Pass 2 writes (aliasing safe).
        __syncthreads();

        if (tid == 0) {
            const double lse = row_max + log(sum_exp);
            const double nll_target = lse - y_val;
            const double smooth_nll = lse - (sum_val * inv_v);
            block_loss_sum += one_minus_ls * nll_target + ls * smooth_nll;
        }

        // Pass 2: stream gradients directly into d_logits.
        const double inv_sum_exp = 1.0 / sum_exp;
        for (int v = tid; v < vocab_size; v += bdim) {
            const double x = static_cast<double>(row_logits[v]);
            const double pv = exp(x - row_max) * inv_sum_exp;
            const double qv = (v == tgt) ? (one_minus_ls + ls_over_v) : ls_over_v;
            row_dlogits[v] = static_cast<float>((pv - qv) * inv_valid_scaled);
        }
    }

    if (tid == 0 && block_loss_sum != 0.0) {
        const float loss_f = static_cast<float>(block_loss_sum * inv_valid_scaled);
        if (loss_out != nullptr) {
            atomicAdd(loss_out, loss_f);
        }
        accumulate_metric(metrics, metric_loss_slot, loss_f);
    }
}

// ---------------------------------------------------------------------------
// 2. Cosine SST fwd+bwd (optional varlen valid_mask)
// ---------------------------------------------------------------------------
// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(double) (256 bytes).
// `d_pred` is overwritten (=). `loss_out`, `mean_cos_out`, `metrics` are accumulated (+=).
extern "C" __global__ void cosine_sst_fwd_bwd_kernel(
    const float* __restrict__ pred,
    const float* __restrict__ tgt,
    const uint8_t* __restrict__ valid_mask,
    int rows,
    int dim,
    float k,
    float eps,
    float* __restrict__ d_pred,
    float* loss_out,
    float* mean_cos_out,
    float* metrics,
    int metric_loss_slot
) {
    extern __shared__ double s_red[];
    cosine_sst_impl(
        pred,
        tgt,
        valid_mask,
        rows,
        dim,
        k,
        eps,
        d_pred,
        loss_out,
        mean_cos_out,
        metrics,
        metric_loss_slot,
        s_red
    );
}

// ---------------------------------------------------------------------------
// 3. SIGReg Epps-Pulley ECF fwd+bwd
// ---------------------------------------------------------------------------
// Dynamic smem required:
//   (JEPA_MAX_WARPS_PER_BLOCK + 2 * num_knots + (cache_u != 0 ? n_samples : 0)) * sizeof(double).
// `dirs` is row-major [dim, num_slices], L2-normalized per column with eps=1e-12.
// `d_z` is accumulated (+= via atomicAdd) — caller must zero before launch.
// `nv < 2` returns 0 loss and leaves `d_z` untouched.
extern "C" __global__ void sigreg_epps_pulley_fwd_bwd_kernel(
    const float* __restrict__ z,
    const uint8_t* __restrict__ valid_mask,
    const float* __restrict__ dirs,
    int n_samples,
    int dim,
    int num_slices,
    int num_knots,
    int cache_u,
    float t_max,
    float loss_scale,
    float* __restrict__ d_z,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
) {
    if (n_samples < 2 || dim <= 0 || num_slices <= 0 || num_knots < 2) {
        return;
    }

    extern __shared__ double smem[];
    double* s_red = smem;
    double* s_coeff_c = s_red + JEPA_MAX_WARPS_PER_BLOCK;
    double* s_coeff_s = s_coeff_c + num_knots;
    const bool use_cache_u = (cache_u != 0);
    double* s_u = use_cache_u ? (s_coeff_s + num_knots) : nullptr;

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t u_slices = static_cast<size_t>(num_slices);

    const int nv = count_valid_rows(valid_mask, n_samples, s_red);
    if (nv < 2) {
        return;
    }

    const double dim_scale = sqrt(static_cast<double>(dim));
    const double inv_nv = 1.0 / static_cast<double>(nv);
    const double inv_s = 1.0 / static_cast<double>(num_slices);
    const double t_max_d = static_cast<double>(t_max);
    const double dt = (2.0 * t_max_d) / static_cast<double>(num_knots - 1);
    const double w_scale = static_cast<double>(loss_scale);
    const double dir_eps = 1e-12;

    double block_loss_sum = 0.0;

    for (int s = static_cast<int>(blockIdx.x); s < num_slices; s += static_cast<int>(gridDim.x)) {
        // Compute column L2 norm of dirs[:, s].
        double local_dir_sq = 0.0;
        for (int j = tid; j < dim; j += bdim) {
            const double dj = static_cast<double>(dirs[static_cast<size_t>(j) * u_slices + static_cast<size_t>(s)]);
            local_dir_sq += dj * dj;
        }
        const double dir_sq = block_sum_f64(local_dir_sq, s_red);
        const double dir_norm = (dir_sq > 0.0) ? sqrt(dir_sq) : 0.0;
        const double inv_dir_norm = 1.0 / fmax(dir_norm, dir_eps);

        // Cache projected values u[r] = sqrt(dim) * dot(z[r], d_hat[:, s]) when cache_u != 0 (bounded by device max_optin_smem_bytes).
        if (use_cache_u) {
            for (int r = tid; r < n_samples; r += bdim) {
                if (valid_mask != nullptr && valid_mask[r] == 0u) {
                    s_u[r] = 0.0;
                    continue;
                }
                const size_t z_off = static_cast<size_t>(r) * u_dim;
                double acc = 0.0;
                for (int j = 0; j < dim; ++j) {
                    const double zj = static_cast<double>(z[z_off + static_cast<size_t>(j)]);
                    const double dj = static_cast<double>(dirs[static_cast<size_t>(j) * u_slices + static_cast<size_t>(s)]);
                    acc += zj * dj;
                }
                s_u[r] = acc * inv_dir_norm * dim_scale;
            }
            __syncthreads();
        }

        // Epps-Pulley trapezoidal integral over [-t_max, t_max].
        for (int k = 0; k < num_knots; ++k) {
            const double tk = (k + 1 == num_knots) ? t_max_d : (-t_max_d + static_cast<double>(k) * dt);
            const double wk = (k == 0 || k + 1 == num_knots) ? (0.5 * dt) : dt;
            const double phi_k = exp(-0.5 * tk * tk);

            double local_c = 0.0;
            double local_s = 0.0;
            for (int r = tid; r < n_samples; r += bdim) {
                if (valid_mask != nullptr && valid_mask[r] == 0u) {
                    continue;
                }
                double urs;
                if (use_cache_u) {
                    urs = s_u[r];
                } else {
                    const size_t z_off = static_cast<size_t>(r) * u_dim;
                    double acc = 0.0;
                    for (int j = 0; j < dim; ++j) {
                        const double zj = static_cast<double>(z[z_off + static_cast<size_t>(j)]);
                        const double dj = static_cast<double>(dirs[static_cast<size_t>(j) * u_slices + static_cast<size_t>(s)]);
                        acc += zj * dj;
                    }
                    urs = acc * inv_dir_norm * dim_scale;
                }
                const double angle = urs * tk;
                local_c += cos(angle);
                local_s += sin(angle);
            }
            const double c_mean = block_sum_f64(local_c, s_red) * inv_nv;
            const double s_mean = block_sum_f64(local_s, s_red) * inv_nv;

            if (tid == 0) {
                const double diff_c = c_mean - phi_k;
                const double err = (diff_c * diff_c + s_mean * s_mean) * phi_k;
                block_loss_sum += err * wk;
                const double common = 2.0 * inv_s * inv_nv * wk * phi_k * tk * w_scale;
                s_coeff_c[k] = common * diff_c;
                s_coeff_s[k] = common * s_mean;
            }
        }
        __syncthreads();

        // Accumulate gradient onto d_z via atomicAdd.
        for (int r = tid; r < n_samples; r += bdim) {
            if (valid_mask != nullptr && valid_mask[r] == 0u) {
                continue;
            }
            const size_t z_off = static_cast<size_t>(r) * u_dim;
            double urs;
            if (use_cache_u) {
                urs = s_u[r];
            } else {
                double acc = 0.0;
                for (int j = 0; j < dim; ++j) {
                    const double zj = static_cast<double>(z[z_off + static_cast<size_t>(j)]);
                    const double dj = static_cast<double>(dirs[static_cast<size_t>(j) * u_slices + static_cast<size_t>(s)]);
                    acc += zj * dj;
                }
                urs = acc * inv_dir_norm * dim_scale;
            }

            double d_urs = 0.0;
            for (int k = 0; k < num_knots; ++k) {
                const double tk = (k + 1 == num_knots) ? t_max_d : (-t_max_d + static_cast<double>(k) * dt);
                const double angle = urs * tk;
                d_urs += -s_coeff_c[k] * sin(angle) + s_coeff_s[k] * cos(angle);
            }
            const double scaled_du = dim_scale * d_urs * inv_dir_norm;
            for (int j = 0; j < dim; ++j) {
                const double dj = static_cast<double>(dirs[static_cast<size_t>(j) * u_slices + static_cast<size_t>(s)]);
                atomicAdd(&d_z[z_off + static_cast<size_t>(j)], static_cast<float>(scaled_du * dj));
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float loss_f = static_cast<float>(block_loss_sum * inv_s * w_scale);
        if (loss_out != nullptr) {
            atomicAdd(loss_out, loss_f);
        }
        accumulate_metric(metrics, metric_loss_slot, loss_f);
    }
}

// ---------------------------------------------------------------------------
// 4. Multi-CTA VICReg (variance + Wishart-debiased covariance) + capped-512 Uniformity
// ---------------------------------------------------------------------------
// Replaces the single-CTA kernel with 9 tiled multi-CTA kernels using <= 17 KB
// static shared memory and strict FP32/FP64 accumulation (no TF32 rounding).
// All stages accumulate (+=) into `d_z`, `loss_out`, and `metrics` without
// modifying masked rows of `d_z`.

// 4a. Count valid rows and build capped-512 even-stride subsample index map.
// Launch: grid=(1, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void vicreg_prep_mask_kernel(
    const uint8_t* __restrict__ valid_mask,
    int n_samples,
    int* __restrict__ nv_m_u_out,
    int* __restrict__ sub_orig_out
) {
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);

    const int nv = count_valid_rows(valid_mask, n_samples, s_red);
    const int m_u = (nv > 1) ? ((nv > 512) ? 512 : nv) : 0;

    if (tid == 0) {
        nv_m_u_out[0] = nv;
        nv_m_u_out[1] = m_u;
    }

    if (m_u <= 0) {
        return;
    }

    if (valid_mask == nullptr) {
        for (int i = tid; i < m_u; i += bdim) {
            sub_orig_out[i] = (nv > 512)
                ? static_cast<int>((static_cast<int64_t>(i) * static_cast<int64_t>(nv - 1)) / 511)
                : i;
        }
    } else if (tid == 0) {
        int next_slot = 0;
        int target_v = 0;
        int cur_v = 0;
        for (int r = 0; r < n_samples && next_slot < m_u; ++r) {
            if (valid_mask[r] == 0u) {
                continue;
            }
            if (cur_v == target_v) {
                sub_orig_out[next_slot] = r;
                next_slot += 1;
                if (next_slot < m_u) {
                    target_v = (nv > 512)
                        ? static_cast<int>((static_cast<int64_t>(next_slot) * static_cast<int64_t>(nv - 1)) / 511)
                        : next_slot;
                }
            }
            cur_v += 1;
        }
    }
}

// 4b. Center scaled columns (writing optional `zc_out`) and compute variance term + grad.
// Launch: grid=(dim, 1, 1), block=(256, 1, 1), smem=0 (static).
// Each CTA uniquely owns column `j = blockIdx.x`, so no atomicAdd is needed on `d_z`.
extern "C" __global__ void vicreg_center_and_var_kernel(
    const float* __restrict__ z,
    const uint8_t* __restrict__ valid_mask,
    const int* __restrict__ nv_m_u,
    int n_samples,
    int dim,
    float lambda_var,
    float* __restrict__ zc_out,
    float* __restrict__ d_z,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
) {
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int j = static_cast<int>(blockIdx.x);
    if (j >= dim) {
        return;
    }
    const int nv = nv_m_u[0];
    if (nv <= 0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const double dim_d = static_cast<double>(dim);
    const double nv_d = static_cast<double>(nv);
    const double inv_nv = 1.0 / nv_d;
    const double scale = sqrt(dim_d);
    const double lv = static_cast<double>(lambda_var);
    const double var_eps = 1e-4;

    // Pass 1: column mean of sqrt(d) * z over valid rows.
    double local_sum = 0.0;
    for (int r = tid; r < n_samples; r += bdim) {
        if (valid_mask != nullptr && valid_mask[r] == 0u) {
            continue;
        }
        local_sum += static_cast<double>(z[static_cast<size_t>(r) * u_dim + static_cast<size_t>(j)]) * scale;
    }
    const double mean_j = block_sum_f64(local_sum, s_red) * inv_nv;

    // Pass 2: optionally write centered scaled matrix `zc_out` (0 on masked rows) and sum squares.
    double local_sq = 0.0;
    for (int r = tid; r < n_samples; r += bdim) {
        const size_t idx = static_cast<size_t>(r) * u_dim + static_cast<size_t>(j);
        if (valid_mask != nullptr && valid_mask[r] == 0u) {
            if (zc_out != nullptr) {
                zc_out[idx] = 0.0f;
            }
            continue;
        }
        const double xc = static_cast<double>(z[idx]) * scale - mean_j;
        if (zc_out != nullptr) {
            zc_out[idx] = static_cast<float>(xc);
        }
        local_sq += xc * xc;
    }

    // Pass 3: variance hinge loss and gradient accumulation.
    if (lambda_var != 0.0f) {
        const double sq_sum = block_sum_f64(local_sq, s_red);
        const double std_j = sqrt(sq_sum * inv_nv + var_eps);
        const double hinge = 1.0 - std_j;
        if (hinge > 0.0) {
            if (tid == 0) {
                const float loss_f = static_cast<float>(lv * (hinge / dim_d));
                if (loss_out != nullptr) {
                    atomicAdd(loss_out, loss_f);
                }
                accumulate_metric(metrics, metric_loss_slot, loss_f);
            }
            const double coeff = -lv * scale / (dim_d * nv_d * std_j);
            for (int r = tid; r < n_samples; r += bdim) {
                if (valid_mask != nullptr && valid_mask[r] == 0u) {
                    continue;
                }
                const size_t idx = static_cast<size_t>(r) * u_dim + static_cast<size_t>(j);
                const double xc = static_cast<double>(z[idx]) * scale - mean_j;
                d_z[idx] += static_cast<float>(coeff * xc);
            }
        }
    }
}

// 4c. Tiled [dim, n_samples] x [n_samples, dim] covariance Gram matrix (zero diagonal)
// with per-tile off-diagonal squared sum reduction.
// Launch: grid=(ceil(dim/32), ceil(dim/32), 1), block=(256, 1, 1), smem=0 (8704 B static).
extern "C" __global__ void vicreg_cov_gram_tiled_kernel(
    const float* __restrict__ zc,
    const int* __restrict__ nv_m_u,
    int n_samples,
    int dim,
    float* __restrict__ cov_out,
    double* __restrict__ tile_off_sq_out
) {
    __shared__ float s_a[32][33];
    __shared__ float s_b[32][33];
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int row_base = static_cast<int>(blockIdx.y) * 32;
    const int col_base = static_cast<int>(blockIdx.x) * 32;
    const int tile_idx = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x)
                       + static_cast<int>(blockIdx.x);

    const int nv = nv_m_u[0];
    if (nv <= 1) {
        if (tid == 0) {
            tile_off_sq_out[tile_idx] = 0.0;
        }
        return;
    }

    const size_t u_dim = static_cast<size_t>(dim);
    double acc00 = 0.0, acc01 = 0.0, acc10 = 0.0, acc11 = 0.0;

    for (int k_base = 0; k_base < n_samples; k_base += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int e = tid + step * 256;
            const int kr = e >> 5;
            const int kc = e & 31;
            const int row_idx = k_base + kr;
            const int col_a = row_base + kc;
            const int col_b = col_base + kc;
            s_a[kr][kc] = (row_idx < n_samples && col_a < dim)
                ? zc[static_cast<size_t>(row_idx) * u_dim + static_cast<size_t>(col_a)]
                : 0.0f;
            s_b[kr][kc] = (row_idx < n_samples && col_b < dim)
                ? zc[static_cast<size_t>(row_idx) * u_dim + static_cast<size_t>(col_b)]
                : 0.0f;
        }
        __syncthreads();

        float t00 = 0.0f, t01 = 0.0f, t10 = 0.0f, t11 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float a0 = s_a[kk][ty * 2];
            const float a1 = s_a[kk][ty * 2 + 1];
            const float b0 = s_b[kk][tx * 2];
            const float b1 = s_b[kk][tx * 2 + 1];
            t00 += a0 * b0;
            t01 += a0 * b1;
            t10 += a1 * b0;
            t11 += a1 * b1;
        }
        acc00 += static_cast<double>(t00);
        acc01 += static_cast<double>(t01);
        acc10 += static_cast<double>(t10);
        acc11 += static_cast<double>(t11);
        __syncthreads();
    }

    const double inv_nm1 = 1.0 / static_cast<double>(nv - 1);
    const int r0 = row_base + ty * 2;
    const int c0 = col_base + tx * 2;
    const double accs[4] = {acc00, acc01, acc10, acc11};
    const int rs[4] = {r0, r0, r0 + 1, r0 + 1};
    const int cs[4] = {c0, c0 + 1, c0, c0 + 1};
    double local_off_sq = 0.0;

    #pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        const int ro = rs[idx];
        const int co = cs[idx];
        if (ro < dim && co < dim) {
            const size_t out_idx = static_cast<size_t>(ro) * u_dim + static_cast<size_t>(co);
            if (ro == co) {
                cov_out[out_idx] = 0.0f;
            } else {
                const double c = accs[idx] * inv_nm1;
                cov_out[out_idx] = static_cast<float>(c);
                local_off_sq += c * c;
            }
        }
    }

    const double tile_sq = block_sum_f64(local_off_sq, s_red);
    if (tid == 0) {
        tile_off_sq_out[tile_idx] = tile_sq;
    }
}

// 4d. Deterministic reduction of Wishart-debiased covariance loss and backward gate scalar.
// Launch: grid=(1, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void vicreg_cov_loss_gate_kernel(
    const double* __restrict__ tile_off_sq,
    const int* __restrict__ nv_m_u,
    int num_tiles,
    int dim,
    float lambda_cov,
    float* __restrict__ cov_bwd_scale_out,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
) {
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int nv = nv_m_u[0];

    if (nv <= 1) {
        if (tid == 0) {
            cov_bwd_scale_out[0] = 0.0f;
        }
        return;
    }

    double local_sq = 0.0;
    for (int i = tid; i < num_tiles; i += bdim) {
        local_sq += tile_off_sq[i];
    }
    const double off_diag_sq = block_sum_f64(local_sq, s_red);

    if (tid == 0) {
        const double dim_d = static_cast<double>(dim);
        const double nm1 = static_cast<double>(nv - 1);
        const double raw_cov = off_diag_sq / dim_d;
        const double bias = static_cast<double>(dim - 1) / nm1;
        const double cov_loss = raw_cov - bias;
        if (cov_loss > 0.0) {
            const double lc = static_cast<double>(lambda_cov);
            const float loss_f = static_cast<float>(lc * cov_loss);
            if (loss_out != nullptr) {
                atomicAdd(loss_out, loss_f);
            }
            accumulate_metric(metrics, metric_loss_slot, loss_f);
            cov_bwd_scale_out[0] = static_cast<float>((4.0 * lc * sqrt(dim_d)) / (dim_d * nm1));
        } else {
            cov_bwd_scale_out[0] = 0.0f;
        }
    }
}

// 4e. Tiled [n_samples, dim] x [dim, dim] covariance backward GEMM into `d_z`.
// Launch: grid=(ceil(n_samples/32), ceil(dim/32), 1), block=(256, 1, 1), smem=0 (8448 B static).
extern "C" __global__ void vicreg_cov_bwd_tiled_kernel(
    const float* __restrict__ zc,
    const float* __restrict__ cov,
    const uint8_t* __restrict__ valid_mask,
    const float* __restrict__ cov_bwd_scale,
    int n_samples,
    int dim,
    float* __restrict__ d_z
) {
    const float scale = cov_bwd_scale[0];
    if (scale == 0.0f) {
        return;
    }

    __shared__ float s_zc[32][33];
    __shared__ float s_cov[32][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int row_base = static_cast<int>(blockIdx.x) * 32;
    const int col_base = static_cast<int>(blockIdx.y) * 32;
    const size_t u_dim = static_cast<size_t>(dim);

    double acc00 = 0.0, acc01 = 0.0, acc10 = 0.0, acc11 = 0.0;

    for (int k_base = 0; k_base < dim; k_base += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int e = tid + step * 256;
            const int kr = e >> 5;
            const int kc = e & 31;
            const int z_r = row_base + kr;
            const int z_c = k_base + kc;
            const int c_r = k_base + kr;
            const int c_c = col_base + kc;
            s_zc[kr][kc] = (z_r < n_samples && z_c < dim)
                ? zc[static_cast<size_t>(z_r) * u_dim + static_cast<size_t>(z_c)]
                : 0.0f;
            s_cov[kr][kc] = (c_r < dim && c_c < dim)
                ? cov[static_cast<size_t>(c_r) * u_dim + static_cast<size_t>(c_c)]
                : 0.0f;
        }
        __syncthreads();

        float t00 = 0.0f, t01 = 0.0f, t10 = 0.0f, t11 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float a0 = s_zc[ty * 2][kk];
            const float a1 = s_zc[ty * 2 + 1][kk];
            const float b0 = s_cov[kk][tx * 2];
            const float b1 = s_cov[kk][tx * 2 + 1];
            t00 += a0 * b0;
            t01 += a0 * b1;
            t10 += a1 * b0;
            t11 += a1 * b1;
        }
        acc00 += static_cast<double>(t00);
        acc01 += static_cast<double>(t01);
        acc10 += static_cast<double>(t10);
        acc11 += static_cast<double>(t11);
        __syncthreads();
    }

    const int r0 = row_base + ty * 2;
    const int c0 = col_base + tx * 2;
    const double scale_d = static_cast<double>(scale);
    const double accs[4] = {acc00, acc01, acc10, acc11};
    const int rs[4] = {r0, r0, r0 + 1, r0 + 1};
    const int cs[4] = {c0, c0 + 1, c0, c0 + 1};

    #pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        const int ro = rs[idx];
        const int co = cs[idx];
        if (ro < n_samples && co < dim && (valid_mask == nullptr || valid_mask[ro] != 0u)) {
            d_z[static_cast<size_t>(ro) * u_dim + static_cast<size_t>(co)] +=
                static_cast<float>(scale_d * accs[idx]);
        }
    }
}

// 4f. Gather and L2-normalize up to 512 subsampled rows in FP64.
// Launch: grid=(512, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void vicreg_unif_norm_gather_kernel(
    const float* __restrict__ z,
    const int* __restrict__ nv_m_u,
    const int* __restrict__ sub_orig,
    int dim,
    double* __restrict__ z_u_out,
    double* __restrict__ norms_out
) {
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int m_u = nv_m_u[1];
    const int p = static_cast<int>(blockIdx.x);
    if (m_u <= 1 || p >= m_u) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t src_off = static_cast<size_t>(sub_orig[p]) * u_dim;
    const size_t dst_off = static_cast<size_t>(p) * u_dim;

    double local_sq = 0.0;
    for (int j = tid; j < dim; j += bdim) {
        const double v = static_cast<double>(z[src_off + static_cast<size_t>(j)]);
        local_sq += v * v;
    }
    const double sq_sum = block_sum_f64(local_sq, s_red);
    const double norm = (sq_sum > 0.0) ? sqrt(sq_sum) : 0.0;
    if (tid == 0) {
        norms_out[p] = norm;
    }
    const double inv_denom = 1.0 / fmax(norm, 1e-12);
    for (int j = tid; j < dim; j += bdim) {
        z_u_out[dst_off + static_cast<size_t>(j)] =
            static_cast<double>(z[src_off + static_cast<size_t>(j)]) * inv_denom;
    }
}

// 4g. Tiled FP64 pairwise dot products [m_u, dim] x [dim, m_u] into [512, 512] stride buffer.
// Launch: grid=(16, 16, 1), block=(256, 1, 1), smem=0 (16896 B static).
extern "C" __global__ void vicreg_unif_dots_tiled_kernel(
    const double* __restrict__ z_u,
    const int* __restrict__ nv_m_u,
    int dim,
    double* __restrict__ dots_out
) {
    const int m_u = nv_m_u[1];
    const int tile_p = static_cast<int>(blockIdx.y) * 32;
    const int tile_q = static_cast<int>(blockIdx.x) * 32;
    if (m_u <= 1 || tile_p >= m_u || tile_q >= m_u) {
        return;
    }

    __shared__ double s_p[32][33];
    __shared__ double s_q[32][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const size_t u_dim = static_cast<size_t>(dim);

    double acc00 = 0.0, acc01 = 0.0, acc10 = 0.0, acc11 = 0.0;

    for (int k_base = 0; k_base < dim; k_base += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int e = tid + step * 256;
            const int kr = e >> 5;
            const int kc = e & 31;
            const int p_idx = tile_p + kr;
            const int q_idx = tile_q + kr;
            const int j_idx = k_base + kc;
            s_p[kr][kc] = (p_idx < m_u && j_idx < dim)
                ? z_u[static_cast<size_t>(p_idx) * u_dim + static_cast<size_t>(j_idx)]
                : 0.0;
            s_q[kr][kc] = (q_idx < m_u && j_idx < dim)
                ? z_u[static_cast<size_t>(q_idx) * u_dim + static_cast<size_t>(j_idx)]
                : 0.0;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const double a0 = s_p[ty * 2][kk];
            const double a1 = s_p[ty * 2 + 1][kk];
            const double b0 = s_q[tx * 2][kk];
            const double b1 = s_q[tx * 2 + 1][kk];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
        }
        __syncthreads();
    }

    const int p0 = tile_p + ty * 2;
    const int q0 = tile_q + tx * 2;
    const double accs[4] = {acc00, acc01, acc10, acc11};
    const int ps[4] = {p0, p0, p0 + 1, p0 + 1};
    const int qs[4] = {q0, q0 + 1, q0, q0 + 1};

    #pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        const int pi = ps[idx];
        const int qi = qs[idx];
        if (pi < m_u && qi < m_u) {
            dots_out[static_cast<size_t>(pi) * 512 + static_cast<size_t>(qi)] = accs[idx];
        }
    }
}

// 4h. Numerically stable log-sum-exp uniformity loss over unordered off-diagonal pairs.
// Launch: grid=(1, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void vicreg_unif_lse_kernel(
    const double* __restrict__ dots,
    const int* __restrict__ nv_m_u,
    float lambda_unif,
    double* __restrict__ unif_meta_out,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
) {
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int m_u = nv_m_u[1];

    if (m_u <= 1) {
        if (tid == 0) {
            unif_meta_out[0] = 0.0;
            unif_meta_out[1] = 0.0;
            unif_meta_out[2] = 0.0;
        }
        return;
    }

    double local_max_logit = -static_cast<double>(INFINITY);
    for (int p = 0; p < m_u; ++p) {
        const size_t row_off = static_cast<size_t>(p) * 512;
        for (int q = p + 1 + tid; q < m_u; q += bdim) {
            const double dot = dots[row_off + static_cast<size_t>(q)];
            const double sq_dist = fmax(2.0 - 2.0 * dot, 0.0);
            const double logit = -2.0 * sq_dist;
            if (logit > local_max_logit) {
                local_max_logit = logit;
            }
        }
    }
    const double max_logit = block_max_f64(local_max_logit, s_red);

    double local_sum_exp = 0.0;
    for (int p = 0; p < m_u; ++p) {
        const size_t row_off = static_cast<size_t>(p) * 512;
        for (int q = p + 1 + tid; q < m_u; q += bdim) {
            const double dot = dots[row_off + static_cast<size_t>(q)];
            const double sq_dist = fmax(2.0 - 2.0 * dot, 0.0);
            const double logit = -2.0 * sq_dist;
            local_sum_exp += 2.0 * exp(logit - max_logit);
        }
    }
    const double sum_exp = block_sum_f64(local_sum_exp, s_red);

    if (tid == 0) {
        const double lse = max_logit + log(sum_exp);
        const double n_pairs = static_cast<double>(m_u) * static_cast<double>(m_u - 1);
        const double unif_loss = lse - log(n_pairs) + 4.0;
        if (unif_loss > 0.0) {
            const float loss_f = static_cast<float>(static_cast<double>(lambda_unif) * unif_loss);
            if (loss_out != nullptr) {
                atomicAdd(loss_out, loss_f);
            }
            accumulate_metric(metrics, metric_loss_slot, loss_f);
            unif_meta_out[0] = max_logit;
            unif_meta_out[1] = 1.0 / sum_exp;
            unif_meta_out[2] = 1.0;
        } else {
            unif_meta_out[0] = 0.0;
            unif_meta_out[1] = 0.0;
            unif_meta_out[2] = 0.0;
        }
    }
}

// 4i. Uniformity backward pass across 512 CTAs (distinct `sub_orig[p]` -> zero atomics).
// Launch: grid=(512, 1, 1), block=(256, 1, 1), smem=0 (4352 B static).
extern "C" __global__ void vicreg_unif_bwd_kernel(
    const double* __restrict__ z_u,
    const double* __restrict__ norms,
    const double* __restrict__ dots,
    const int* __restrict__ nv_m_u,
    const int* __restrict__ sub_orig,
    const double* __restrict__ unif_meta,
    int dim,
    float lambda_unif,
    float* __restrict__ d_z
) {
    const int m_u = nv_m_u[1];
    const int p = static_cast<int>(blockIdx.x);
    if (m_u <= 1 || p >= m_u || unif_meta[2] == 0.0) {
        return;
    }

    __shared__ double s_w[512];
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t dot_row = static_cast<size_t>(p) * 512;
    const double max_logit = unif_meta[0];
    const double inv_sum_exp = unif_meta[1];
    const double lu = static_cast<double>(lambda_unif);
    const double unif_eps = 1e-12;

    for (int q = tid; q < m_u; q += bdim) {
        if (q == p) {
            s_w[q] = 0.0;
        } else {
            const double dot = dots[dot_row + static_cast<size_t>(q)];
            const double raw_sq = 2.0 - 2.0 * dot;
            s_w[q] = (raw_sq > 0.0)
                ? (8.0 * lu * exp(-2.0 * raw_sq - max_logit) * inv_sum_exp)
                : 0.0;
        }
    }
    __syncthreads();

    const size_t p_u_off = static_cast<size_t>(p) * u_dim;
    double local_dot_gz = 0.0;
    for (int j = tid; j < dim; j += bdim) {
        double d_zu_pj = 0.0;
        for (int q = 0; q < m_u; ++q) {
            const double wq = s_w[q];
            if (wq != 0.0) {
                d_zu_pj += wq * z_u[static_cast<size_t>(q) * u_dim + static_cast<size_t>(j)];
            }
        }
        local_dot_gz += d_zu_pj * z_u[p_u_off + static_cast<size_t>(j)];
    }
    const double dot_gz = block_sum_f64(local_dot_gz, s_red);

    const double norm_p = norms[p];
    const size_t dst_off = static_cast<size_t>(sub_orig[p]) * u_dim;
    for (int j = tid; j < dim; j += bdim) {
        double d_zu_pj = 0.0;
        for (int q = 0; q < m_u; ++q) {
            const double wq = s_w[q];
            if (wq != 0.0) {
                d_zu_pj += wq * z_u[static_cast<size_t>(q) * u_dim + static_cast<size_t>(j)];
            }
        }
        const double g_z = (norm_p > unif_eps)
            ? ((d_zu_pj - dot_gz * z_u[p_u_off + static_cast<size_t>(j)]) / norm_p)
            : (d_zu_pj / unif_eps);
        d_z[dst_off + static_cast<size_t>(j)] += static_cast<float>(g_z);
    }
}

// ---------------------------------------------------------------------------
// 5. Variable-length adaptive_avg_pool1d + L2 normalize (eps = 1e-6)
// ---------------------------------------------------------------------------
// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(double) (256 bytes).
// Grid: 1D stride over b * m_steps. Block: multiple of 32 (<= 1024).
extern "C" __global__ void adaptive_avg_pool1d_varlen_fwd_kernel(
    const float* __restrict__ z_ans,
    const int32_t* __restrict__ ans_lens,
    int b,
    int max_len,
    int m_steps,
    int dim,
    float eps,
    float* __restrict__ out
) {
    if (b <= 0 || max_len <= 0 || m_steps <= 0 || dim <= 0) {
        return;
    }

    extern __shared__ double s_red[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int total = b * m_steps;
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t u_max_len = static_cast<size_t>(max_len);
    const size_t u_m = static_cast<size_t>(m_steps);
    const double eps_d = static_cast<double>(eps);

    for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
        const int bi = idx / m_steps;
        const int k = idx - bi * m_steps;
        const int seq_len = ans_lens[bi];
        const size_t out_off = (static_cast<size_t>(bi) * u_m + static_cast<size_t>(k)) * u_dim;

        if (seq_len <= 0 || seq_len > max_len) {
            for (int j = tid; j < dim; j += bdim) {
                out[out_off + static_cast<size_t>(j)] = 0.0f;
            }
            continue;
        }

        const int64_t l64 = static_cast<int64_t>(seq_len);
        const int64_t m64 = static_cast<int64_t>(m_steps);
        const int64_t k64 = static_cast<int64_t>(k);
        const int start = static_cast<int>((k64 * l64) / m64);
        int end = static_cast<int>(((k64 + 1) * l64 + m64 - 1) / m64);
        if (end > seq_len) {
            end = seq_len;
        }
        const int count = end - start;
        if (count <= 0) {
            for (int j = tid; j < dim; j += bdim) {
                out[out_off + static_cast<size_t>(j)] = 0.0f;
            }
            continue;
        }

        const double inv_count = 1.0 / static_cast<double>(count);
        const size_t batch_in_off = static_cast<size_t>(bi) * u_max_len * u_dim;

        double local_sq = 0.0;
        for (int j = tid; j < dim; j += bdim) {
            double sum = 0.0;
            for (int t = start; t < end; ++t) {
                sum += static_cast<double>(z_ans[batch_in_off + static_cast<size_t>(t) * u_dim + static_cast<size_t>(j)]);
            }
            const double mean_j = sum * inv_count;
            local_sq += mean_j * mean_j;
        }
        const double sq_sum = block_sum_f64(local_sq, s_red);
        const double inv_norm = 1.0 / fmax((sq_sum > 0.0) ? sqrt(sq_sum) : 0.0, eps_d);

        for (int j = tid; j < dim; j += bdim) {
            double sum = 0.0;
            for (int t = start; t < end; ++t) {
                sum += static_cast<double>(z_ans[batch_in_off + static_cast<size_t>(t) * u_dim + static_cast<size_t>(j)]);
            }
            out[out_off + static_cast<size_t>(j)] = static_cast<float>(sum * inv_count * inv_norm);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. InfoNCE single-direction (q -> a) fwd+bwd over mean_m L2-normed latents
// ---------------------------------------------------------------------------
// Dynamic smem required:
//   (JEPA_MAX_WARPS_PER_BLOCK + 3 * d + b) * sizeof(double).
// `d_p_rollout` is overwritten (=). `loss_out` and `metrics` are accumulated (+=).
// Returns 0 loss and zeros `d_p_rollout` when b < 2.
extern "C" __global__ void infonce_fwd_bwd_kernel(
    const float* __restrict__ p_rollout,
    const float* __restrict__ z_chunks,
    int b,
    int m,
    int d,
    float temp,
    float eps,
    float loss_scale,
    float* __restrict__ d_p_rollout,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
) {
    if (b <= 0 || m <= 0 || d <= 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_m = static_cast<size_t>(m);
    const size_t u_d = static_cast<size_t>(d);

    if (b < 2) {
        const size_t total = static_cast<size_t>(b) * u_m * u_d;
        for (size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(bdim) + static_cast<size_t>(tid);
             idx < total;
             idx += static_cast<size_t>(gridDim.x) * static_cast<size_t>(bdim)) {
            d_p_rollout[idx] = 0.0f;
        }
        return;
    }

    extern __shared__ double smem[];
    double* s_red = smem;
    double* s_q = s_red + JEPA_MAX_WARPS_PER_BLOCK;
    double* s_a = s_q + d;
    double* s_dq = s_a + d;
    double* s_logits = s_dq + d;

    const double inv_m = 1.0 / static_cast<double>(m);
    const double inv_b = 1.0 / static_cast<double>(b);
    const double inv_temp = 1.0 / static_cast<double>(temp);
    const double eps_d = static_cast<double>(eps);
    const double w_scale = static_cast<double>(loss_scale);

    double block_loss_sum = 0.0;

    for (int i = static_cast<int>(blockIdx.x); i < b; i += static_cast<int>(gridDim.x)) {
        // Compute mean_m(p_rollout[i]) and its L2 norm.
        double local_q_sq = 0.0;
        for (int j = tid; j < d; j += bdim) {
            double sum = 0.0;
            for (int s = 0; s < m; ++s) {
                sum += static_cast<double>(
                    p_rollout[(static_cast<size_t>(i) * u_m + static_cast<size_t>(s)) * u_d + static_cast<size_t>(j)]
                );
            }
            const double qv = sum * inv_m;
            s_q[j] = qv;
            local_q_sq += qv * qv;
        }
        const double q_sq = block_sum_f64(local_q_sq, s_red);
        const double q_norm = (q_sq > 0.0) ? sqrt(q_sq) : 0.0;
        const double inv_qn = 1.0 / fmax(q_norm, eps_d);
        for (int j = tid; j < d; j += bdim) {
            s_q[j] *= inv_qn;
        }
        __syncthreads();

        // Pass 1: compute logits[c] = dot(q_emb[i], a_emb[c]) / temp and row max.
        double max_logit = -static_cast<double>(INFINITY);
        for (int c = 0; c < b; ++c) {
            double local_a_sq = 0.0;
            double local_dot = 0.0;
            for (int j = tid; j < d; j += bdim) {
                double sum = 0.0;
                for (int s = 0; s < m; ++s) {
                    sum += static_cast<double>(
                        z_chunks[(static_cast<size_t>(c) * u_m + static_cast<size_t>(s)) * u_d + static_cast<size_t>(j)]
                    );
                }
                const double av = sum * inv_m;
                local_a_sq += av * av;
                local_dot += s_q[j] * av;
            }
            const double a_sq = block_sum_f64(local_a_sq, s_red);
            const double dot_raw = block_sum_f64(local_dot, s_red);
            const double a_norm = (a_sq > 0.0) ? sqrt(a_sq) : 0.0;
            const double lc = (dot_raw / fmax(a_norm, eps_d)) * inv_temp;
            if (tid == 0) {
                s_logits[c] = lc;
            }
            if (lc > max_logit) {
                max_logit = lc;
            }
        }
        __syncthreads();

        // Softmax over c in [0, b).
        double local_sum_exp = 0.0;
        for (int c = tid; c < b; c += bdim) {
            local_sum_exp += exp(s_logits[c] - max_logit);
        }
        const double sum_exp = block_sum_f64(local_sum_exp, s_red);
        const double inv_sum_exp = 1.0 / sum_exp;
        const double li = s_logits[i];
        __syncthreads();
        if (tid == 0) {
            block_loss_sum += -(li - max_logit - log(sum_exp));
        }
        for (int c = tid; c < b; c += bdim) {
            s_logits[c] = exp(s_logits[c] - max_logit) * inv_sum_exp;
        }
        __syncthreads();

        // Pass 2: accumulate d_qemb[j] = sum_c inv_b * (probs[c] - (c == i)) * inv_temp * w_scale * a_emb[c, j].
        for (int j = tid; j < d; j += bdim) {
            s_dq[j] = 0.0;
        }
        __syncthreads();

        for (int c = 0; c < b; ++c) {
            double local_a_sq = 0.0;
            for (int j = tid; j < d; j += bdim) {
                double sum = 0.0;
                for (int s = 0; s < m; ++s) {
                    sum += static_cast<double>(
                        z_chunks[(static_cast<size_t>(c) * u_m + static_cast<size_t>(s)) * u_d + static_cast<size_t>(j)]
                    );
                }
                const double av = sum * inv_m;
                s_a[j] = av;
                local_a_sq += av * av;
            }
            const double a_sq = block_sum_f64(local_a_sq, s_red);
            const double a_norm = (a_sq > 0.0) ? sqrt(a_sq) : 0.0;
            const double inv_an = 1.0 / fmax(a_norm, eps_d);
            const double target = (c == i) ? 1.0 : 0.0;
            const double d_logit = inv_b * (s_logits[c] - target) * inv_temp * w_scale;
            for (int j = tid; j < d; j += bdim) {
                s_dq[j] += d_logit * (s_a[j] * inv_an);
            }
            __syncthreads();
        }

        // Backprop through L2 normalize and mean over m.
        double local_dot_gq = 0.0;
        if (q_norm > eps_d) {
            for (int j = tid; j < d; j += bdim) {
                local_dot_gq += s_dq[j] * s_q[j];
            }
        }
        const double dot_gq = block_sum_f64(local_dot_gq, s_red);
        const double inv_scale = (q_norm > eps_d) ? (inv_m / q_norm) : (inv_m / eps_d);

        for (int j = tid; j < d; j += bdim) {
            const float g_j = static_cast<float>((s_dq[j] - dot_gq * s_q[j]) * inv_scale);
            for (int s = 0; s < m; ++s) {
                d_p_rollout[(static_cast<size_t>(i) * u_m + static_cast<size_t>(s)) * u_d + static_cast<size_t>(j)] = g_j;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float loss_f = static_cast<float>(block_loss_sum * inv_b * w_scale);
        if (loss_out != nullptr) {
            atomicAdd(loss_out, loss_f);
        }
        accumulate_metric(metrics, metric_loss_slot, loss_f);
    }
}

// ---------------------------------------------------------------------------
// 7. Latent Anchor Loss: mean(1 - cosine_similarity(latents, z_ref))
// ---------------------------------------------------------------------------
// Dynamic smem required: JEPA_MAX_WARPS_PER_BLOCK * sizeof(double) (256 bytes).
// `d_latents` is overwritten (=). `loss_out` and `metrics` are accumulated (+=).
extern "C" __global__ void latent_anchor_fwd_bwd_kernel(
    const float* __restrict__ latents,
    const float* __restrict__ z_ref,
    int rows,
    int dim,
    float weight,
    float eps,
    float* __restrict__ d_latents,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
) {
    extern __shared__ double s_red[];
    cosine_sst_impl(
        latents,
        z_ref,
        nullptr,
        rows,
        dim,
        weight,
        eps,
        d_latents,
        loss_out,
        nullptr,
        metrics,
        metric_loss_slot,
        s_red
    );
}
