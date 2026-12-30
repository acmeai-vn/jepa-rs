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
// - weak_sigreg_normalize_dirs_kernel / project / center / cov_diff / bwd (pure FP32)
// - polarreg_norm_gather / pairwise_dots / bitonic_sort_f32_u32_step / dir_* / radial_* (pure FP32)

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
    JEPA_WEAVE_PARAMS
) {
    if (n_tokens <= 0 || vocab_size <= 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0 && valid_count_out != nullptr) {
            *valid_count_out = 0;
        }
        return;
    }
    JEPA_WEAVE_INIT();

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
        JEPA_WEAVE_BEGIN(t_ce_lse);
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
        JEPA_WEAVE_END(WEAVE_KID_CE_INPLACE, WEAVE_PID_LOGSUMEXP, t_ce_lse);

        if (tid == 0) {
            const double lse = row_max + log(sum_exp);
            const double nll_target = lse - y_val;
            const double smooth_nll = lse - (sum_val * inv_v);
            block_loss_sum += one_minus_ls * nll_target + ls * smooth_nll;
        }

        // Pass 2: stream gradients directly into d_logits.
        JEPA_WEAVE_BEGIN(t_ce_grad);
        const double inv_sum_exp = 1.0 / sum_exp;
        for (int v = tid; v < vocab_size; v += bdim) {
            const double x = static_cast<double>(row_logits[v]);
            const double pv = exp(x - row_max) * inv_sum_exp;
            const double qv = (v == tgt) ? (one_minus_ls + ls_over_v) : ls_over_v;
            row_dlogits[v] = static_cast<float>((pv - qv) * inv_valid_scaled);
        }
        JEPA_WEAVE_END(WEAVE_KID_CE_INPLACE, WEAVE_PID_GRAD_STORE, t_ce_grad);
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
// Launch: grid=(ceil(dim/32), 1, 1), block=(256, 1, 1), smem=0 (1060 B static).
// 1D block layout keeps `threadIdx.x >> 5` warp IDs unique for WeaveProfiler.
// Each CTA owns a 32-column coalesced tile `[col_base .. col_base + 32)`, so no
// atomicAdd is needed on `d_z` and memory accesses across each warp are 128B-coalesced.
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
    JEPA_WEAVE_PARAMS
) {
    __shared__ float s_col[8][33];
    __shared__ int s_any_active;

    const int nv = nv_m_u[0];
    if (nv <= 0) {
        return;
    }
    JEPA_WEAVE_INIT();
    JEPA_WEAVE_BEGIN(t_vic_stats);

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 31;
    const int ty = tid >> 5;
    const int col = static_cast<int>(blockIdx.x) * 32 + tx;
    const bool active_col = (col < dim);
    const size_t u_dim = static_cast<size_t>(dim);
    const float dim_f = static_cast<float>(dim);
    const float nv_f = static_cast<float>(nv);
    const float inv_nv = __fdiv_rn(1.0f, nv_f);
    const float scale = __fsqrt_rn(dim_f);
    const float var_eps = 1e-4f;

    // Pass 1: column mean of sqrt(d) * z over valid rows (coalesced across 32 columns).
    float local_sum = 0.0f;
    if (active_col) {
        for (int r = ty; r < n_samples; r += 8) {
            if (valid_mask != nullptr && valid_mask[r] == 0u) {
                continue;
            }
            local_sum += z[static_cast<size_t>(r) * u_dim + static_cast<size_t>(col)] * scale;
        }
    }
    s_col[ty][tx] = local_sum;
    __syncthreads();

    if (ty == 0) {
        float col_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            col_sum += s_col[w][tx];
        }
        s_col[0][tx] = col_sum * inv_nv;
    }
    __syncthreads();
    const float mean_j = s_col[0][tx];

    // Pass 2: optionally write centered scaled matrix `zc_out` (0 on masked rows) and sum squares.
    float local_sq = 0.0f;
    if (active_col) {
        for (int r = ty; r < n_samples; r += 8) {
            const size_t idx = static_cast<size_t>(r) * u_dim + static_cast<size_t>(col);
            if (valid_mask != nullptr && valid_mask[r] == 0u) {
                if (zc_out != nullptr) {
                    zc_out[idx] = 0.0f;
                }
                continue;
            }
            const float xc = z[idx] * scale - mean_j;
            if (zc_out != nullptr) {
                zc_out[idx] = xc;
            }
            local_sq += xc * xc;
        }
    }

    // Pass 3: variance hinge loss and gradient accumulation.
    if (lambda_var != 0.0f) {
        s_col[ty][tx] = local_sq;
        __syncthreads();

        if (ty == 0) {
            float sq_sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sq_sum += s_col[w][tx];
            }
            const float std_j = __fsqrt_rn(sq_sum * inv_nv + var_eps);
            const float hinge = 1.0f - std_j;
            const bool col_has_hinge = active_col && (hinge > 0.0f);
            s_col[0][tx] = col_has_hinge
                ? __fdiv_rn(-lambda_var * scale, dim_f * nv_f * std_j)
                : 0.0f;
            // Must execute across all 32 lanes of warp 0 (outside `if (tx == 0)`).
            const unsigned active_mask = __ballot_sync(JEPA_FULL_WARP_MASK, col_has_hinge);
            const float tile_loss = warp_sum(
                col_has_hinge ? (lambda_var * __fdiv_rn(hinge, dim_f)) : 0.0f
            );
            if (tx == 0) {
                s_any_active = (active_mask != 0u) ? 1 : 0;
                if (tile_loss > 0.0f) {
                    if (loss_out != nullptr) {
                        atomicAdd(loss_out, tile_loss);
                    }
                    accumulate_metric(metrics, metric_loss_slot, tile_loss);
                }
            }
        }
        __syncthreads();

        if (s_any_active != 0) {
            const float coeff = s_col[0][tx];
            if (active_col && coeff != 0.0f) {
                for (int r = ty; r < n_samples; r += 8) {
                    if (valid_mask != nullptr && valid_mask[r] == 0u) {
                        continue;
                    }
                    const size_t idx = static_cast<size_t>(r) * u_dim + static_cast<size_t>(col);
                    const float xc = (zc_out != nullptr)
                        ? zc_out[idx]
                        : (z[idx] * scale - mean_j);
                    d_z[idx] += coeff * xc;
                }
            }
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_VICREG_TILED, WEAVE_PID_STATS_REDUCE, t_vic_stats);
}

// 4c. Tiled [dim, n_samples] x [n_samples, dim] covariance Gram matrix (zero diagonal)
// with per-tile off-diagonal squared sum reduction in pure FP32.
// Launch: grid=(ceil(dim/32), ceil(dim/32), 1), block=(256, 1, 1), smem=0 (8576 B static).
extern "C" __global__ void vicreg_cov_gram_tiled_kernel(
    const float* __restrict__ zc,
    const int* __restrict__ nv_m_u,
    int n_samples,
    int dim,
    float* __restrict__ cov_out,
    float* __restrict__ tile_off_sq_out
    JEPA_WEAVE_PARAMS
) {
    __shared__ float s_a[32][33];
    __shared__ float s_b[32][33];
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];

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
            tile_off_sq_out[tile_idx] = 0.0f;
        }
        return;
    }
    JEPA_WEAVE_INIT();
    JEPA_WEAVE_BEGIN(t_vic_cov);

    const size_t u_dim = static_cast<size_t>(dim);
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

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

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float a0 = s_a[kk][ty * 2];
            const float a1 = s_a[kk][ty * 2 + 1];
            const float b0 = s_b[kk][tx * 2];
            const float b1 = s_b[kk][tx * 2 + 1];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
        }
        __syncthreads();
    }

    const float inv_nm1 = __fdiv_rn(1.0f, static_cast<float>(nv - 1));
    const int r0 = row_base + ty * 2;
    const int c0 = col_base + tx * 2;
    const float accs[4] = {acc00, acc01, acc10, acc11};
    const int rs[4] = {r0, r0, r0 + 1, r0 + 1};
    const int cs[4] = {c0, c0 + 1, c0, c0 + 1};
    float local_off_sq = 0.0f;

    #pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        const int ro = rs[idx];
        const int co = cs[idx];
        if (ro < dim && co < dim) {
            const size_t out_idx = static_cast<size_t>(ro) * u_dim + static_cast<size_t>(co);
            if (ro == co) {
                cov_out[out_idx] = 0.0f;
            } else {
                const float c = accs[idx] * inv_nm1;
                cov_out[out_idx] = c;
                local_off_sq += c * c;
            }
        }
    }

    const float tile_sq = block_sum(local_off_sq, s_red);
    if (tid == 0) {
        tile_off_sq_out[tile_idx] = tile_sq;
    }
    JEPA_WEAVE_END(WEAVE_KID_VICREG_TILED, WEAVE_PID_COV_UNIF, t_vic_cov);
}

// 4d. Deterministic reduction of Wishart-debiased covariance loss and backward gate scalar.
// Keeps FP64 internally inside this single CTA (<= 400 tiles, < 1 us) to avoid cancellation
// in `raw_cov - bias`.
// Launch: grid=(1, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void vicreg_cov_loss_gate_kernel(
    const float* __restrict__ tile_off_sq,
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
        local_sq += static_cast<double>(tile_off_sq[i]);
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

// 4e. Tiled [n_samples, dim] x [dim, dim] covariance backward GEMM into `d_z` (pure FP32).
// Launch: grid=(ceil(n_samples/32), ceil(dim/32), 1), block=(256, 1, 1), smem=0 (8448 B static).
extern "C" __global__ void vicreg_cov_bwd_tiled_kernel(
    const float* __restrict__ zc,
    const float* __restrict__ cov,
    const uint8_t* __restrict__ valid_mask,
    const float* __restrict__ cov_bwd_scale,
    int n_samples,
    int dim,
    float* __restrict__ d_z
    JEPA_WEAVE_PARAMS
) {
    const float scale = cov_bwd_scale[0];
    if (scale == 0.0f) {
        return;
    }
    JEPA_WEAVE_INIT();
    JEPA_WEAVE_BEGIN(t_vic_bwd);

    __shared__ float s_zc[32][33];
    __shared__ float s_cov[32][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int row_base = static_cast<int>(blockIdx.x) * 32;
    const int col_base = static_cast<int>(blockIdx.y) * 32;
    const size_t u_dim = static_cast<size_t>(dim);

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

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

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float a0 = s_zc[ty * 2][kk];
            const float a1 = s_zc[ty * 2 + 1][kk];
            const float b0 = s_cov[kk][tx * 2];
            const float b1 = s_cov[kk][tx * 2 + 1];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
        }
        __syncthreads();
    }

    const int r0 = row_base + ty * 2;
    const int c0 = col_base + tx * 2;
    const float accs[4] = {acc00, acc01, acc10, acc11};
    const int rs[4] = {r0, r0, r0 + 1, r0 + 1};
    const int cs[4] = {c0, c0 + 1, c0, c0 + 1};

    #pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        const int ro = rs[idx];
        const int co = cs[idx];
        if (ro < n_samples && co < dim && (valid_mask == nullptr || valid_mask[ro] != 0u)) {
            d_z[static_cast<size_t>(ro) * u_dim + static_cast<size_t>(co)] += scale * accs[idx];
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_VICREG_TILED, WEAVE_PID_GRAD_WRITE, t_vic_bwd);
}

// 4f. Gather and L2-normalize up to 512 subsampled rows in pure FP32.
// Launch: grid=(512, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void vicreg_unif_norm_gather_kernel(
    const float* __restrict__ z,
    const int* __restrict__ nv_m_u,
    const int* __restrict__ sub_orig,
    int dim,
    float* __restrict__ z_u_out,
    float* __restrict__ norms_out
) {
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];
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

    float local_sq = 0.0f;
    for (int j = tid; j < dim; j += bdim) {
        const float v = z[src_off + static_cast<size_t>(j)];
        local_sq += v * v;
    }
    const float sq_sum = block_sum(local_sq, s_red);
    const float norm = (sq_sum > 0.0f) ? __fsqrt_rn(sq_sum) : 0.0f;
    if (tid == 0) {
        norms_out[p] = norm;
    }
    const float inv_denom = __fdiv_rn(1.0f, fmaxf(norm, 1e-12f));
    for (int j = tid; j < dim; j += bdim) {
        z_u_out[dst_off + static_cast<size_t>(j)] =
            z[src_off + static_cast<size_t>(j)] * inv_denom;
    }
}

// 4g. Tiled FP32 pairwise dot products [m_u, dim] x [dim, m_u] into [512, 512] stride buffer.
// Launch: grid=(16, 16, 1), block=(256, 1, 1), smem=0 (8448 B static).
extern "C" __global__ void vicreg_unif_dots_tiled_kernel(
    const float* __restrict__ z_u,
    const int* __restrict__ nv_m_u,
    int dim,
    float* __restrict__ dots_out
    JEPA_WEAVE_PARAMS
) {
    const int m_u = nv_m_u[1];
    const int tile_p = static_cast<int>(blockIdx.y) * 32;
    const int tile_q = static_cast<int>(blockIdx.x) * 32;
    if (m_u <= 1 || tile_p >= m_u || tile_q >= m_u) {
        return;
    }
    JEPA_WEAVE_INIT();
    JEPA_WEAVE_BEGIN(t_unif_dots);

    __shared__ float s_p[32][33];
    __shared__ float s_q[32][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const size_t u_dim = static_cast<size_t>(dim);

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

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
                : 0.0f;
            s_q[kr][kc] = (q_idx < m_u && j_idx < dim)
                ? z_u[static_cast<size_t>(q_idx) * u_dim + static_cast<size_t>(j_idx)]
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float a0 = s_p[ty * 2][kk];
            const float a1 = s_p[ty * 2 + 1][kk];
            const float b0 = s_q[tx * 2][kk];
            const float b1 = s_q[tx * 2 + 1][kk];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
        }
        __syncthreads();
    }

    const int p0 = tile_p + ty * 2;
    const int q0 = tile_q + tx * 2;
    const float accs[4] = {acc00, acc01, acc10, acc11};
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
    JEPA_WEAVE_END(WEAVE_KID_VICREG_TILED, WEAVE_PID_UNIF_DOTS, t_unif_dots);
}

// 4h. Numerically stable log-sum-exp uniformity loss over unordered off-diagonal pairs (pure FP32).
// Launch: grid=(1, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void vicreg_unif_lse_kernel(
    const float* __restrict__ dots,
    const int* __restrict__ nv_m_u,
    float lambda_unif,
    float* __restrict__ unif_meta_out,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
) {
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int m_u = nv_m_u[1];

    if (m_u <= 1) {
        if (tid == 0) {
            unif_meta_out[0] = 0.0f;
            unif_meta_out[1] = 0.0f;
            unif_meta_out[2] = 0.0f;
        }
        return;
    }

    float local_max_logit = JEPA_NEG_INF;
    for (int p = 0; p < m_u; ++p) {
        const size_t row_off = static_cast<size_t>(p) * 512;
        for (int q = p + 1 + tid; q < m_u; q += bdim) {
            const float dot = dots[row_off + static_cast<size_t>(q)];
            const float sq_dist = fmaxf(2.0f - 2.0f * dot, 0.0f);
            const float logit = -2.0f * sq_dist;
            if (logit > local_max_logit) {
                local_max_logit = logit;
            }
        }
    }
    const float max_logit = block_max(local_max_logit, s_red);

    float local_sum_exp = 0.0f;
    for (int p = 0; p < m_u; ++p) {
        const size_t row_off = static_cast<size_t>(p) * 512;
        for (int q = p + 1 + tid; q < m_u; q += bdim) {
            const float dot = dots[row_off + static_cast<size_t>(q)];
            const float sq_dist = fmaxf(2.0f - 2.0f * dot, 0.0f);
            const float logit = -2.0f * sq_dist;
            local_sum_exp += 2.0f * expf(logit - max_logit);
        }
    }
    const float sum_exp = block_sum(local_sum_exp, s_red);

    if (tid == 0) {
        const float lse = max_logit + logf(sum_exp);
        const float n_pairs = static_cast<float>(m_u) * static_cast<float>(m_u - 1);
        const float unif_loss = lse - logf(n_pairs) + 4.0f;
        if (unif_loss > 0.0f) {
            const float loss_f = lambda_unif * unif_loss;
            if (loss_out != nullptr) {
                atomicAdd(loss_out, loss_f);
            }
            accumulate_metric(metrics, metric_loss_slot, loss_f);
            unif_meta_out[0] = max_logit;
            unif_meta_out[1] = __fdiv_rn(1.0f, sum_exp);
            unif_meta_out[2] = 1.0f;
        } else {
            unif_meta_out[0] = 0.0f;
            unif_meta_out[1] = 0.0f;
            unif_meta_out[2] = 0.0f;
        }
    }
}

// 4i. Uniformity backward pass across 512 CTAs in pure FP32 (distinct `sub_orig[p]` -> zero atomics).
// Uses a single-pass register-cached loop (`reg_g[8]`) for `dim <= 2048` (covers d=640..2048),
// falling back to 2-pass FP32 for `dim > 2048`.
// Launch: grid=(512, 1, 1), block=(256, 1, 1), smem=0 (2176 B static).
extern "C" __global__ void vicreg_unif_bwd_kernel(
    const float* __restrict__ z_u,
    const float* __restrict__ norms,
    const float* __restrict__ dots,
    const int* __restrict__ nv_m_u,
    const int* __restrict__ sub_orig,
    const float* __restrict__ unif_meta,
    int dim,
    float lambda_unif,
    float* __restrict__ d_z
    JEPA_WEAVE_PARAMS
) {
    const int m_u = nv_m_u[1];
    const int p = static_cast<int>(blockIdx.x);
    if (m_u <= 1 || p >= m_u || unif_meta[2] == 0.0f) {
        return;
    }
    JEPA_WEAVE_INIT();
    JEPA_WEAVE_BEGIN(t_unif_bwd);

    __shared__ float s_w[512];
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t dot_row = static_cast<size_t>(p) * 512;
    const float max_logit = unif_meta[0];
    const float inv_sum_exp = unif_meta[1];
    const float lu = lambda_unif;
    const float unif_eps = 1e-12f;

    for (int q = tid; q < m_u; q += bdim) {
        if (q == p) {
            s_w[q] = 0.0f;
        } else {
            const float dot = dots[dot_row + static_cast<size_t>(q)];
            const float raw_sq = 2.0f - 2.0f * dot;
            s_w[q] = (raw_sq > 0.0f)
                ? (8.0f * lu * expf(-2.0f * raw_sq - max_logit) * inv_sum_exp)
                : 0.0f;
        }
    }
    __syncthreads();

    const size_t p_u_off = static_cast<size_t>(p) * u_dim;
    const float norm_p = norms[p];
    const size_t dst_off = static_cast<size_t>(sub_orig[p]) * u_dim;

    if (dim <= 2048) {
        float reg_g[8];
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            reg_g[it] = 0.0f;
        }
        const int n_iters = (dim + bdim - 1) / bdim;
        for (int q = 0; q < m_u; ++q) {
            const float wq = s_w[q];
            if (wq == 0.0f) {
                continue;
            }
            const size_t q_u_off = static_cast<size_t>(q) * u_dim;
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                if (it < n_iters) {
                    const int j = tid + it * bdim;
                    if (j < dim) {
                        reg_g[it] += wq * z_u[q_u_off + static_cast<size_t>(j)];
                    }
                }
            }
        }
        float local_dot_gz = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (it < n_iters) {
                const int j = tid + it * bdim;
                if (j < dim) {
                    local_dot_gz += reg_g[it] * z_u[p_u_off + static_cast<size_t>(j)];
                }
            }
        }
        const float dot_gz = block_sum(local_dot_gz, s_red);

        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (it < n_iters) {
                const int j = tid + it * bdim;
                if (j < dim) {
                    const float g_z = (norm_p > unif_eps)
                        ? __fdiv_rn(reg_g[it] - dot_gz * z_u[p_u_off + static_cast<size_t>(j)], norm_p)
                        : __fdiv_rn(reg_g[it], unif_eps);
                    d_z[dst_off + static_cast<size_t>(j)] += g_z;
                }
            }
        }
    } else {
        float local_dot_gz = 0.0f;
        for (int j = tid; j < dim; j += bdim) {
            float d_zu_pj = 0.0f;
            for (int q = 0; q < m_u; ++q) {
                const float wq = s_w[q];
                if (wq != 0.0f) {
                    d_zu_pj += wq * z_u[static_cast<size_t>(q) * u_dim + static_cast<size_t>(j)];
                }
            }
            local_dot_gz += d_zu_pj * z_u[p_u_off + static_cast<size_t>(j)];
        }
        const float dot_gz = block_sum(local_dot_gz, s_red);

        for (int j = tid; j < dim; j += bdim) {
            float d_zu_pj = 0.0f;
            for (int q = 0; q < m_u; ++q) {
                const float wq = s_w[q];
                if (wq != 0.0f) {
                    d_zu_pj += wq * z_u[static_cast<size_t>(q) * u_dim + static_cast<size_t>(j)];
                }
            }
            const float g_z = (norm_p > unif_eps)
                ? __fdiv_rn(d_zu_pj - dot_gz * z_u[p_u_off + static_cast<size_t>(j)], norm_p)
                : __fdiv_rn(d_zu_pj, unif_eps);
            d_z[dst_off + static_cast<size_t>(j)] += g_z;
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_VICREG_TILED, WEAVE_PID_UNIF_BWD, t_unif_bwd);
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

// ---------------------------------------------------------------------------
// 8. Pure-FP32 Weak-SIGReg sketched covariance matching (no FP64 for sm_86/89)
// ---------------------------------------------------------------------------

namespace {

__device__ __forceinline__ int warp_sum_i32(int val) {
    #pragma unroll
    for (int offset = JEPA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(JEPA_FULL_WARP_MASK, val, offset);
    }
    return val;
}

__device__ __forceinline__ int block_sum_i32(int val, int* smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int warp = tid >> 5;
    const int num_warps = (static_cast<int>(blockDim.x) + JEPA_WARP_SIZE - 1) >> 5;

    val = warp_sum_i32(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();

    int out = 0;
    if (warp == 0) {
        out = (lane < num_warps) ? smem[lane] : 0;
        out = warp_sum_i32(out);
        if (lane == 0) {
            smem[0] = out;
        }
    }
    __syncthreads();
    out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ int count_valid_rows_i32(
    const uint8_t* __restrict__ valid_mask,
    int rows,
    int* s_red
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
    return block_sum_i32(local, s_red);
}

}  // namespace

// 8a. L2-normalize columns of dirs [dim, num_slices] with eps=1e-12 into d_hat [dim, num_slices].
// Launch: grid=(num_slices, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void weak_sigreg_normalize_dirs_kernel(
    const float* __restrict__ dirs,
    int dim,
    int num_slices,
    float* __restrict__ d_hat
) {
    const int s = static_cast<int>(blockIdx.x);
    if (dim <= 0 || s >= num_slices) {
        return;
    }
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_s = static_cast<size_t>(num_slices);

    float local_sq = 0.0f;
    for (int j = tid; j < dim; j += bdim) {
        const float v = dirs[static_cast<size_t>(j) * u_s + static_cast<size_t>(s)];
        local_sq = fmaf(v, v, local_sq);
    }
    const float sq_sum = block_sum(local_sq, s_red);
    const float inv_denom = 1.0f / fmaxf(sqrtf(sq_sum), 1e-12f);
    for (int j = tid; j < dim; j += bdim) {
        const size_t idx = static_cast<size_t>(j) * u_s + static_cast<size_t>(s);
        d_hat[idx] = dirs[idx] * inv_denom;
    }
}

// 8b. Tiled FP32 projection U[r, s] = sqrt(dim) * sum_j z[r, j] * d_hat[j, s] (0 on masked rows).
// Launch: grid=(ceil(num_slices/32), ceil(n_samples/32), 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void weak_sigreg_project_kernel(
    const float* __restrict__ z,
    const uint8_t* __restrict__ valid_mask,
    const float* __restrict__ d_hat,
    int n_samples,
    int dim,
    int num_slices,
    float* __restrict__ u_out
    JEPA_WEAVE_PARAMS
) {
    JEPA_WEAVE_INIT();
    JEPA_WEAVE_BEGIN(t_ws_proj);
    __shared__ float s_z[32][33];
    __shared__ float s_d[32][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int row_base = static_cast<int>(blockIdx.y) * 32;
    const int col_base = static_cast<int>(blockIdx.x) * 32;
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t u_s = static_cast<size_t>(num_slices);

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (int k_base = 0; k_base < dim; k_base += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int e = tid + step * 256;
            const int kr = e >> 5;
            const int kc = e & 31;
            const int zr = row_base + kr;
            const int zc = k_base + kc;
            const int dr = k_base + kr;
            const int dc = col_base + kc;
            const bool row_ok = (zr < n_samples) && (valid_mask == nullptr || valid_mask[zr] != 0u);
            s_z[kr][kc] = (row_ok && zc < dim)
                ? z[static_cast<size_t>(zr) * u_dim + static_cast<size_t>(zc)]
                : 0.0f;
            s_d[kr][kc] = (dr < dim && dc < num_slices)
                ? d_hat[static_cast<size_t>(dr) * u_s + static_cast<size_t>(dc)]
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float a0 = s_z[ty * 2][kk];
            const float a1 = s_z[ty * 2 + 1][kk];
            const float b0 = s_d[kk][tx * 2];
            const float b1 = s_d[kk][tx * 2 + 1];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    const float scale = sqrtf(static_cast<float>(dim));
    const int r0 = row_base + ty * 2;
    const int c0 = col_base + tx * 2;
    const float accs[4] = {acc00, acc01, acc10, acc11};
    const int rs[4] = {r0, r0, r0 + 1, r0 + 1};
    const int cs[4] = {c0, c0 + 1, c0, c0 + 1};

    #pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        const int ro = rs[idx];
        const int co = cs[idx];
        if (ro < n_samples && co < num_slices) {
            const bool valid = (valid_mask == nullptr || valid_mask[ro] != 0u);
            u_out[static_cast<size_t>(ro) * u_s + static_cast<size_t>(co)] =
                valid ? (accs[idx] * scale) : 0.0f;
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_WEAK_SIGREG, WEAVE_PID_PROJ_LOAD, t_ws_proj);
}

// 8c. Count valid rows (written to *nv_out by block 0) and center each column of U in-place.
// Launch: grid=(num_slices, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void weak_sigreg_center_kernel(
    float* __restrict__ u,
    const uint8_t* __restrict__ valid_mask,
    int n_samples,
    int num_slices,
    int* __restrict__ nv_out
) {
    const int s = static_cast<int>(blockIdx.x);
    if (s >= num_slices) {
        return;
    }
    __shared__ int s_ired[JEPA_MAX_WARPS_PER_BLOCK];
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_s = static_cast<size_t>(num_slices);

    const int nv = count_valid_rows_i32(valid_mask, n_samples, s_ired);
    if (s == 0 && tid == 0 && nv_out != nullptr) {
        *nv_out = nv;
    }
    if (nv < 2) {
        return;
    }

    float local_sum = 0.0f;
    for (int r = tid; r < n_samples; r += bdim) {
        if (valid_mask != nullptr && valid_mask[r] == 0u) {
            continue;
        }
        local_sum += u[static_cast<size_t>(r) * u_s + static_cast<size_t>(s)];
    }
    const float mean_s = block_sum(local_sum, s_red) / static_cast<float>(nv);
    for (int r = tid; r < n_samples; r += bdim) {
        const size_t idx = static_cast<size_t>(r) * u_s + static_cast<size_t>(s);
        if (valid_mask != nullptr && valid_mask[r] == 0u) {
            u[idx] = 0.0f;
        } else {
            u[idx] -= mean_s;
        }
    }
}

// 8d. Tiled FP32 E = (1/(nv-1)) * U_bar^T U_bar - D_hat^T D_hat and loss = (1/S) * ||E||_F^2.
// Launch: grid=(ceil(num_slices/32), ceil(num_slices/32), 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void weak_sigreg_cov_diff_kernel(
    const float* __restrict__ u_bar,
    const float* __restrict__ d_hat,
    const int* __restrict__ nv_ptr,
    int n_samples,
    int dim,
    int num_slices,
    float loss_scale,
    float* __restrict__ e_out,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
    JEPA_WEAVE_PARAMS
) {
    const int nv = *nv_ptr;
    if (nv < 2 || dim <= 0 || num_slices <= 0) {
        return;
    }
    JEPA_WEAVE_INIT();
    JEPA_WEAVE_BEGIN(t_ws_cov);

    __shared__ float s_a[32][33];
    __shared__ float s_b[32][33];
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int row_base = static_cast<int>(blockIdx.y) * 32;
    const int col_base = static_cast<int>(blockIdx.x) * 32;
    const size_t u_s = static_cast<size_t>(num_slices);

    // 1. cov_acc = U_bar^T @ U_bar
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k_base = 0; k_base < n_samples; k_base += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int e = tid + step * 256;
            const int kr = e >> 5;
            const int kc = e & 31;
            const int r_idx = k_base + kr;
            const int a_idx = row_base + kc;
            const int b_idx = col_base + kc;
            s_a[kr][kc] = (r_idx < n_samples && a_idx < num_slices)
                ? u_bar[static_cast<size_t>(r_idx) * u_s + static_cast<size_t>(a_idx)]
                : 0.0f;
            s_b[kr][kc] = (r_idx < n_samples && b_idx < num_slices)
                ? u_bar[static_cast<size_t>(r_idx) * u_s + static_cast<size_t>(b_idx)]
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float a0 = s_a[kk][ty * 2];
            const float a1 = s_a[kk][ty * 2 + 1];
            const float b0 = s_b[kk][tx * 2];
            const float b1 = s_b[kk][tx * 2 + 1];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    // 2. gram_acc = D_hat^T @ D_hat
    float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
    for (int k_base = 0; k_base < dim; k_base += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int e = tid + step * 256;
            const int kr = e >> 5;
            const int kc = e & 31;
            const int j_idx = k_base + kr;
            const int a_idx = row_base + kc;
            const int b_idx = col_base + kc;
            s_a[kr][kc] = (j_idx < dim && a_idx < num_slices)
                ? d_hat[static_cast<size_t>(j_idx) * u_s + static_cast<size_t>(a_idx)]
                : 0.0f;
            s_b[kr][kc] = (j_idx < dim && b_idx < num_slices)
                ? d_hat[static_cast<size_t>(j_idx) * u_s + static_cast<size_t>(b_idx)]
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float a0 = s_a[kk][ty * 2];
            const float a1 = s_a[kk][ty * 2 + 1];
            const float b0 = s_b[kk][tx * 2];
            const float b1 = s_b[kk][tx * 2 + 1];
            g00 = fmaf(a0, b0, g00);
            g01 = fmaf(a0, b1, g01);
            g10 = fmaf(a1, b0, g10);
            g11 = fmaf(a1, b1, g11);
        }
        __syncthreads();
    }

    const float inv_nm1 = 1.0f / static_cast<float>(nv - 1);
    const int r0 = row_base + ty * 2;
    const int c0 = col_base + tx * 2;
    const float covs[4] = {c00, c01, c10, c11};
    const float grams[4] = {g00, g01, g10, g11};
    const int rs[4] = {r0, r0, r0 + 1, r0 + 1};
    const int cs[4] = {c0, c0 + 1, c0, c0 + 1};
    float local_sq = 0.0f;

    #pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        const int ro = rs[idx];
        const int co = cs[idx];
        if (ro < num_slices && co < num_slices) {
            const float diff = fmaf(covs[idx], inv_nm1, -grams[idx]);
            e_out[static_cast<size_t>(ro) * u_s + static_cast<size_t>(co)] = diff;
            local_sq = fmaf(diff, diff, local_sq);
        }
    }

    const float tile_sq = block_sum(local_sq, s_red);
    if (tid == 0 && tile_sq > 0.0f) {
        const float loss_f = (tile_sq / static_cast<float>(num_slices)) * loss_scale;
        if (loss_out != nullptr) {
            atomicAdd(loss_out, loss_f);
        }
        accumulate_metric(metrics, metric_loss_slot, loss_f);
    }
    JEPA_WEAVE_END(WEAVE_KID_WEAK_SIGREG, WEAVE_PID_COV_REDUCE, t_ws_cov);
}

// 8e. Pure-FP32 backward: d_z[r, j] += (4*sqrt(dim)/(S*(nv-1))) * ((U_bar @ E) @ D_hat^T)[r, j].
// Launch: grid=(ceil(n_samples/16), ceil(dim/32), 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void weak_sigreg_bwd_kernel(
    const float* __restrict__ u_bar,
    const float* __restrict__ e_mat,
    const float* __restrict__ d_hat,
    const uint8_t* __restrict__ valid_mask,
    const int* __restrict__ nv_ptr,
    int n_samples,
    int dim,
    int num_slices,
    float loss_scale,
    float* __restrict__ d_z
    JEPA_WEAVE_PARAMS
) {
    const int nv = *nv_ptr;
    if (nv < 2 || dim <= 0 || num_slices <= 0) {
        return;
    }
    JEPA_WEAVE_INIT();
    JEPA_WEAVE_BEGIN(t_ws_bwd);

    __shared__ float s_du[16][33];
    __shared__ float s_u[16][33];
    __shared__ float s_mat[32][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int row_base = static_cast<int>(blockIdx.x) * 16;
    const int col_base = static_cast<int>(blockIdx.y) * 32;
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t u_s = static_cast<size_t>(num_slices);

    float dz0 = 0.0f;
    float dz1 = 0.0f;

    for (int a_base = 0; a_base < num_slices; a_base += 32) {
        float du0 = 0.0f;
        float du1 = 0.0f;
        for (int b_base = 0; b_base < num_slices; b_base += 32) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int e = tid + step * 256;
                const int ur = e >> 5;
                const int uc = e & 31;
                const int r_idx = row_base + ur;
                const int b_idx = b_base + uc;
                s_u[ur][uc] = (r_idx < n_samples && b_idx < num_slices)
                    ? u_bar[static_cast<size_t>(r_idx) * u_s + static_cast<size_t>(b_idx)]
                    : 0.0f;
            }
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int e = tid + step * 256;
                const int er = e >> 5;
                const int ec = e & 31;
                const int b_idx = b_base + er;
                const int a_idx = a_base + ec;
                s_mat[er][ec] = (b_idx < num_slices && a_idx < num_slices)
                    ? e_mat[static_cast<size_t>(b_idx) * u_s + static_cast<size_t>(a_idx)]
                    : 0.0f;
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 32; ++kk) {
                const float uv = s_u[ty][kk];
                du0 = fmaf(uv, s_mat[kk][tx * 2], du0);
                du1 = fmaf(uv, s_mat[kk][tx * 2 + 1], du1);
            }
            __syncthreads();
        }
        s_du[ty][tx * 2] = du0;
        s_du[ty][tx * 2 + 1] = du1;
        __syncthreads();

        // Load D_hat[col_base..+32, a_base..+32]^T into s_mat[al][jc].
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int e = tid + step * 256;
            const int al = e >> 5;
            const int jc = e & 31;
            const int a_idx = a_base + al;
            const int j_idx = col_base + jc;
            s_mat[al][jc] = (a_idx < num_slices && j_idx < dim)
                ? d_hat[static_cast<size_t>(j_idx) * u_s + static_cast<size_t>(a_idx)]
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int al = 0; al < 32; ++al) {
            const float duv = s_du[ty][al];
            dz0 = fmaf(duv, s_mat[al][tx * 2], dz0);
            dz1 = fmaf(duv, s_mat[al][tx * 2 + 1], dz1);
        }
        __syncthreads();
    }

    const int ro = row_base + ty;
    if (ro < n_samples && (valid_mask == nullptr || valid_mask[ro] != 0u)) {
        const float coeff = (4.0f * sqrtf(static_cast<float>(dim)) * loss_scale) /
                            (static_cast<float>(num_slices) * static_cast<float>(nv - 1));
        const int c0 = col_base + tx * 2;
        if (c0 < dim) {
            d_z[static_cast<size_t>(ro) * u_dim + static_cast<size_t>(c0)] += coeff * dz0;
        }
        if (c0 + 1 < dim) {
            d_z[static_cast<size_t>(ro) * u_dim + static_cast<size_t>(c0 + 1)] += coeff * dz1;
        }
    }
    JEPA_WEAVE_END(WEAVE_KID_WEAK_SIGREG, WEAVE_PID_GRAD_WRITE, t_ws_bwd);
}

// ---------------------------------------------------------------------------
// 9. Pure-FP32 PolarReg (directional + radial) with Thrust-free bitonic sort
// ---------------------------------------------------------------------------

// 9a. Gather and L2-normalize up to 512 subsampled rows (FP32, eps=1e-12).
// Launch: grid=(m, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void polarreg_norm_gather_kernel(
    const float* __restrict__ z,
    const int32_t* __restrict__ sub_orig,
    int m,
    int dim,
    float* __restrict__ z_u_out,
    float* __restrict__ norms_out
) {
    const int p = static_cast<int>(blockIdx.x);
    if (m < 2 || dim <= 0 || p >= m) {
        return;
    }
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t src_off = static_cast<size_t>(sub_orig[p]) * u_dim;
    const size_t dst_off = static_cast<size_t>(p) * u_dim;

    float local_sq = 0.0f;
    for (int j = tid; j < dim; j += bdim) {
        const float v = z[src_off + static_cast<size_t>(j)];
        local_sq = fmaf(v, v, local_sq);
    }
    const float sq_sum = block_sum(local_sq, s_red);
    const float norm = (sq_sum > 0.0f) ? sqrtf(sq_sum) : 0.0f;
    if (tid == 0) {
        norms_out[p] = norm;
    }
    const float inv_denom = 1.0f / fmaxf(norm, 1e-12f);
    for (int j = tid; j < dim; j += bdim) {
        z_u_out[dst_off + static_cast<size_t>(j)] =
            z[src_off + static_cast<size_t>(j)] * inv_denom;
    }
}

// 9b. Compute upper-triangular pairwise inner products into power-of-2 padded (keys, vals).
// Padding slots [k_pairs, n_pad) receive sentinel (+INFINITY, UINT32_MAX).
// Uses exact integer binary search to decode linear pair_idx -> (p, q) with zero FP rounding.
// Launch: grid=(min(ceil(n_pad/256), 65535), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void polarreg_pairwise_dots_kernel(
    const float* __restrict__ z_u,
    int m,
    int dim,
    int k_pairs,
    int n_pad,
    float* __restrict__ keys_out,
    uint32_t* __restrict__ vals_out,
    uint16_t* __restrict__ pair_p_out,
    uint16_t* __restrict__ pair_q_out
) {
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);

    for (int idx = tid; idx < n_pad; idx += stride) {
        if (idx >= k_pairs) {
            keys_out[idx] = INFINITY;
            vals_out[idx] = 0xFFFFFFFFu;
            continue;
        }
        int lo = 0;
        int hi = m - 1;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            const int start = mid * m - ((mid * (mid + 1)) >> 1);
            if (start <= idx) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const int p = lo;
        const int row_start = p * m - ((p * (p + 1)) >> 1);
        const int q = p + 1 + (idx - row_start);

        const size_t p_off = static_cast<size_t>(p) * u_dim;
        const size_t q_off = static_cast<size_t>(q) * u_dim;
        float dot = 0.0f;
        for (int j = 0; j < dim; ++j) {
            dot = fmaf(z_u[p_off + static_cast<size_t>(j)], z_u[q_off + static_cast<size_t>(j)], dot);
        }
        keys_out[idx] = dot;
        vals_out[idx] = static_cast<uint32_t>(idx);
        pair_p_out[idx] = static_cast<uint16_t>(p);
        pair_q_out[idx] = static_cast<uint16_t>(q);
    }
}

// 9c. Thrust-free power-of-2 padded bitonic sort step on (key: f32, val: u32).
// Deterministic tie-breaking by (key, val) ascending; padding sentinel (+INFINITY, UINT32_MAX).
// Launch: grid=(min(ceil(n_pad/256), 65535), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void bitonic_sort_f32_u32_step_kernel(
    float* __restrict__ keys,
    uint32_t* __restrict__ vals,
    uint32_t n_pad,
    uint32_t j,
    uint32_t k
) {
    const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
                         static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(blockDim.x);

    for (uint32_t idx = tid; idx < n_pad; idx += stride) {
        const uint32_t ixj = idx ^ j;
        if (ixj > idx && ixj < n_pad) {
            const float ka = keys[idx];
            const uint32_t va = vals[idx];
            const float kb = keys[ixj];
            const uint32_t vb = vals[ixj];
            const bool ascending = ((idx & k) == 0u);
            const bool gt = (ka > kb) || (ka == kb && va > vb);
            const bool lt = (kb > ka) || (ka == kb && vb > va);
            if ((ascending && gt) || (!ascending && lt)) {
                keys[idx] = kb;
                vals[idx] = vb;
                keys[ixj] = ka;
                vals[ixj] = va;
            }
        }
    }
}

// 9d. Directional MSE loss and symmetric gradient scatter onto d_zu [m, dim] (must be zeroed).
// Launch: grid=(min(ceil(k_pairs/256), 1024), 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void polarreg_dir_mse_grad_scatter_kernel(
    const float* __restrict__ keys_sorted,
    const uint32_t* __restrict__ vals_sorted,
    const uint16_t* __restrict__ pair_p,
    const uint16_t* __restrict__ pair_q,
    const float* __restrict__ q_grid,
    const float* __restrict__ z_u,
    int k_pairs,
    int dim,
    float loss_scale,
    float* __restrict__ d_zu,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
) {
    if (k_pairs <= 0 || dim <= 0) {
        return;
    }
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const float inv_k = 1.0f / static_cast<float>(k_pairs);

    float local_sq = 0.0f;
    for (int r = gtid; r < k_pairs; r += stride) {
        const float diff = keys_sorted[r] - q_grid[r];
        local_sq = fmaf(diff, diff, local_sq);
        const float dc = 2.0f * inv_k * loss_scale * diff;
        const uint32_t orig_pair = vals_sorted[r];
        const size_t p_off = static_cast<size_t>(pair_p[orig_pair]) * u_dim;
        const size_t q_off = static_cast<size_t>(pair_q[orig_pair]) * u_dim;
        for (int j = 0; j < dim; ++j) {
            const float up = z_u[p_off + static_cast<size_t>(j)];
            const float uq = z_u[q_off + static_cast<size_t>(j)];
            atomicAdd(&d_zu[p_off + static_cast<size_t>(j)], dc * uq);
            atomicAdd(&d_zu[q_off + static_cast<size_t>(j)], dc * up);
        }
    }

    const float block_sq = block_sum(local_sq, s_red);
    if (tid == 0 && block_sq > 0.0f) {
        const float loss_f = block_sq * inv_k * loss_scale;
        if (loss_out != nullptr) {
            atomicAdd(loss_out, loss_f);
        }
        accumulate_metric(metrics, metric_loss_slot, loss_f);
    }
}

// 9e. Directional L2-normalization backward accumulated (+=) into d_z [n_samples, dim].
// Mirrors CPU polarreg_dir_fwd_bwd: uses d_z = d_zu / 1e-12 when norm <= 1e-12 (F.normalize).
// Launch: grid=(m, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void polarreg_dir_l2_bwd_kernel(
    const float* __restrict__ d_zu,
    const float* __restrict__ z_u,
    const float* __restrict__ norms,
    const int32_t* __restrict__ sub_orig,
    int m,
    int dim,
    float* __restrict__ d_z
) {
    const int p = static_cast<int>(blockIdx.x);
    if (m < 2 || dim <= 0 || p >= m) {
        return;
    }
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_dim = static_cast<size_t>(dim);
    const size_t u_off = static_cast<size_t>(p) * u_dim;
    const size_t dst_off = static_cast<size_t>(sub_orig[p]) * u_dim;
    const float norm = norms[p];

    if (norm > 1e-12f) {
        float local_dot = 0.0f;
        for (int j = tid; j < dim; j += bdim) {
            local_dot = fmaf(d_zu[u_off + static_cast<size_t>(j)], z_u[u_off + static_cast<size_t>(j)], local_dot);
        }
        const float dot_gz = block_sum(local_dot, s_red);
        const float inv_norm = 1.0f / norm;
        for (int j = tid; j < dim; j += bdim) {
            const float gj = (d_zu[u_off + static_cast<size_t>(j)] - dot_gz * z_u[u_off + static_cast<size_t>(j)]) * inv_norm;
            d_z[dst_off + static_cast<size_t>(j)] += gj;
        }
    } else {
        const float inv_eps = 1e12f;
        for (int j = tid; j < dim; j += bdim) {
            d_z[dst_off + static_cast<size_t>(j)] += d_zu[u_off + static_cast<size_t>(j)] * inv_eps;
        }
    }
}

// 9f. Gather up to 512 subsampled pre-L2 norms into power-of-2 padded (keys, vals).
// Launch: grid=(min(ceil(n_pad/256), 65535), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void polarreg_radial_gather_kernel(
    const float* __restrict__ norms_all,
    const int32_t* __restrict__ sub_orig,
    int m,
    int n_pad,
    float* __restrict__ keys_out,
    uint32_t* __restrict__ vals_out
) {
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int idx = tid; idx < n_pad; idx += stride) {
        if (idx < m) {
            keys_out[idx] = norms_all[sub_orig[idx]];
            vals_out[idx] = static_cast<uint32_t>(idx);
        } else {
            keys_out[idx] = INFINITY;
            vals_out[idx] = 0xFFFFFFFFu;
        }
    }
}

// 9g. Radial MSE loss and gradient scatter (+=) onto d_norms_all [n_samples].
// Launch: grid=(min(ceil(m/256), 4), 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void polarreg_radial_mse_grad_scatter_kernel(
    const float* __restrict__ keys_sorted,
    const uint32_t* __restrict__ vals_sorted,
    const float* __restrict__ q_grid,
    const int32_t* __restrict__ sub_orig,
    int m,
    float loss_scale,
    float* __restrict__ d_norms_all,
    float* loss_out,
    float* metrics,
    int metric_loss_slot
) {
    if (m < 2) {
        return;
    }
    __shared__ float s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const float inv_m = 1.0f / static_cast<float>(m);

    float local_sq = 0.0f;
    for (int k = gtid; k < m; k += stride) {
        const float diff = keys_sorted[k] - q_grid[k];
        local_sq = fmaf(diff, diff, local_sq);
        const int orig_r = sub_orig[vals_sorted[k]];
        d_norms_all[orig_r] += 2.0f * inv_m * loss_scale * diff;
    }

    const float block_sq = block_sum(local_sq, s_red);
    if (tid == 0 && block_sq > 0.0f) {
        const float loss_f = block_sq * inv_m * loss_scale;
        if (loss_out != nullptr) {
            atomicAdd(loss_out, loss_f);
        }
        accumulate_metric(metrics, metric_loss_slot, loss_f);
    }
}

// ---------------------------------------------------------------------------
// 10. Strict-FP32 v0.4.0 step-head kernels (StepJEPA / inverse dynamics)
// ---------------------------------------------------------------------------

// 10a. Add FP32 step_boundary_emb[step_idx, :] to active rows of jepa_f16_t z_in [B, D].
// Launch: grid=(ceil(B*D/256), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void step_emb_add_bf16_kernel(
    jepa_f16_t* __restrict__ z_in,
    const float* __restrict__ emb,
    const int32_t* __restrict__ active,
    int B,
    int D,
    int step_idx
) {
    if (B <= 0 || D <= 0 || step_idx < 0) {
        return;
    }
    const size_t u_D = static_cast<size_t>(D);
    const size_t total = static_cast<size_t>(B) * u_D;
    const size_t emb_off = static_cast<size_t>(step_idx) * u_D;
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = tid; idx < total; idx += stride) {
        const size_t b = idx / u_D;
        const size_t d = idx - b * u_D;
        if (active == nullptr || active[b] != 0) {
            const float v = jepa_bf16_to_f32(z_in[idx]) + emb[emb_off + d];
            z_in[idx] = jepa_f32_to_bf16(v);
        }
    }
}

// 10b. Accumulate sum_{b active} d_z_mod[b, d] into FP32 d_emb[step_idx, d].
// Launch: grid=(ceil(D/256), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void step_emb_grad_reduce_f32_kernel(
    const jepa_f16_t* __restrict__ d_z_mod,
    const int32_t* __restrict__ active,
    float* __restrict__ d_emb,
    int B,
    int D,
    int step_idx
) {
    if (B <= 0 || D <= 0 || step_idx < 0) {
        return;
    }
    const size_t u_D = static_cast<size_t>(D);
    const size_t emb_off = static_cast<size_t>(step_idx) * u_D;
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int d = tid; d < D; d += stride) {
        float acc = 0.0f;
        const size_t u_d = static_cast<size_t>(d);
        for (int b = 0; b < B; ++b) {
            if (active == nullptr || active[b] != 0) {
                acc += jepa_bf16_to_f32(d_z_mod[static_cast<size_t>(b) * u_D + u_d]);
            }
        }
        d_emb[emb_off + u_d] += acc;
    }
}

// 10c. Build FP32 inverse-dynamics feature [z_q, p0, p0 - z_q] with shape [B, 3*D].
// Reads z_q = p_prefix[b, t0[b]-1, :] and p0 = p_rollout[b, 0, :].
// Launch: grid=(ceil(B*D/256), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void inv_dyn_concat_f32_kernel(
    const jepa_f16_t* __restrict__ p_prefix,
    const int32_t* __restrict__ t0s,
    const jepa_f16_t* __restrict__ p_rollout,
    float* __restrict__ feat,
    int B,
    int t_max,
    int max_steps,
    int D
) {
    if (B <= 0 || t_max <= 0 || max_steps <= 0 || D <= 0) {
        return;
    }
    const size_t u_D = static_cast<size_t>(D);
    const size_t u_tmax = static_cast<size_t>(t_max);
    const size_t u_msteps = static_cast<size_t>(max_steps);
    const size_t total = static_cast<size_t>(B) * u_D;
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = tid; idx < total; idx += stride) {
        const size_t bi = idx / u_D;
        const size_t j = idx - bi * u_D;
        const int t_last = t0s[bi] - 1;
        if (t_last < 0 || t_last >= t_max) {
            continue;
        }
        const float zq = jepa_bf16_to_f32(
            p_prefix[(bi * u_tmax + static_cast<size_t>(t_last)) * u_D + j]
        );
        const float p0 = jepa_bf16_to_f32(p_rollout[(bi * u_msteps) * u_D + j]);
        const size_t f_off = bi * (3u * u_D);
        feat[f_off + j] = zq;
        feat[f_off + u_D + j] = p0;
        feat[f_off + 2u * u_D + j] = p0 - zq;
    }
}

// 10d. Split FP32 d_feat = [d0, d1, d2] into d_p_prefix[b, t0[b]-1, :] += d0 - d2
// and d_p_rollout[b, 0, :] += d1 + d2 (distinct indices -> zero atomics).
// Launch: grid=(ceil(B*D/256), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void inv_dyn_split_grad_f32_kernel(
    const float* __restrict__ d_feat,
    const int32_t* __restrict__ t0s,
    float* __restrict__ d_p_prefix,
    float* __restrict__ d_p_rollout,
    int B,
    int t_max,
    int max_steps,
    int D
) {
    if (B <= 0 || t_max <= 0 || max_steps <= 0 || D <= 0) {
        return;
    }
    const size_t u_D = static_cast<size_t>(D);
    const size_t u_tmax = static_cast<size_t>(t_max);
    const size_t u_msteps = static_cast<size_t>(max_steps);
    const size_t total = static_cast<size_t>(B) * u_D;
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = tid; idx < total; idx += stride) {
        const size_t bi = idx / u_D;
        const size_t j = idx - bi * u_D;
        const int t_last = t0s[bi] - 1;
        if (t_last < 0 || t_last >= t_max) {
            continue;
        }
        const size_t f_off = bi * (3u * u_D);
        const float d0 = d_feat[f_off + j];
        const float d1 = d_feat[f_off + u_D + j];
        const float d2 = d_feat[f_off + 2u * u_D + j];
        d_p_prefix[(bi * u_tmax + static_cast<size_t>(t_last)) * u_D + j] += (d0 - d2);
        d_p_rollout[(bi * u_msteps) * u_D + j] += (d1 + d2);
    }
}

// 10e. Strict FP32 SiLU forward and backward.
// Launch: grid=(ceil(N/256), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void silu_f32_fwd_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int N
) {
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int i = tid; i < N; i += stride) {
        y[i] = jepa_silu_f32(x[i]);
    }
}

extern "C" __global__ void silu_f32_bwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int N
) {
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int i = tid; i < N; i += stride) {
        const float xi = x[i];
        const float s = jepa_sigmoid_f32(xi);
        dx[i] = dy[i] * (s * (1.0f + xi * (1.0f - s)));
    }
}

// 10f. Strict FP32 RMSNorm forward and backward (FP64 row reduction for CPU parity).
// Launch: grid=(rows, 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void rmsnorm_f32_fwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    float* __restrict__ inv_rms,
    int rows,
    int D,
    float eps
) {
    if (rows <= 0 || D <= 0) {
        return;
    }
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_D = static_cast<size_t>(D);
    const double eps_d = static_cast<double>(eps);
    const double inv_D = 1.0 / static_cast<double>(D);

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t off = static_cast<size_t>(r) * u_D;
        double local_sq = 0.0;
        for (int j = tid; j < D; j += bdim) {
            const double v = static_cast<double>(x[off + static_cast<size_t>(j)]);
            local_sq += v * v;
        }
        const double sum_sq = block_sum_f64(local_sq, s_red);
        const double inv = 1.0 / sqrt(sum_sq * inv_D + eps_d);
        if (tid == 0) {
            inv_rms[r] = static_cast<float>(inv);
        }
        for (int j = tid; j < D; j += bdim) {
            const size_t idx = off + static_cast<size_t>(j);
            out[idx] = static_cast<float>(
                static_cast<double>(x[idx]) * inv * static_cast<double>(w[j])
            );
        }
    }
}

// Accumulates (+=) into `dw` via atomicAdd; overwrites (=) `dx`.
extern "C" __global__ void rmsnorm_f32_bwd_kernel(
    const float* __restrict__ dout,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    float* __restrict__ dw,
    int rows,
    int D
) {
    if (rows <= 0 || D <= 0) {
        return;
    }
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_D = static_cast<size_t>(D);
    const double inv_D = 1.0 / static_cast<double>(D);

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t off = static_cast<size_t>(r) * u_D;
        const double inv = static_cast<double>(inv_rms[r]);
        double local_gxhat = 0.0;
        for (int j = tid; j < D; j += bdim) {
            const size_t idx = off + static_cast<size_t>(j);
            const double x_hat = static_cast<double>(x[idx]) * inv;
            const double dy = static_cast<double>(dout[idx]);
            local_gxhat += dy * static_cast<double>(w[j]) * x_hat;
        }
        const double mean_gxhat = block_sum_f64(local_gxhat, s_red) * inv_D;
        for (int j = tid; j < D; j += bdim) {
            const size_t idx = off + static_cast<size_t>(j);
            const double x_hat = static_cast<double>(x[idx]) * inv;
            const double dy = static_cast<double>(dout[idx]);
            dx[idx] = static_cast<float>(
                inv * (dy * static_cast<double>(w[j]) - x_hat * mean_gxhat)
            );
            if (dw != nullptr) {
                atomicAdd(&dw[j], static_cast<float>(dy * x_hat));
            }
        }
    }
}

// 10g. Strict FP32 linear forward and backward (no bias).
// out[r, o] = sum_k x[r, k] * w[o, k]  (x: [rows, in_f], w: [out_f, in_f]).
// Launch: grid=(min(ceil(rows*out_f/256), 65535), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void linear_f32_fwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows,
    int out_f,
    int in_f
) {
    if (rows <= 0 || out_f <= 0 || in_f <= 0) {
        return;
    }
    const size_t u_out = static_cast<size_t>(out_f);
    const size_t u_in = static_cast<size_t>(in_f);
    const size_t total = static_cast<size_t>(rows) * u_out;
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = tid; idx < total; idx += stride) {
        const size_t r = idx / u_out;
        const size_t o = idx - r * u_out;
        const float* x_row = x + r * u_in;
        const float* w_row = w + o * u_in;
        float acc = 0.0f;
        for (int k = 0; k < in_f; ++k) {
            acc = fmaf(x_row[k], w_row[k], acc);
        }
        out[idx] = acc;
    }
}

// Overwrites (=) dx[r, k] = sum_o dout[r, o] * w[o, k].
// Launch: grid=(min(ceil(rows*in_f/256), 65535), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void linear_f32_bwd_dx_kernel(
    const float* __restrict__ dout,
    const float* __restrict__ w,
    float* __restrict__ dx,
    int rows,
    int out_f,
    int in_f
) {
    if (rows <= 0 || out_f <= 0 || in_f <= 0) {
        return;
    }
    const size_t u_out = static_cast<size_t>(out_f);
    const size_t u_in = static_cast<size_t>(in_f);
    const size_t total = static_cast<size_t>(rows) * u_in;
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = tid; idx < total; idx += stride) {
        const size_t r = idx / u_in;
        const size_t k = idx - r * u_in;
        const float* d_row = dout + r * u_out;
        float acc = 0.0f;
        for (int o = 0; o < out_f; ++o) {
            acc = fmaf(d_row[o], w[static_cast<size_t>(o) * u_in + k], acc);
        }
        dx[idx] = acc;
    }
}

// Accumulates (+=) dw[o, k] += sum_r dout[r, o] * x[r, k] (distinct (o,k) -> zero atomics).
// Launch: grid=(min(ceil(out_f*in_f/256), 65535), 1, 1), block=(256, 1, 1), smem=0.
extern "C" __global__ void linear_f32_bwd_dw_kernel(
    const float* __restrict__ dout,
    const float* __restrict__ x,
    float* __restrict__ dw,
    int rows,
    int out_f,
    int in_f
) {
    if (rows <= 0 || out_f <= 0 || in_f <= 0) {
        return;
    }
    const size_t u_out = static_cast<size_t>(out_f);
    const size_t u_in = static_cast<size_t>(in_f);
    const size_t total = u_out * u_in;
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = tid; idx < total; idx += stride) {
        const size_t o = idx / u_in;
        const size_t k = idx - o * u_in;
        float acc = 0.0f;
        for (int r = 0; r < rows; ++r) {
            const size_t ur = static_cast<size_t>(r);
            acc = fmaf(dout[ur * u_out + o], x[ur * u_in + k], acc);
        }
        dw[idx] += acc;
    }
}

// 10h. Fused linear dot + bias + stable masked BCEWithLogits for HaltingHead.
// Writes optional `out_logits[r]`, accumulates (+=) `d_p_step` (active rows only),
// `d_w`, `d_b`, and optional unscaled `metrics[metric_loss_slot]` (`lambda_halt * mean_bce`).
// Gradients are scaled by `lambda_halt * grad_scale / active_count`.
// When `active_count <= 0`, skips loss/grad division cleanly (zero 0/0 NaN).
// Launch: grid=(min(rows, 1024), 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void halting_bce_fwd_bwd_kernel(
    const float* __restrict__ p_step,
    const float* __restrict__ w,
    const float* __restrict__ b,
    const float* __restrict__ targets,
    const uint8_t* __restrict__ mask,
    int rows,
    int D,
    int active_count,
    float lambda_halt,
    float grad_scale,
    float* __restrict__ out_logits,
    float* __restrict__ d_p_step,
    float* __restrict__ d_w,
    float* __restrict__ d_b,
    float* __restrict__ metrics,
    int metric_loss_slot
) {
    if (rows <= 0 || D <= 0) {
        return;
    }
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_D = static_cast<size_t>(D);
    const double bias = static_cast<double>(b[0]);
    const bool has_active = (active_count > 0);
    const double unscaled_scale = has_active
        ? (static_cast<double>(lambda_halt) / static_cast<double>(active_count))
        : 0.0;
    const double grad_s = unscaled_scale * static_cast<double>(grad_scale);

    double block_loss_sum = 0.0;
    double block_db = 0.0;

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t off = static_cast<size_t>(r) * u_D;
        double local_dot = 0.0;
        for (int j = tid; j < D; j += bdim) {
            local_dot += static_cast<double>(p_step[off + static_cast<size_t>(j)]) *
                         static_cast<double>(w[j]);
        }
        const double x = block_sum_f64(local_dot, s_red) + bias;
        if (tid == 0 && out_logits != nullptr) {
            out_logits[r] = static_cast<float>(x);
        }

        if (!has_active || (mask != nullptr && mask[r] == 0u)) {
            continue;
        }

        const double y = static_cast<double>(targets[r]);
        if (tid == 0) {
            const double row_loss = fmax(x, 0.0) - x * y + log1p(exp(-fabs(x)));
            block_loss_sum += row_loss * unscaled_scale;
        }
        if (grad_s != 0.0) {
            const double sig = (x >= 0.0)
                ? (1.0 / (1.0 + exp(-x)))
                : (exp(x) / (1.0 + exp(x)));
            const double dl = (sig - y) * grad_s;
            if (tid == 0) {
                block_db += dl;
            }
            for (int j = tid; j < D; j += bdim) {
                const size_t idx = off + static_cast<size_t>(j);
                if (d_p_step != nullptr) {
                    d_p_step[idx] += static_cast<float>(dl * static_cast<double>(w[j]));
                }
                if (d_w != nullptr) {
                    atomicAdd(
                        &d_w[j],
                        static_cast<float>(dl * static_cast<double>(p_step[idx]))
                    );
                }
            }
        }
    }

    if (tid == 0) {
        if (block_loss_sum != 0.0) {
            accumulate_metric(metrics, metric_loss_slot, static_cast<float>(block_loss_sum));
        }
        if (block_db != 0.0 && d_b != nullptr) {
            atomicAdd(d_b, static_cast<float>(block_db));
        }
    }
}

// 10i. Fused bias add + masked softmax CE for small inverse-dynamics heads (C <= 1024).
// Uses static 4 KB __shared__ float s_logits[1024] (zero dynamic smem), ignore_label = 0xFFFF.
// Zero atomics on `d_logits`; accumulates (+=) `d_bias` via atomicAdd and unscaled loss
// (`lambda_inv * mean_ce`) into `metrics[metric_loss_slot]`.
// When `valid_count <= 0`, emits exact 0.0 loss and 0.0 finite `d_logits` (zero 0/0 NaN).
// Launch: grid=(min(rows, 1024), 1, 1), block=(256, 1, 1), smem=0 (static).
extern "C" __global__ void small_ce_bias_fwd_bwd_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const uint16_t* __restrict__ labels,
    int rows,
    int C,
    int valid_count,
    float lambda_inv,
    float grad_scale,
    float* __restrict__ out_logits,
    float* __restrict__ d_logits,
    float* __restrict__ d_bias,
    float* __restrict__ metrics,
    int metric_loss_slot
) {
    if (rows <= 0 || C < 2 || C > 1024) {
        return;
    }
    __shared__ float s_logits[1024];
    __shared__ double s_red[JEPA_MAX_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t u_C = static_cast<size_t>(C);
    const bool has_valid = (valid_count > 0);
    const double unscaled_scale = has_valid
        ? (static_cast<double>(lambda_inv) / static_cast<double>(valid_count))
        : 0.0;
    const double grad_s = unscaled_scale * static_cast<double>(grad_scale);

    double block_loss_sum = 0.0;

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        const size_t off = static_cast<size_t>(r) * u_C;
        const uint16_t lbl = labels[r];
        for (int c = tid; c < C; c += bdim) {
            const float z = logits[off + static_cast<size_t>(c)] + bias[c];
            s_logits[c] = z;
            if (out_logits != nullptr) {
                out_logits[off + static_cast<size_t>(c)] = z;
            }
        }
        __syncthreads();

        if (!has_valid || lbl == 0xFFFFu || static_cast<int>(lbl) >= C) {
            if (d_logits != nullptr) {
                for (int c = tid; c < C; c += bdim) {
                    d_logits[off + static_cast<size_t>(c)] = 0.0f;
                }
            }
            __syncthreads();
            continue;
        }

        double local_max = -static_cast<double>(INFINITY);
        for (int c = tid; c < C; c += bdim) {
            const double z = static_cast<double>(s_logits[c]);
            if (z > local_max) {
                local_max = z;
            }
        }
        const double row_max = block_max_f64(local_max, s_red);

        double local_sum_exp = 0.0;
        for (int c = tid; c < C; c += bdim) {
            local_sum_exp += exp(static_cast<double>(s_logits[c]) - row_max);
        }
        const double sum_exp = block_sum_f64(local_sum_exp, s_red);
        const double lse = row_max + log(sum_exp);
        const int target = static_cast<int>(lbl);

        if (tid == 0) {
            block_loss_sum += (lse - static_cast<double>(s_logits[target])) * unscaled_scale;
        }

        for (int c = tid; c < C; c += bdim) {
            const double prob = exp(static_cast<double>(s_logits[c]) - lse);
            const double g = (c == target) ? (prob - 1.0) : prob;
            const float dl = static_cast<float>(g * grad_s);
            if (d_logits != nullptr) {
                d_logits[off + static_cast<size_t>(c)] = dl;
            }
            if (grad_s != 0.0 && d_bias != nullptr && dl != 0.0f) {
                atomicAdd(&d_bias[c], dl);
            }
        }
        __syncthreads();
    }

    if (tid == 0 && block_loss_sum != 0.0) {
        accumulate_metric(metrics, metric_loss_slot, static_cast<float>(block_loss_sum));
    }
}

// 10j. Zero-sync scalar increment for device MetricsDevBuf (e.g. StepQaCount).
// Launch: grid=(1, 1, 1), block=(1, 1, 1), smem=0.
extern "C" __global__ void metrics_add_scalar_kernel(
    float* __restrict__ metrics,
    int slot,
    float val
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        accumulate_metric(metrics, slot, val);
    }
}
