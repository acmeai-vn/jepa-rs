use crate::backend::Tensor;
use crate::error::{AppError, Result};
use crate::losses::sst::cosine_sst_fwd_bwd;

const MAX_COS_SAMPLES: usize = 512;
const MAX_SVD_SAMPLES: usize = 4096;
const STD_WARN_THRESHOLD: f32 = 0.015;
const COS_WARN_THRESHOLD: f32 = 0.85;
const RANK_WARN_RATIO: f32 = 0.10;
const SV_EPS: f64 = 1e-12;
const JACOBI_TOL: f64 = 1e-12;
const MAX_JACOBI_SWEEPS: usize = 64;

pub const DRIFT_HORIZONS: [usize; 4] = [1, 4, 8, 16];

#[derive(Debug, Clone, PartialEq)]
pub struct RolloutDriftMetrics {
    pub k_max: usize,
    pub loss_by_k: Vec<(usize, f32)>,
    pub rel_drift_pct: Vec<(usize, f32)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CollapseMetrics {
    pub std_per_dim: f32,
    pub avg_pairwise_cos: f32,
    pub effective_rank: f32,
    pub d_model: f32,
    pub collapsed_warning: bool,
}

fn even_indices(total: usize, max_count: usize) -> Vec<usize> {
    if total <= max_count {
        return (0..total).collect();
    }
    let last = total - 1;
    let denom = max_count - 1;
    (0..max_count).map(|i| (i * last) / denom).collect()
}

/// One-sided Jacobi SVD returning singular values of a column-major matrix `cols[col][row]`.
///
/// Works on `num_cols <= num_rows` (transpose the input first if `rows < cols`).
fn one_sided_jacobi_singular_values(cols: &mut [Vec<f64>]) -> Vec<f64> {
    let k = cols.len();
    if k == 0 {
        return Vec::new();
    }
    let m = cols[0].len();
    if m == 0 {
        return vec![0.0; k];
    }

    for _sweep in 0..MAX_JACOBI_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..k {
            for q in (p + 1)..k {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = 0.0f64;
                for (&ap, &aq) in cols[p].iter().zip(cols[q].iter()).take(m) {
                    alpha += ap * ap;
                    beta += aq * aq;
                    gamma += ap * aq;
                }
                let denom = (alpha * beta).sqrt();
                if denom <= 1e-30 {
                    continue;
                }
                let rel = gamma.abs() / denom;
                if rel > max_off {
                    max_off = rel;
                }
                if rel <= JACOBI_TOL {
                    continue;
                }
                let zeta = (beta - alpha) / (2.0 * gamma);
                let sign = if zeta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                // Rotate columns p and q: col_p' = c*col_p - s*col_q, col_q' = s*col_p + c*col_q.
                let (left, right) = cols.split_at_mut(q);
                let cp = &mut left[p];
                let cq = &mut right[0];
                for r in 0..m {
                    let ap = cp[r];
                    let aq = cq[r];
                    cp[r] = c * ap - s * aq;
                    cq[r] = s * ap + c * aq;
                }
            }
        }
        if max_off <= JACOBI_TOL {
            break;
        }
    }

    cols.iter()
        .map(|col| {
            let sq: f64 = col.iter().map(|&v| v * v).sum();
            sq.sqrt()
        })
        .collect()
}

/// Compute collapse diagnostics matching `jepa_lab.eval.collapse_metrics.compute_collapse_metrics`.
pub fn compute_collapse_metrics(
    latents: &[f32],
    n_samples: usize,
    dim: usize,
) -> Result<CollapseMetrics> {
    if n_samples == 0 || dim == 0 {
        return Err(AppError::InvalidInput(format!(
            "compute_collapse_metrics requires n_samples > 0 and dim > 0, got ({n_samples}, {dim})"
        )));
    }
    let expected = n_samples.checked_mul(dim).ok_or_else(|| {
        AppError::InvalidInput("compute_collapse_metrics shape overflow".to_string())
    })?;
    if latents.len() != expected {
        return Err(AppError::ShapeMismatch {
            name: "compute_collapse_metrics.latents".to_string(),
            expected: vec![n_samples, dim],
            got: vec![latents.len()],
        });
    }

    // 1) std_per_dim (unbiased=False, averaged across dims).
    let inv_n = 1.0 / (n_samples as f64);
    let mut means = vec![0.0f64; dim];
    for r in 0..n_samples {
        let off = r * dim;
        for j in 0..dim {
            means[j] += latents[off + j] as f64;
        }
    }
    for m in &mut means {
        *m *= inv_n;
    }
    let mut std_sum = 0.0f64;
    for j in 0..dim {
        let mj = means[j];
        let mut sq = 0.0f64;
        for r in 0..n_samples {
            let d = (latents[r * dim + j] as f64) - mj;
            sq += d * d;
        }
        std_sum += (sq * inv_n).sqrt();
    }
    let std_per_dim = (std_sum / (dim as f64)) as f32;

    // 2) avg_pairwise_cos (capped at 512 evenly spaced samples).
    let cos_indices = even_indices(n_samples, MAX_COS_SAMPLES);
    let m_cos = cos_indices.len();
    let avg_pairwise_cos = if m_cos >= 2 {
        let mut z_cos = vec![0.0f64; m_cos * dim];
        for (p, &orig_r) in cos_indices.iter().enumerate() {
            let src = orig_r * dim;
            let dst = p * dim;
            let mut sq = 0.0f64;
            for j in 0..dim {
                let v = latents[src + j] as f64;
                sq += v * v;
            }
            let inv_norm = 1.0 / sq.sqrt().max(SV_EPS);
            for j in 0..dim {
                z_cos[dst + j] = (latents[src + j] as f64) * inv_norm;
            }
        }
        let mut sim_sum = 0.0f64;
        for p in 0..m_cos {
            let rp = &z_cos[p * dim..(p + 1) * dim];
            for q in (p + 1)..m_cos {
                let rq = &z_cos[q * dim..(q + 1) * dim];
                let mut dot = 0.0f64;
                for j in 0..dim {
                    dot += rp[j] * rq[j];
                }
                sim_sum += dot;
            }
        }
        let n_pairs = (m_cos * (m_cos - 1)) as f64;
        ((2.0 * sim_sum) / n_pairs) as f32
    } else {
        0.0
    };

    // 3) effective_rank via SVD entropy (capped at 4096 rows).
    let svd_indices = even_indices(n_samples, MAX_SVD_SAMPLES);
    let m_svd = svd_indices.len();
    let mut cols: Vec<Vec<f64>> = if m_svd >= dim {
        let mut c = vec![vec![0.0f64; m_svd]; dim];
        for (r, &orig_r) in svd_indices.iter().enumerate() {
            let off = orig_r * dim;
            for j in 0..dim {
                c[j][r] = latents[off + j] as f64;
            }
        }
        c
    } else {
        let mut c = vec![vec![0.0f64; dim]; m_svd];
        for (r, &orig_r) in svd_indices.iter().enumerate() {
            let off = orig_r * dim;
            for j in 0..dim {
                c[r][j] = latents[off + j] as f64;
            }
        }
        c
    };
    let svs: Vec<f64> = one_sided_jacobi_singular_values(&mut cols)
        .into_iter()
        .filter(|&s| s > SV_EPS)
        .collect();
    let effective_rank = if svs.is_empty() {
        0.0f32
    } else {
        let sum_sv: f64 = svs.iter().sum();
        let mut entropy = 0.0f64;
        for s in svs {
            let p = s / sum_sv;
            entropy -= p * p.ln();
        }
        entropy.exp() as f32
    };

    let d_model = dim as f32;
    let collapsed_warning = std_per_dim < STD_WARN_THRESHOLD
        || avg_pairwise_cos > COS_WARN_THRESHOLD
        || effective_rank < (RANK_WARN_RATIO * d_model);

    Ok(CollapseMetrics {
        std_per_dim,
        avg_pairwise_cos,
        effective_rank,
        d_model,
        collapsed_warning,
    })
}

/// Compute multi-horizon rollout drift metrics directly from `p_rollout` and EMA `z_target`.
///
/// Each `(k, l_k)` in `loss_by_k` is the mean scaled cosine SST loss strictly at rollout step
/// `s = k - 1` (`p_rollout[b, k - 1]` vs `z_target[b, t0[b] + k]`), NOT a cumulative mean.
#[allow(clippy::too_many_arguments)]
pub fn compute_rollout_drift_from_tensors(
    p_rollout: &[f32],
    z_target: &[f32],
    batch_size: usize,
    t_max: usize,
    max_steps: usize,
    dim: usize,
    t0s: &[usize],
    ks: &[usize],
    cosine_k: f32,
) -> Result<Option<RolloutDriftMetrics>> {
    if t0s.len() != batch_size {
        return Err(AppError::ShapeMismatch {
            name: "compute_rollout_drift_from_tensors.t0s".to_string(),
            expected: vec![batch_size],
            got: vec![t0s.len()],
        });
    }
    if ks.len() != batch_size {
        return Err(AppError::ShapeMismatch {
            name: "compute_rollout_drift_from_tensors.ks".to_string(),
            expected: vec![batch_size],
            got: vec![ks.len()],
        });
    }
    let expected_p = batch_size
        .checked_mul(max_steps)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| {
            AppError::InvalidInput("compute_rollout_drift_from_tensors p_rollout overflow".into())
        })?;
    if p_rollout.len() != expected_p {
        return Err(AppError::ShapeMismatch {
            name: "compute_rollout_drift_from_tensors.p_rollout".to_string(),
            expected: vec![batch_size, max_steps, dim],
            got: vec![p_rollout.len()],
        });
    }
    let expected_z = batch_size
        .checked_mul(t_max)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| {
            AppError::InvalidInput("compute_rollout_drift_from_tensors z_target overflow".into())
        })?;
    if z_target.len() != expected_z {
        return Err(AppError::ShapeMismatch {
            name: "compute_rollout_drift_from_tensors.z_target".to_string(),
            expected: vec![batch_size, t_max, dim],
            got: vec![z_target.len()],
        });
    }

    if batch_size == 0 || t_max == 0 || max_steps == 0 || dim == 0 {
        return Ok(None);
    }

    let k_max = max_steps.min(ks.iter().copied().max().unwrap_or(0));
    if k_max == 0 {
        return Ok(None);
    }

    let mut loss_by_k = Vec::new();
    for &k in &DRIFT_HORIZONS {
        if k > k_max {
            break;
        }
        let s = k - 1;
        let mut pred_rows = Vec::new();
        let mut tgt_rows = Vec::new();
        let mut n_valid = 0usize;
        for bi in 0..batch_size {
            if s < ks[bi] {
                if let Some(tgt_pos) = t0s[bi].checked_add(k) {
                    if tgt_pos < t_max {
                        let p_off = (bi * max_steps + s) * dim;
                        let z_off = (bi * t_max + tgt_pos) * dim;
                        pred_rows.extend_from_slice(&p_rollout[p_off..p_off + dim]);
                        tgt_rows.extend_from_slice(&z_target[z_off..z_off + dim]);
                        n_valid += 1;
                    }
                }
            }
        }
        if n_valid == 0 {
            continue;
        }
        let pred_t = Tensor::from_vec(vec![n_valid, dim], pred_rows)?;
        let tgt_t = Tensor::from_vec(vec![n_valid, dim], tgt_rows)?;
        let (loss, _mean_cos, _d_pred) = cosine_sst_fwd_bwd(&pred_t, &tgt_t, None, cosine_k);
        loss_by_k.push((k, loss));
    }

    if loss_by_k.is_empty() {
        return Ok(None);
    }

    let l1_opt = loss_by_k.iter().find(|&&(k, _)| k == 1).map(|&(_, l)| l);
    let mut rel_drift_pct = Vec::new();
    if let Some(l1) = l1_opt {
        let denom = l1.max(1e-8);
        for &(k, lk) in &loss_by_k {
            if k > 1 {
                rel_drift_pct.push((k, (lk - l1) / denom * 100.0));
            }
        }
    }

    Ok(Some(RolloutDriftMetrics {
        k_max,
        loss_by_k,
        rel_drift_pct,
    }))
}
