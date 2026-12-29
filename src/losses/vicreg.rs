const VAR_EPS: f64 = 1e-4;
const UNIF_NORM_EPS: f64 = 1e-12;
const UNIF_MAX_SAMPLES: usize = 512;

/// VICReg variance + Wishart-debiased covariance + capped-512 hypersphere uniformity loss.
///
/// Mirrors `jepa_lab.model.reasoner._compute_vicreg_loss`.
/// When `valid_mask` is `Some`, only valid rows participate and masked rows receive zero grad.
pub fn vicreg_unif_fwd_bwd(
    z: &[f32],
    n_samples: usize,
    dim: usize,
    valid_mask: Option<&[bool]>,
    lambda_var: f32,
    lambda_cov: f32,
    lambda_unif: f32,
) -> (f32, Vec<f32>) {
    assert_eq!(
        z.len(),
        n_samples * dim,
        "vicreg_unif_fwd_bwd: z.len() {} != n_samples ({n_samples}) * dim ({dim})",
        z.len()
    );
    if let Some(mask) = valid_mask {
        assert_eq!(
            mask.len(),
            n_samples,
            "vicreg_unif_fwd_bwd: valid_mask.len() {} != n_samples ({n_samples})",
            mask.len()
        );
    }

    let valid_indices: Vec<usize> = match valid_mask {
        Some(mask) => mask
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v { Some(i) } else { None })
            .collect(),
        None => (0..n_samples).collect(),
    };
    let nv = valid_indices.len();
    if nv == 0 || dim == 0 {
        return (0.0, vec![0.0; z.len()]);
    }

    let lv = lambda_var as f64;
    let lc = lambda_cov as f64;
    let lu = lambda_unif as f64;
    let dim_f64 = dim as f64;
    let nv_f64 = nv as f64;
    let scale = dim_f64.sqrt();

    let mut d_z_valid = vec![0.0f64; nv * dim];
    let mut total_loss = 0.0f64;

    // Rescale unit-sphere latents by sqrt(d) and center along sample axis for var/cov terms.
    let need_scaled = lv != 0.0 || (lc != 0.0 && nv > 1);
    let mut z_centered = if need_scaled {
        vec![0.0f64; nv * dim]
    } else {
        Vec::new()
    };
    if need_scaled {
        let mut mean = vec![0.0f64; dim];
        for (r, &orig_r) in valid_indices.iter().enumerate() {
            let z_off = orig_r * dim;
            let c_off = r * dim;
            for j in 0..dim {
                let v = (z[z_off + j] as f64) * scale;
                z_centered[c_off + j] = v;
                mean[j] += v;
            }
        }
        let inv_nv = 1.0 / nv_f64;
        for m in &mut mean {
            *m *= inv_nv;
        }
        for r in 0..nv {
            let c_off = r * dim;
            for j in 0..dim {
                z_centered[c_off + j] -= mean[j];
            }
        }
    }

    // 1) Variance term: mean(relu(1 - sqrt(var(unbiased=False) + 1e-4))).
    if lv != 0.0 {
        let inv_nv = 1.0 / nv_f64;
        let mut var_sum = 0.0f64;
        for j in 0..dim {
            let mut sq_sum = 0.0f64;
            for r in 0..nv {
                let xc = z_centered[r * dim + j];
                sq_sum += xc * xc;
            }
            let var_j = sq_sum * inv_nv;
            let std_j = (var_j + VAR_EPS).sqrt();
            let hinge = 1.0 - std_j;
            if hinge > 0.0 {
                var_sum += hinge;
                let coeff = -lv * scale / (dim_f64 * nv_f64 * std_j);
                for r in 0..nv {
                    d_z_valid[r * dim + j] += coeff * z_centered[r * dim + j];
                }
            }
        }
        total_loss += lv * (var_sum / dim_f64);
    }

    // 2) Wishart-debiased covariance term: relu(raw_cov - (d - 1) / (N - 1)).
    if lc != 0.0 && nv > 1 {
        let nm1 = (nv - 1) as f64;
        let inv_nm1 = 1.0 / nm1;
        let mut cov = vec![0.0f64; dim * dim];
        for r in 0..nv {
            let row = &z_centered[r * dim..(r + 1) * dim];
            for a in 0..dim {
                let xa = row[a];
                let cov_row = &mut cov[a * dim..(a + 1) * dim];
                for b in 0..dim {
                    cov_row[b] += xa * row[b];
                }
            }
        }
        let mut off_diag_sq = 0.0f64;
        for a in 0..dim {
            for b in 0..dim {
                let idx = a * dim + b;
                let c = cov[idx] * inv_nm1;
                cov[idx] = c;
                if a != b {
                    off_diag_sq += c * c;
                }
            }
        }
        let raw_cov = off_diag_sq / dim_f64;
        let bias = ((dim - 1) as f64) * inv_nm1;
        let cov_loss = raw_cov - bias;
        if cov_loss > 0.0 {
            total_loss += lc * cov_loss;
            let coeff = (4.0 * lc * scale) / (dim_f64 * nm1);
            for r in 0..nv {
                let c_off = r * dim;
                for a in 0..dim {
                    let mut acc = 0.0f64;
                    for b in 0..dim {
                        if b != a {
                            acc += z_centered[c_off + b] * cov[a * dim + b];
                        }
                    }
                    d_z_valid[c_off + a] += coeff * acc;
                }
            }
        }
    }

    // 3) Capped-512 even-stride hypersphere uniformity term.
    if lu > 0.0 && nv > 1 {
        let sub_valid_pos: Vec<usize> = if nv > UNIF_MAX_SAMPLES {
            let last = nv - 1;
            let denom = UNIF_MAX_SAMPLES - 1;
            (0..UNIF_MAX_SAMPLES).map(|i| (i * last) / denom).collect()
        } else {
            (0..nv).collect()
        };
        let m_u = sub_valid_pos.len();
        let mut z_u = vec![0.0f64; m_u * dim];
        let mut norms = vec![0.0f64; m_u];
        for (p, &vr) in sub_valid_pos.iter().enumerate() {
            let orig_r = valid_indices[vr];
            let z_off = orig_r * dim;
            let u_off = p * dim;
            let mut sq_sum = 0.0f64;
            for j in 0..dim {
                let v = z[z_off + j] as f64;
                sq_sum += v * v;
            }
            let norm = sq_sum.sqrt();
            norms[p] = norm;
            let inv_denom = 1.0 / norm.max(UNIF_NORM_EPS);
            for j in 0..dim {
                z_u[u_off + j] = (z[z_off + j] as f64) * inv_denom;
            }
        }

        // Compute pairwise dots and find max off-diagonal logit for stable logsumexp.
        let mut dots = vec![0.0f64; m_u * m_u];
        let mut max_logit = f64::NEG_INFINITY;
        for p in 0..m_u {
            let zp = &z_u[p * dim..(p + 1) * dim];
            for q in (p + 1)..m_u {
                let zq = &z_u[q * dim..(q + 1) * dim];
                let mut dot = 0.0f64;
                for j in 0..dim {
                    dot += zp[j] * zq[j];
                }
                dots[p * m_u + q] = dot;
                dots[q * m_u + p] = dot;
                let sq_dist = (2.0 - 2.0 * dot).max(0.0);
                let logit = -2.0 * sq_dist;
                if logit > max_logit {
                    max_logit = logit;
                }
            }
        }

        let mut sum_exp = 0.0f64;
        for p in 0..m_u {
            for q in (p + 1)..m_u {
                let dot = dots[p * m_u + q];
                let sq_dist = (2.0 - 2.0 * dot).max(0.0);
                let logit = -2.0 * sq_dist;
                sum_exp += 2.0 * (logit - max_logit).exp();
            }
        }

        let lse = max_logit + sum_exp.ln();
        let n_pairs = (m_u * (m_u - 1)) as f64;
        let unif_loss = lse - n_pairs.ln() + 4.0;
        if unif_loss > 0.0 {
            total_loss += lu * unif_loss;
            let inv_sum_exp = 1.0 / sum_exp;
            let mut d_zu = vec![0.0f64; m_u * dim];
            for p in 0..m_u {
                for q in (p + 1)..m_u {
                    let dot = dots[p * m_u + q];
                    let raw_sq = 2.0 - 2.0 * dot;
                    if raw_sq > 0.0 {
                        let logit = -2.0 * raw_sq;
                        let w = (logit - max_logit).exp() * inv_sum_exp;
                        // Both (p, q) and (q, p) contribute symmetrically: 2 * 4 * lu * w.
                        let coeff = 8.0 * lu * w;
                        let p_off = p * dim;
                        let q_off = q * dim;
                        for j in 0..dim {
                            d_zu[p_off + j] += coeff * z_u[q_off + j];
                            d_zu[q_off + j] += coeff * z_u[p_off + j];
                        }
                    }
                }
            }

            // Backprop through L2 normalization onto valid rows (unscaled z).
            for (p, &vr) in sub_valid_pos.iter().enumerate() {
                let u_off = p * dim;
                let dst_off = vr * dim;
                let norm = norms[p];
                if norm > UNIF_NORM_EPS {
                    let mut dot_gz = 0.0f64;
                    for j in 0..dim {
                        dot_gz += d_zu[u_off + j] * z_u[u_off + j];
                    }
                    let inv_norm = 1.0 / norm;
                    for j in 0..dim {
                        d_z_valid[dst_off + j] +=
                            (d_zu[u_off + j] - dot_gz * z_u[u_off + j]) * inv_norm;
                    }
                } else {
                    let inv_eps = 1.0 / UNIF_NORM_EPS;
                    for j in 0..dim {
                        d_z_valid[dst_off + j] += d_zu[u_off + j] * inv_eps;
                    }
                }
            }
        }
    }

    let mut d_z = vec![0.0f32; z.len()];
    for (r, &orig_r) in valid_indices.iter().enumerate() {
        let src_off = r * dim;
        let dst_off = orig_r * dim;
        for j in 0..dim {
            d_z[dst_off + j] = d_z_valid[src_off + j] as f32;
        }
    }

    (total_loss as f32, d_z)
}
