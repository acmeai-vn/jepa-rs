const DIR_NORM_EPS: f64 = 1e-12;

/// LeJEPA Sketched Isotropic Gaussian Regularization via Epps-Pulley ECF statistic.
///
/// Mirrors `jepa_lab.model.reasoner._compute_sigreg_loss`:
/// - Rescales unit-sphere latents by `sqrt(dim)`.
/// - `dirs` is row-major `[dim, num_slices]`, normalized per column (`p=2, eps=1e-12`).
/// - Evaluates weighted trapezoidal integral over `num_knots` in `[-t_max, t_max]`.
/// - When `valid_mask` is `Some`, pools only valid tokens (`< 2` valid returns `(0.0, zeros)`).
#[allow(clippy::too_many_arguments)]
pub fn sigreg_fwd_bwd(
    z: &[f32],
    n_samples: usize,
    dim: usize,
    valid_mask: Option<&[bool]>,
    dirs: &[f32],
    num_slices: usize,
    num_knots: usize,
    t_max: f32,
) -> (f32, Vec<f32>) {
    assert_eq!(
        z.len(),
        n_samples * dim,
        "sigreg_fwd_bwd: z.len() {} != n_samples ({n_samples}) * dim ({dim})",
        z.len()
    );
    if let Some(mask) = valid_mask {
        assert_eq!(
            mask.len(),
            n_samples,
            "sigreg_fwd_bwd: valid_mask.len() {} != n_samples ({n_samples})",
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
    if nv < 2 || dim == 0 {
        return (0.0, vec![0.0; z.len()]);
    }

    assert!(num_slices > 0, "sigreg_fwd_bwd: num_slices must be > 0");
    assert!(num_knots >= 2, "sigreg_fwd_bwd: num_knots must be >= 2");
    assert!(
        t_max.is_finite() && t_max > 0.0,
        "sigreg_fwd_bwd: t_max must be finite and > 0, got {t_max}"
    );
    assert_eq!(
        dirs.len(),
        dim * num_slices,
        "sigreg_fwd_bwd: dirs.len() {} != dim ({dim}) * num_slices ({num_slices})",
        dirs.len()
    );

    // Normalize dirs per column [dim, num_slices], p=2, eps=1e-12.
    let mut d_hat = vec![0.0f64; dim * num_slices];
    for s in 0..num_slices {
        let mut sq_sum = 0.0f64;
        for j in 0..dim {
            let v = dirs[j * num_slices + s] as f64;
            sq_sum += v * v;
        }
        let denom = sq_sum.sqrt().max(DIR_NORM_EPS);
        let inv_denom = 1.0 / denom;
        for j in 0..dim {
            d_hat[j * num_slices + s] = (dirs[j * num_slices + s] as f64) * inv_denom;
        }
    }

    // Build knot grid, trapezoidal weights, and standard normal characteristic function phi(t).
    let t_max_f64 = t_max as f64;
    let dt = (2.0 * t_max_f64) / ((num_knots - 1) as f64);
    let mut knots = vec![0.0f64; num_knots];
    let mut weights = vec![dt; num_knots];
    let mut phi = vec![0.0f64; num_knots];
    for k in 0..num_knots {
        let tk = if k + 1 == num_knots {
            t_max_f64
        } else {
            -t_max_f64 + (k as f64) * dt
        };
        knots[k] = tk;
        phi[k] = (-0.5 * tk * tk).exp();
    }
    weights[0] = 0.5 * dt;
    weights[num_knots - 1] = 0.5 * dt;

    let scale = (dim as f64).sqrt();
    let inv_nv = 1.0 / (nv as f64);
    let inv_s = 1.0 / (num_slices as f64);

    // Project valid rows: u[r, s] = (z[orig_r] * sqrt(dim)) . d_hat[:, s].
    let mut u = vec![0.0f64; nv * num_slices];
    for (r, &orig_r) in valid_indices.iter().enumerate() {
        let z_off = orig_r * dim;
        let u_off = r * num_slices;
        for s in 0..num_slices {
            let mut acc = 0.0f64;
            for j in 0..dim {
                acc += (z[z_off + j] as f64) * d_hat[j * num_slices + s];
            }
            u[u_off + s] = acc * scale;
        }
    }

    let mut d_z_valid = vec![0.0f64; nv * dim];
    let mut ecf_cos = vec![0.0f64; num_knots];
    let mut ecf_sin = vec![0.0f64; num_knots];
    let mut coeff_c = vec![0.0f64; num_knots];
    let mut coeff_s = vec![0.0f64; num_knots];
    let mut loss_sum = 0.0f64;

    for s in 0..num_slices {
        for k in 0..num_knots {
            let tk = knots[k];
            let mut c_sum = 0.0f64;
            let mut s_sum = 0.0f64;
            for r in 0..nv {
                let angle = u[r * num_slices + s] * tk;
                c_sum += angle.cos();
                s_sum += angle.sin();
            }
            let c_mean = c_sum * inv_nv;
            let s_mean = s_sum * inv_nv;
            ecf_cos[k] = c_mean;
            ecf_sin[k] = s_mean;

            let diff_c = c_mean - phi[k];
            let err = (diff_c * diff_c + s_mean * s_mean) * phi[k];
            loss_sum += err * weights[k];

            let common = 2.0 * inv_s * inv_nv * weights[k] * phi[k] * tk;
            coeff_c[k] = common * diff_c;
            coeff_s[k] = common * s_mean;
        }

        for r in 0..nv {
            let urs = u[r * num_slices + s];
            let mut d_urs = 0.0f64;
            for k in 0..num_knots {
                let angle = urs * knots[k];
                d_urs += -coeff_c[k] * angle.sin() + coeff_s[k] * angle.cos();
            }
            let scaled_du = scale * d_urs;
            let dz_off = r * dim;
            for j in 0..dim {
                d_z_valid[dz_off + j] += scaled_du * d_hat[j * num_slices + s];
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

    ((loss_sum * inv_s) as f32, d_z)
}
