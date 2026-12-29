const DIR_NORM_EPS: f64 = 1e-12;

/// Pure-FP32 (f64-accumulated CPU reference) Weak-SIGReg sketched covariance matching loss.
///
/// Replaces the FP64 sin/cos Epps-Pulley ECF statistic with exact Gram-target covariance
/// matching:
/// - Normalizes each column of `dirs` (`[dim, num_slices]`) to unit L2 norm (`eps = 1e-12`).
/// - Projects valid rows: `U = sqrt(dim) * Z_valid @ D_hat` (`[nv, num_slices]`).
/// - Centers columns: `U_bar = U - mean(U, dim=0)`.
/// - Computes empirical covariance `Sigma_U = (1 / (nv - 1)) * U_bar^T @ U_bar`.
/// - Compares against exact Gram target `G = D_hat^T @ D_hat` so isotropic data yields
///   zero loss and zero gradient for all `(dim, num_slices)` including `num_slices > dim`.
/// - `L = (1 / S) * ||Sigma_U - G||_F^2`, `dL/dZ_valid = 4*sqrt(dim)/(S*(nv-1)) * (U_bar @ E) @ D_hat^T`.
///
/// When `nv < 2` or `dim == 0`, returns `(0.0, zeros)`.
pub fn weak_sigreg_fwd_bwd(
    z: &[f32],
    n_samples: usize,
    dim: usize,
    valid_mask: Option<&[bool]>,
    dirs: &[f32],
    num_slices: usize,
) -> (f32, Vec<f32>) {
    assert_eq!(
        z.len(),
        n_samples * dim,
        "weak_sigreg_fwd_bwd: z.len() {} != n_samples ({n_samples}) * dim ({dim})",
        z.len()
    );
    if let Some(mask) = valid_mask {
        assert_eq!(
            mask.len(),
            n_samples,
            "weak_sigreg_fwd_bwd: valid_mask.len() {} != n_samples ({n_samples})",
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

    assert!(
        num_slices > 0,
        "weak_sigreg_fwd_bwd: num_slices must be > 0"
    );
    assert_eq!(
        dirs.len(),
        dim * num_slices,
        "weak_sigreg_fwd_bwd: dirs.len() {} != dim ({dim}) * num_slices ({num_slices})",
        dirs.len()
    );

    // 1. Normalize dirs per column [dim, num_slices], p=2, eps=1e-12.
    let mut d_hat = vec![0.0f64; dim * num_slices];
    for s in 0..num_slices {
        let mut sq_sum = 0.0f64;
        for j in 0..dim {
            let v = dirs[j * num_slices + s] as f64;
            sq_sum += v * v;
        }
        let inv_denom = 1.0 / sq_sum.sqrt().max(DIR_NORM_EPS);
        for j in 0..dim {
            d_hat[j * num_slices + s] = (dirs[j * num_slices + s] as f64) * inv_denom;
        }
    }

    let scale = (dim as f64).sqrt();
    let inv_nv = 1.0 / (nv as f64);
    let inv_nm1 = 1.0 / ((nv - 1) as f64);
    let inv_s = 1.0 / (num_slices as f64);

    // 2. Project valid rows: U = sqrt(dim) * Z_valid @ D_hat [nv, S].
    let mut u = vec![0.0f64; nv * num_slices];
    let mut mean = vec![0.0f64; num_slices];
    for (r, &orig_r) in valid_indices.iter().enumerate() {
        let z_off = orig_r * dim;
        let u_off = r * num_slices;
        for j in 0..dim {
            let zv = (z[z_off + j] as f64) * scale;
            let d_row = &d_hat[j * num_slices..(j + 1) * num_slices];
            for s in 0..num_slices {
                u[u_off + s] += zv * d_row[s];
            }
        }
        for s in 0..num_slices {
            mean[s] += u[u_off + s];
        }
    }

    // 3. Center columns: U_bar = U - mean(U).
    for m in &mut mean {
        *m *= inv_nv;
    }
    for r in 0..nv {
        let u_off = r * num_slices;
        for s in 0..num_slices {
            u[u_off + s] -= mean[s];
        }
    }

    // 4 & 5. Empirical covariance Sigma_U = (1/(nv-1)) U_bar^T U_bar, target G = D_hat^T D_hat,
    //        and E = Sigma_U - G.
    let mut e_mat = vec![0.0f64; num_slices * num_slices];
    for r in 0..nv {
        let row = &u[r * num_slices..(r + 1) * num_slices];
        for a in 0..num_slices {
            let ua = row[a];
            let e_row = &mut e_mat[a * num_slices..(a + 1) * num_slices];
            for b in 0..num_slices {
                e_row[b] += ua * row[b];
            }
        }
    }

    let mut frob_sq = 0.0f64;
    for a in 0..num_slices {
        for b in a..num_slices {
            let mut gram = 0.0f64;
            for j in 0..dim {
                gram += d_hat[j * num_slices + a] * d_hat[j * num_slices + b];
            }
            let diff = e_mat[a * num_slices + b] * inv_nm1 - gram;
            e_mat[a * num_slices + b] = diff;
            e_mat[b * num_slices + a] = diff;
            if a == b {
                frob_sq += diff * diff;
            } else {
                frob_sq += 2.0 * diff * diff;
            }
        }
    }

    let loss = frob_sq * inv_s;

    // 6. Analytical gradient: dL/dZ_valid = (4 * sqrt(dim) / (S * (nv - 1))) * (U_bar @ E) @ D_hat^T.
    let grad_coeff = 4.0 * scale * inv_s * inv_nm1;
    let mut d_u = vec![0.0f64; num_slices];
    let mut d_z = vec![0.0f32; z.len()];
    for (r, &orig_r) in valid_indices.iter().enumerate() {
        let u_row = &u[r * num_slices..(r + 1) * num_slices];
        for a in 0..num_slices {
            let e_row = &e_mat[a * num_slices..(a + 1) * num_slices];
            let mut acc = 0.0f64;
            for b in 0..num_slices {
                acc += u_row[b] * e_row[b];
            }
            d_u[a] = acc * grad_coeff;
        }
        let dst_off = orig_r * dim;
        for j in 0..dim {
            let d_row = &d_hat[j * num_slices..(j + 1) * num_slices];
            let mut acc = 0.0f64;
            for s in 0..num_slices {
                acc += d_u[s] * d_row[s];
            }
            d_z[dst_off + j] = acc as f32;
        }
    }

    (loss as f32, d_z)
}
