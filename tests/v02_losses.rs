use jepa_rs::backend::{Backend, CpuBackend};
use jepa_rs::config::{ExperimentConfig, ModelConfig, RegMode, TrainConfig};
use jepa_rs::losses::polarreg::{
    POLAR_MAX_SAMPLES, chi_norm_quantiles, even_indices_capped, normal_icdf, polarreg_dir_fwd_bwd,
    polarreg_fwd_bwd, polarreg_radial_fwd_bwd, sphere_dot_quantiles,
};
use jepa_rs::losses::weak_sigreg::weak_sigreg_fwd_bwd;
use jepa_rs::model::JEPAReasoner;
use jepa_rs::rng::ChaCha20Rng;
use jepa_rs::train::phase2::{
    answer_align_step_with_dirs, parallel_sst_step_with_dirs, rollout_sst_step_with_dirs,
};

fn check_fd(
    name: &str,
    x: &mut [f32],
    analytic: &[f32],
    eps: f32,
    tol: f32,
    mut loss_fn: impl FnMut(&[f32]) -> f32,
) {
    assert_eq!(x.len(), analytic.len(), "{name}: grad len mismatch");
    let mut max_err = 0.0f32;
    for i in 0..x.len() {
        let orig = x[i];
        x[i] = orig + eps;
        let lp = loss_fn(x);
        x[i] = orig - eps;
        let lm = loss_fn(x);
        x[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = analytic[i];
        assert!(
            num.is_finite() && ana.is_finite(),
            "{name}[{i}]: non-finite num={num}, ana={ana}"
        );
        let err = (num - ana).abs();
        if err > max_err {
            max_err = err;
        }
        assert!(
            err < tol,
            "{name}[{i}]: fd mismatch num={num:.6}, ana={ana:.6}, err={err:.6} >= {tol}"
        );
    }
    assert!(max_err < tol, "{name}: max_err={max_err}");
}

fn tiny_config(reg_mode: RegMode) -> ExperimentConfig {
    ExperimentConfig {
        name: "v02_losses_test".to_string(),
        tier: "unit".to_string(),
        model: ModelConfig {
            vocab_size: 32,
            ctx_len: 16,
            d_model: 8,
            n_heads: 2,
            d_ff: 16,
            n_layers: 2,
            mono_layers: 1,
            dual_enc_layers: 1,
            dual_dec_layers: 1,
            latent_steps: 4,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        },
        train: TrainConfig {
            reg_mode,
            use_sigreg: true,
            lambda_sigreg: 0.2,
            sigreg_num_slices: 12,
            use_vicreg_reg: false,
            batch_size: 2,
            lr: 1e-3,
            seed: 42,
            ..TrainConfig::default()
        },
        data: None,
    }
}

#[test]
fn test_weak_sigreg_finite_diff_and_collapsed_penalized() {
    let mut rng = ChaCha20Rng::new(202601);
    let n_samples = 10;
    let dim = 4;
    let num_slices = 6;

    let z: Vec<f32> = (0..n_samples * dim)
        .map(|_| rng.next_normal_f32() * 0.45)
        .collect();
    // Unnormalized random directions to verify column normalization.
    let dirs: Vec<f32> = (0..dim * num_slices)
        .map(|_| rng.next_normal_f32() * 1.9)
        .collect();
    let mask = [
        true, false, true, true, false, true, true, true, false, true,
    ];

    let (loss, grad) = weak_sigreg_fwd_bwd(&z, n_samples, dim, Some(&mask), &dirs, num_slices);
    assert!(loss.is_finite() && loss > 0.0, "unexpected loss={loss}");
    for (r, &valid) in mask.iter().enumerate() {
        if !valid {
            for j in 0..dim {
                assert_eq!(grad[r * dim + j], 0.0, "masked row {r} dim {j} leaked grad");
            }
        }
    }

    let mut x = z.clone();
    check_fd("weak_sigreg_masked", &mut x, &grad, 1e-3, 5e-3, |buf| {
        weak_sigreg_fwd_bwd(buf, n_samples, dim, Some(&mask), &dirs, num_slices).0
    });

    // Collapsed identical unit-norm vectors should have higher loss than isotropic random vectors.
    let iso_n = 128;
    let iso_d = 8;
    let iso_s = 16;
    let iso_dirs: Vec<f32> = (0..iso_d * iso_s).map(|_| rng.next_normal_f32()).collect();
    let mut iso_z = vec![0.0f32; iso_n * iso_d];
    for r in 0..iso_n {
        let mut sq = 0.0f64;
        for j in 0..iso_d {
            let v = rng.next_normal_f32();
            iso_z[r * iso_d + j] = v;
            sq += (v as f64) * (v as f64);
        }
        let inv = (1.0 / sq.sqrt()) as f32;
        for j in 0..iso_d {
            iso_z[r * iso_d + j] *= inv;
        }
    }
    let val = (1.0 / (iso_d as f64).sqrt()) as f32;
    let collapsed_z = vec![val; iso_n * iso_d];

    let (iso_loss, _) = weak_sigreg_fwd_bwd(&iso_z, iso_n, iso_d, None, &iso_dirs, iso_s);
    let (col_loss, _) = weak_sigreg_fwd_bwd(&collapsed_z, iso_n, iso_d, None, &iso_dirs, iso_s);
    assert!(
        col_loss > iso_loss,
        "expected collapsed loss ({col_loss}) > isotropic loss ({iso_loss})"
    );

    // nv < 2 returns (0.0, zeros).
    let mask_one = [
        false, true, false, false, false, false, false, false, false, false,
    ];
    let (l1, g1) = weak_sigreg_fwd_bwd(&z, n_samples, dim, Some(&mask_one), &dirs, num_slices);
    assert_eq!(l1, 0.0);
    assert!(g1.iter().all(|&g| g == 0.0));

    let mask_none = [false; 10];
    let (l0, g0) = weak_sigreg_fwd_bwd(&z, n_samples, dim, Some(&mask_none), &dirs, num_slices);
    assert_eq!(l0, 0.0);
    assert!(g0.iter().all(|&g| g == 0.0));
}

#[test]
fn test_weak_sigreg_oversampled_slices_isotropic_zero() {
    let mut rng = ChaCha20Rng::new(202602);
    let n = 32usize;
    let d = 16usize;
    let num_slices = 64usize; // S > D

    // Build columns q_0..q_{d-1} in R^n with zero mean and orthonormal inner products.
    let mut cols = vec![vec![0.0f64; n]; d];
    for c in 0..d {
        let mut v: Vec<f64> = (0..n).map(|_| rng.next_normal_f32() as f64).collect();
        let mean = v.iter().sum::<f64>() / (n as f64);
        for x in &mut v {
            *x -= mean;
        }
        // Modified Gram-Schmidt twice for numerical orthogonality.
        for _ in 0..2 {
            for prev in &cols[..c] {
                let dot: f64 = v.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for (a, b) in v.iter_mut().zip(prev.iter()) {
                    *a -= dot * b;
                }
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        cols[c] = v;
    }

    // Scale columns by sqrt(n - 1) so (1/(n-1)) X_c^T X_c == I_d, then pass z = X / sqrt(d)
    // because weak_sigreg rescales z by sqrt(d).
    let scale = ((n - 1) as f64).sqrt() / (d as f64).sqrt();
    let mut z = vec![0.0f32; n * d];
    for r in 0..n {
        for c in 0..d {
            z[r * d + c] = (cols[c][r] * scale) as f32;
        }
    }

    let dirs: Vec<f32> = (0..d * num_slices).map(|_| rng.next_normal_f32()).collect();
    let (loss, grad) = weak_sigreg_fwd_bwd(&z, n, d, None, &dirs, num_slices);
    let max_grad = grad.iter().map(|g| g.abs()).fold(0.0f32, f32::max);
    assert!(
        loss < 1e-5,
        "expected near-zero loss for exact isotropic data with S>D, got {loss}"
    );
    assert!(
        max_grad < 1e-5,
        "expected near-zero grad for exact isotropic data with S>D, got {max_grad}"
    );
}

#[test]
fn test_polarreg_quantiles_accuracy() {
    assert!(
        normal_icdf(0.5).abs() < 1e-12,
        "normal_icdf(0.5) = {}",
        normal_icdf(0.5)
    );
    assert!(
        (normal_icdf(0.975) - 1.959963984540054).abs() < 1e-6,
        "normal_icdf(0.975) = {}",
        normal_icdf(0.975)
    );
    assert!(
        (normal_icdf(0.025) + 1.959963984540054).abs() < 1e-6,
        "normal_icdf(0.025) = {}",
        normal_icdf(0.025)
    );
    assert!(
        (normal_icdf(0.01) + normal_icdf(0.99)).abs() < 1e-9,
        "tail symmetry violated"
    );

    // Symmetry and monotonicity of sphere_dot_quantiles for d = 2, 3, 16, 64.
    let k = 65usize;
    for &d in &[2usize, 3, 16, 64] {
        let q = sphere_dot_quantiles(k, d);
        assert_eq!(q.len(), k);
        for r in 0..k {
            assert!(
                q[r].is_finite() && q[r] > -1.0 && q[r] < 1.0,
                "d={d} r={r} out of range: {}",
                q[r]
            );
            assert!(
                (q[r] + q[k - 1 - r]).abs() < 1e-6,
                "d={d} symmetry violated at r={r}: {} vs {}",
                q[r],
                q[k - 1 - r]
            );
            if r + 1 < k {
                assert!(
                    q[r] < q[r + 1],
                    "d={d} monotonicity violated at r={r}: {} >= {}",
                    q[r],
                    q[r + 1]
                );
            }
        }
    }

    // chi_norm_quantiles median near 1.0 for d = 64.
    let cq = chi_norm_quantiles(101, 64);
    assert_eq!(cq.len(), 101);
    assert!(
        (cq[50] - 1.0).abs() < 0.02,
        "chi_norm median for d=64 expected ~1.0, got {}",
        cq[50]
    );
    for w in cq.windows(2) {
        assert!(w[0] < w[1], "chi_norm_quantiles not strictly increasing");
    }

    // even_indices_capped invariants.
    assert_eq!(POLAR_MAX_SAMPLES, 512);
    assert_eq!(even_indices_capped(5, 512), vec![0, 1, 2, 3, 4]);
    let cap = even_indices_capped(1000, POLAR_MAX_SAMPLES);
    assert_eq!(cap.len(), POLAR_MAX_SAMPLES);
    assert_eq!(cap[0], 0);
    assert_eq!(cap[POLAR_MAX_SAMPLES - 1], 999);
}

#[test]
fn test_polarreg_dir_radial_and_standalone_finite_diff() {
    let mut rng = ChaCha20Rng::new(202603);
    let n_samples = 9;
    let dim = 5;

    // Distinct well-spaced rows to avoid tie-breaking flips at eps=1e-3.
    let z: Vec<f32> = (0..n_samples * dim)
        .map(|_| rng.next_normal_f32() * 0.9)
        .collect();
    let mask = [true, false, true, true, true, false, true, true, true];

    // Directional marginal
    let (dl, dg) = polarreg_dir_fwd_bwd(&z, n_samples, dim, Some(&mask));
    assert!(dl.is_finite() && dl >= 0.0);
    for (r, &valid) in mask.iter().enumerate() {
        if !valid {
            for j in 0..dim {
                assert_eq!(dg[r * dim + j], 0.0);
            }
        }
    }
    let mut zx = z.clone();
    check_fd("polarreg_dir_masked", &mut zx, &dg, 1e-3, 5e-3, |buf| {
        polarreg_dir_fwd_bwd(buf, n_samples, dim, Some(&mask)).0
    });

    // Radial marginal (distinct norms)
    let norms: Vec<f32> = vec![0.4, 99.0, 0.75, 1.12, 1.48, 0.01, 0.92, 1.33, 1.79];
    let (rl, rg) = polarreg_radial_fwd_bwd(&norms, n_samples, dim, Some(&mask));
    assert!(rl.is_finite() && rl >= 0.0);
    for (r, &valid) in mask.iter().enumerate() {
        if !valid {
            assert_eq!(rg[r], 0.0);
        }
    }
    let mut nx = norms.clone();
    check_fd("polarreg_radial_masked", &mut nx, &rg, 1e-3, 5e-3, |buf| {
        polarreg_radial_fwd_bwd(buf, n_samples, dim, Some(&mask)).0
    });

    // Standalone combined polarreg_fwd_bwd
    let radial_w = 0.6f32;
    let (fl, fg) = polarreg_fwd_bwd(&z, n_samples, dim, Some(&mask), radial_w);
    assert!(fl.is_finite() && fl >= 0.0);
    let mut fx = z.clone();
    check_fd(
        "polarreg_standalone_masked",
        &mut fx,
        &fg,
        1e-3,
        5e-3,
        |buf| polarreg_fwd_bwd(buf, n_samples, dim, Some(&mask), radial_w).0,
    );

    // nv < 2 returns (0.0, zeros) for all three functions.
    let mask_one = [false, false, true, false, false, false, false, false, false];
    let (dl1, dg1) = polarreg_dir_fwd_bwd(&z, n_samples, dim, Some(&mask_one));
    assert_eq!(dl1, 0.0);
    assert!(dg1.iter().all(|&g| g == 0.0));

    let (rl1, rg1) = polarreg_radial_fwd_bwd(&norms, n_samples, dim, Some(&mask_one));
    assert_eq!(rl1, 0.0);
    assert!(rg1.iter().all(|&g| g == 0.0));

    let (fl1, fg1) = polarreg_fwd_bwd(&z, n_samples, dim, Some(&mask_one), radial_w);
    assert_eq!(fl1, 0.0);
    assert!(fg1.iter().all(|&g| g == 0.0));
}

#[test]
fn test_polarreg_predictor_radial_orthogonal_to_sst_and_zero_norm() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(202604);
    let rows = 4usize;
    let d = 8usize;
    let eps = 1e-6f32;

    let mut sum_zh: Vec<f32> = (0..rows * d).map(|_| rng.next_normal_f32() * 0.8).collect();
    // Make row 2 exact zero vector to verify zero-norm safety.
    for j in 0..d {
        sum_zh[2 * d + j] = 0.0;
    }

    let mut out = vec![0.0f32; rows * d];
    let mut l2_norm = vec![0.0f32; rows];
    backend
        .l2_norm_fwd(&sum_zh, rows, d, eps, &mut out, &mut l2_norm)
        .unwrap();
    assert_eq!(l2_norm[2], 0.0);

    let d_out: Vec<f32> = (0..rows * d).map(|_| rng.next_normal_f32()).collect();
    let mut d_sum_sst = vec![0.0f32; rows * d];
    backend
        .l2_norm_bwd(&d_out, &sum_zh, &l2_norm, rows, d, eps, &mut d_sum_sst)
        .unwrap();

    let d_rho = vec![0.35f32, -0.42, 0.99, 0.18];
    let mut d_sum_rad = vec![0.0f32; rows * d];
    for r in 0..rows {
        let r_norm = l2_norm[r];
        if r_norm > 0.0 {
            for j in 0..d {
                d_sum_rad[r * d + j] = d_rho[r] * sum_zh[r * d + j] / r_norm;
            }
        }
    }

    // Zero-norm row has exact finite 0.0 radial gradient.
    for j in 0..d {
        assert_eq!(d_sum_rad[2 * d + j], 0.0);
        assert!(d_sum_rad[2 * d + j].is_finite());
    }

    // Check orthogonality per non-zero row.
    for r in [0usize, 1, 3] {
        let dot: f64 = (0..d)
            .map(|j| (d_sum_sst[r * d + j] as f64) * (d_sum_rad[r * d + j] as f64))
            .sum();
        assert!(
            dot.abs() < 1e-6,
            "row {r}: |dot(d_sum_zh_sst, d_sum_zh_rad)| = {} >= 1e-6",
            dot.abs()
        );
    }

    // Verify JEPAReasoner::predict_next_latent_bwd_with_radial integrates the hook cleanly.
    let cfg = tiny_config(RegMode::PolarReg);
    let mut model = JEPAReasoner::new_phase2_sst(&cfg.model, &mut rng).unwrap();
    let z_in: Vec<f32> = (0..rows * d).map(|_| rng.next_normal_f32()).collect();
    let (_pred, cache) = model
        .predict_next_latent_with_cache(&backend, &z_in, rows, None, true, None)
        .unwrap();
    assert_eq!(cache.l2_norm().len(), rows);
    assert!(cache.l2_norm().iter().all(|&v| v.is_finite() && v >= 0.0));

    // None matches legacy predict_next_latent_bwd bit-for-bit.
    model.zero_grad();
    let dz_old = model
        .predict_next_latent_bwd(&backend, &d_out, &cache, None)
        .unwrap();
    let g_old: Vec<f32> = model
        .named_grads()
        .into_iter()
        .flat_map(|(_, g)| g.iter().copied())
        .collect();

    model.zero_grad();
    let dz_new = model
        .predict_next_latent_bwd_with_radial(&backend, &d_out, &cache, None, None)
        .unwrap();
    let g_new: Vec<f32> = model
        .named_grads()
        .into_iter()
        .flat_map(|(_, g)| g.iter().copied())
        .collect();
    assert_eq!(dz_old, dz_new);
    assert_eq!(g_old, g_new);

    // Some(d_rho) changes gradients finitely.
    model.zero_grad();
    let dz_rad = model
        .predict_next_latent_bwd_with_radial(&backend, &d_out, &cache, None, Some(&d_rho))
        .unwrap();
    assert!(dz_rad.iter().all(|g| g.is_finite()));
    let max_diff = dz_rad
        .iter()
        .zip(dz_old.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff > 1e-6, "radial hook had no effect on dz");
}

#[test]
fn test_phase2_cpu_runs_with_weak_sigreg_and_polarreg() {
    let backend = CpuBackend;
    for &reg_mode in &[RegMode::WeakSigreg, RegMode::PolarReg] {
        let cfg = tiny_config(reg_mode);
        let mut init_rng = ChaCha20Rng::new(909);
        let mut online = JEPAReasoner::new_phase2_sst(&cfg.model, &mut init_rng).unwrap();
        let target = JEPAReasoner::new_phase2_sst(&cfg.model, &mut init_rng).unwrap();

        let b = 2usize;
        let t_max = 8usize;
        let vlens = [8usize, 6];
        let ids: Vec<u32> = (0..b * t_max)
            .map(|i| ((i * 7 + 3) % cfg.model.vocab_size) as u32)
            .collect();
        let mut rng = ChaCha20Rng::new(777);

        // 1. parallel_sst_step_with_dirs
        online.zero_grad();
        let pm = parallel_sst_step_with_dirs(
            &cfg,
            &mut online,
            &target,
            &backend,
            &ids,
            b,
            t_max,
            &vlens,
            1.0,
            &mut rng,
            None,
            None,
        )
        .unwrap();
        assert!(
            pm.sigreg.is_finite() && pm.sigreg > 0.0,
            "{reg_mode:?} parallel sigreg={}",
            pm.sigreg
        );
        for (name, g) in online.named_grads() {
            assert!(
                g.iter().all(|v| v.is_finite()),
                "{reg_mode:?} parallel non-finite grad in {name}"
            );
        }

        // 2. rollout_sst_step_with_dirs
        online.zero_grad();
        let t0s = [4usize, 3];
        let rks = [3usize, 2];
        let rm = rollout_sst_step_with_dirs(
            &cfg,
            &mut online,
            &target,
            &backend,
            &ids,
            b,
            t_max,
            &vlens,
            &t0s,
            &rks,
            1.0,
            &mut rng,
            None,
            None,
        )
        .unwrap();
        assert!(
            rm.sigreg.is_finite() && rm.sigreg > 0.0,
            "{reg_mode:?} rollout sigreg={}",
            rm.sigreg
        );
        for (name, g) in online.named_grads() {
            assert!(
                g.iter().all(|v| v.is_finite()),
                "{reg_mode:?} rollout non-finite grad in {name}"
            );
        }

        // 3. answer_align_step_with_dirs
        online.zero_grad();
        let p_max = 5usize;
        let a_max = 6usize;
        let p_lens = [5usize, 4];
        let a_lens = [6usize, 5];
        let p_ids: Vec<u32> = (0..b * p_max)
            .map(|i| ((i * 5 + 1) % cfg.model.vocab_size) as u32)
            .collect();
        let a_ids: Vec<u32> = (0..b * a_max)
            .map(|i| ((i * 11 + 2) % cfg.model.vocab_size) as u32)
            .collect();
        let am = answer_align_step_with_dirs(
            &cfg,
            &mut online,
            &target,
            &backend,
            &p_ids,
            b,
            p_max,
            &p_lens,
            &a_ids,
            a_max,
            &a_lens,
            1.0,
            &mut rng,
            None,
            None,
        )
        .unwrap();
        assert!(
            am.sigreg.is_finite() && am.sigreg > 0.0,
            "{reg_mode:?} answer_align sigreg={}",
            am.sigreg
        );
        for (name, g) in online.named_grads() {
            assert!(
                g.iter().all(|v| v.is_finite()),
                "{reg_mode:?} answer_align non-finite grad in {name}"
            );
        }
    }
}
