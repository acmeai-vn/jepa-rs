use jepa_rs::ChaCha20Rng;
use jepa_rs::backend::Tensor;
use jepa_rs::losses::cross_entropy::chunked_cross_entropy_fwd_bwd;
use jepa_rs::losses::infonce::{adaptive_avg_pool1d_varlen_fwd, infonce_fwd_bwd};
use jepa_rs::losses::sigreg::sigreg_fwd_bwd;
use jepa_rs::losses::sst::{cosine_sst_fwd_bwd, latent_anchor_fwd_bwd};
use jepa_rs::losses::vicreg::vicreg_unif_fwd_bwd;
use jepa_rs::optim::adamw::{AdamWState, ParamGroupMeta, adamw_step, clip_grad_norm};
use jepa_rs::optim::ema::ema_update_backbone;
use jepa_rs::optim::schedule::{
    cosine_ema_momentum, cosine_lr_multiplier, warm_resume_lr_multiplier,
};

const FD_EPS: f32 = 1e-3;
const FD_TOL: f32 = 1e-3;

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
    let _ = max_err;
}

#[test]
fn test_cosine_sst_and_latent_anchor_gradcheck() {
    let mut rng = ChaCha20Rng::new(101);
    let shape = vec![2, 3, 5];
    let n = 30;
    let pred_data: Vec<f32> = (0..n).map(|_| rng.next_normal_f32() * 0.7).collect();
    let tgt_data: Vec<f32> = (0..n).map(|_| rng.next_normal_f32() * 0.7).collect();
    let pred = Tensor::from_vec(shape.clone(), pred_data.clone()).unwrap();
    let tgt = Tensor::from_vec(shape.clone(), tgt_data.clone()).unwrap();

    // Unmasked SST
    let (loss, mean_cos, d_pred) = cosine_sst_fwd_bwd(&pred, &tgt, None, 4.0);
    assert!(loss.is_finite() && mean_cos.is_finite());
    assert!((loss - 4.0 * (1.0 - mean_cos)).abs() < 1e-6);
    let mut x = pred_data.clone();
    check_fd(
        "cosine_sst_unmasked",
        &mut x,
        d_pred.as_slice(),
        FD_EPS,
        FD_TOL,
        |buf| {
            let p = Tensor::from_vec(shape.clone(), buf.to_vec()).unwrap();
            cosine_sst_fwd_bwd(&p, &tgt, None, 4.0).0
        },
    );

    // Masked SST
    let mask = [true, false, true, false, true, true];
    let (mloss, mcos, md_pred) = cosine_sst_fwd_bwd(&pred, &tgt, Some(&mask), 3.5);
    assert!(mloss.is_finite() && mcos.is_finite());
    assert!((mloss - 3.5 * (1.0 - mcos)).abs() < 1e-6);
    let mut mx = pred_data.clone();
    check_fd(
        "cosine_sst_masked",
        &mut mx,
        md_pred.as_slice(),
        FD_EPS,
        FD_TOL,
        |buf| {
            let p = Tensor::from_vec(shape.clone(), buf.to_vec()).unwrap();
            cosine_sst_fwd_bwd(&p, &tgt, Some(&mask), 3.5).0
        },
    );

    // Latent anchor (k = 1.0)
    let (aloss, d_lat) = latent_anchor_fwd_bwd(&pred, &tgt);
    assert!((aloss - (1.0 - mean_cos)).abs() < 1e-6);
    let mut ax = pred_data;
    check_fd(
        "latent_anchor",
        &mut ax,
        d_lat.as_slice(),
        FD_EPS,
        FD_TOL,
        |buf| {
            let p = Tensor::from_vec(shape.clone(), buf.to_vec()).unwrap();
            latent_anchor_fwd_bwd(&p, &tgt).0
        },
    );
}

#[test]
fn test_sigreg_gradcheck_and_mask() {
    let mut rng = ChaCha20Rng::new(202);
    let n_samples = 6;
    let dim = 4;
    let num_slices = 5;
    let z: Vec<f32> = (0..n_samples * dim)
        .map(|_| rng.next_normal_f32() * 0.4)
        .collect();
    // Unnormalized dirs to verify internal column normalization.
    let dirs: Vec<f32> = (0..dim * num_slices)
        .map(|_| rng.next_normal_f32() * 2.3)
        .collect();

    let (loss, grad) = sigreg_fwd_bwd(&z, n_samples, dim, None, &dirs, num_slices, 17, 3.0);
    assert!(loss > 0.0 && loss.is_finite());
    let mut x = z.clone();
    check_fd("sigreg_unmasked", &mut x, &grad, FD_EPS, FD_TOL, |buf| {
        sigreg_fwd_bwd(buf, n_samples, dim, None, &dirs, num_slices, 17, 3.0).0
    });

    let mask = [true, false, true, true, false, true];
    let (mloss, mgrad) =
        sigreg_fwd_bwd(&z, n_samples, dim, Some(&mask), &dirs, num_slices, 17, 3.0);
    assert!(mloss > 0.0 && mloss.is_finite());
    let mut mx = z;
    check_fd("sigreg_masked", &mut mx, &mgrad, FD_EPS, FD_TOL, |buf| {
        sigreg_fwd_bwd(buf, n_samples, dim, Some(&mask), &dirs, num_slices, 17, 3.0).0
    });

    // < 2 valid tokens returns (0.0, zeros).
    let mask_one = [false, false, true, false, false, false];
    let (zloss, zgrad) = sigreg_fwd_bwd(
        &mx,
        n_samples,
        dim,
        Some(&mask_one),
        &dirs,
        num_slices,
        17,
        3.0,
    );
    assert_eq!(zloss, 0.0);
    assert!(zgrad.iter().all(|&g| g == 0.0));
}

#[test]
fn test_vicreg_unif_gradcheck_and_stride_cap() {
    // Construct correlated vectors with std < 1.0 after sqrt(dim) scaling so all 3 terms are active.
    let mut rng = ChaCha20Rng::new(303);
    let n_samples = 16;
    let dim = 3;
    let mut z = Vec::with_capacity(n_samples * dim);
    for i in 0..n_samples {
        let t = ((i as f32) / ((n_samples - 1) as f32)) * 2.0 - 1.0;
        let a = t * 0.75;
        let b = a * 0.95 + rng.next_normal_f32() * 0.04;
        let c = a * 0.90 + rng.next_normal_f32() * 0.06;
        z.extend_from_slice(&[a, b, c]);
    }

    let lv = 0.25;
    let lc = 0.4;
    let lu = 0.3;
    let (loss_var_only, _) = vicreg_unif_fwd_bwd(&z, n_samples, dim, None, lv, 0.0, 0.0);
    let (loss_cov_only, _) = vicreg_unif_fwd_bwd(&z, n_samples, dim, None, 0.0, lc, 0.0);
    let (loss_unif_only, _) = vicreg_unif_fwd_bwd(&z, n_samples, dim, None, 0.0, 0.0, lu);
    assert!(
        loss_var_only > 0.0,
        "expected active var loss, got {loss_var_only}"
    );
    assert!(
        loss_cov_only > 0.0,
        "expected active cov loss, got {loss_cov_only}"
    );
    assert!(
        loss_unif_only > 0.0,
        "expected active unif loss, got {loss_unif_only}"
    );

    let (loss, grad) = vicreg_unif_fwd_bwd(&z, n_samples, dim, None, lv, lc, lu);
    assert!((loss - (loss_var_only + loss_cov_only + loss_unif_only)).abs() < 1e-6);

    let mut x = z.clone();
    check_fd("vicreg_unif_all", &mut x, &grad, FD_EPS, FD_TOL, |buf| {
        vicreg_unif_fwd_bwd(buf, n_samples, dim, None, lv, lc, lu).0
    });

    // Masked VICReg check
    let mut mask = vec![true; n_samples];
    mask[1] = false;
    mask[4] = false;
    mask[9] = false;
    let (mloss, mgrad) = vicreg_unif_fwd_bwd(&z, n_samples, dim, Some(&mask), lv, lc, lu);
    assert!(mloss > 0.0 && mloss.is_finite());
    let mut mx = z;
    check_fd(
        "vicreg_unif_masked",
        &mut mx,
        &mgrad,
        FD_EPS,
        FD_TOL,
        |buf| vicreg_unif_fwd_bwd(buf, n_samples, dim, Some(&mask), lv, lc, lu).0,
    );

    // Stride cap check for n_samples > 512: matches exact 512 strided indices.
    let big_n = 520;
    let big_d = 4;
    let big_z: Vec<f32> = (0..big_n * big_d)
        .map(|_| rng.next_normal_f32() * 0.5)
        .collect();
    let (big_loss, big_grad) = vicreg_unif_fwd_bwd(&big_z, big_n, big_d, None, 0.0, 0.0, 1.0);

    let mut sampled_mask = vec![false; big_n];
    let mut sub_z = Vec::with_capacity(512 * big_d);
    for i in 0..512usize {
        let idx = (i * (big_n - 1)) / 511;
        sampled_mask[idx] = true;
        sub_z.extend_from_slice(&big_z[idx * big_d..(idx + 1) * big_d]);
    }
    let (sub_loss, sub_grad) = vicreg_unif_fwd_bwd(&sub_z, 512, big_d, None, 0.0, 0.0, 1.0);
    assert!(
        (big_loss - sub_loss).abs() < 1e-6,
        "stride cap loss mismatch: big={big_loss}, sub={sub_loss}"
    );
    for i in 0..512usize {
        let idx = (i * (big_n - 1)) / 511;
        for j in 0..big_d {
            assert!(
                (big_grad[idx * big_d + j] - sub_grad[i * big_d + j]).abs() < 1e-6,
                "stride cap grad mismatch at sampled idx {idx}, dim {j}"
            );
        }
    }
    for (idx, is_sampled) in sampled_mask.iter().enumerate() {
        if !is_sampled {
            for j in 0..big_d {
                assert_eq!(big_grad[idx * big_d + j], 0.0);
            }
        }
    }
}

#[test]
fn test_infonce_gradcheck_and_b1_zero() {
    let mut rng = ChaCha20Rng::new(404);
    let b = 4;
    let m = 3;
    let d = 5;
    let p_rollout: Vec<f32> = (0..b * m * d)
        .map(|_| rng.next_normal_f32() * 0.5)
        .collect();
    let z_chunks: Vec<f32> = (0..b * m * d)
        .map(|_| rng.next_normal_f32() * 0.5)
        .collect();
    let temp = 0.07;

    let (loss, grad) = infonce_fwd_bwd(&p_rollout, &z_chunks, b, m, d, temp);
    assert!(loss > 0.0 && loss.is_finite());

    let mut x = p_rollout.clone();
    check_fd("infonce", &mut x, &grad, FD_EPS, FD_TOL, |buf| {
        infonce_fwd_bwd(buf, &z_chunks, b, m, d, temp).0
    });

    // B < 2 returns zero loss and zero grad.
    let (loss1, grad1) = infonce_fwd_bwd(&p_rollout[..m * d], &z_chunks[..m * d], 1, m, d, temp);
    assert_eq!(loss1, 0.0);
    assert!(grad1.iter().all(|&g| g == 0.0));
}

#[test]
fn test_chunked_cross_entropy_gradcheck() {
    let mut rng = ChaCha20Rng::new(505);
    let n_tokens = 5;
    let vocab_size = 7;
    let logits: Vec<f32> = (0..n_tokens * vocab_size)
        .map(|_| rng.next_normal_f32() * 1.2)
        .collect();
    let targets = [2, -100, 6, 0, -100];
    let smoothing = 0.05;

    let (loss_c2, valid_c2, grad_c2) =
        chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab_size, smoothing, 2);
    let (loss_c99, valid_c99, grad_c99) =
        chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab_size, smoothing, 99);
    assert_eq!(valid_c2, 3);
    assert_eq!(valid_c99, 3);
    assert!((loss_c2 - loss_c99).abs() < 1e-7);
    assert_eq!(grad_c2, grad_c99);

    let mut x = logits;
    check_fd(
        "cross_entropy_ls",
        &mut x,
        &grad_c2,
        FD_EPS,
        FD_TOL,
        |buf| chunked_cross_entropy_fwd_bwd(buf, &targets, vocab_size, smoothing, 2).0,
    );

    // Ignored rows must have exact zero grads.
    for &t in &[1usize, 4usize] {
        for v in 0..vocab_size {
            assert_eq!(grad_c2[t * vocab_size + v], 0.0);
        }
    }
}

#[test]
fn test_ce_all_ignored_targets_returns_zero() {
    let vocab_size = 6;
    let logits = vec![
        1.0, -2.0, 3.0, 0.5, -0.5, 2.0, 4.0, 1.0, -3.0, 2.0, 0.0, -1.0,
    ];
    let targets = [-100, -100];
    let (loss, valid_count, grad) =
        chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab_size, 0.05, 4);
    assert_eq!(loss, 0.0);
    assert_eq!(valid_count, 0);
    assert_eq!(grad.len(), logits.len());
    assert!(grad.iter().all(|&g| g == 0.0));
}

#[test]
fn test_ce_extreme_logits_stable() {
    let vocab_size = 4;
    let logits = vec![
        80.0, -80.0, -80.0, -80.0, // correct is +80
        -80.0, 80.0, -80.0, -80.0, // correct is -80
        80.0, 80.0, -80.0, 80.0, // ignored
    ];
    let targets = [0, 0, -100];
    let (loss, valid_count, grad) =
        chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab_size, 0.05, 2);
    assert_eq!(valid_count, 2);
    assert!(
        loss.is_finite() && loss > 0.0,
        "expected finite positive loss, got {loss}"
    );
    assert!(
        grad.iter().all(|g| g.is_finite()),
        "non-finite grad in {grad:?}"
    );
    for v in 0..vocab_size {
        assert_eq!(grad[2 * vocab_size + v], 0.0);
    }
    // Check analytic value:
    // row 0: lse=80, log_p_0=0, mean_log_p=-120 -> loss0 = 0.05 * 120 = 6.0
    // row 1: lse=80, log_p_0=-160, mean_log_p=-120 -> loss1 = 0.95*160 + 0.05*120 = 158.0
    // mean = 82.0
    assert!((loss - 82.0).abs() < 1e-4, "unexpected extreme loss {loss}");
}

#[test]
fn test_sigreg_vicreg_collapsed_vectors_finite() {
    let n_samples = 8;
    let dim = 6;
    let num_slices = 4;
    let z_const = vec![0.42f32; n_samples * dim];
    let dirs = vec![1.0f32; dim * num_slices];

    let (sr_loss, sr_grad) =
        sigreg_fwd_bwd(&z_const, n_samples, dim, None, &dirs, num_slices, 17, 3.0);
    assert!(sr_loss.is_finite() && sr_loss >= 0.0);
    assert!(sr_grad.iter().all(|g| g.is_finite()));

    let (vr_loss, vr_grad) = vicreg_unif_fwd_bwd(&z_const, n_samples, dim, None, 0.05, 0.01, 0.1);
    assert!(vr_loss.is_finite() && vr_loss >= 0.0);
    assert!(vr_grad.iter().all(|g| g.is_finite()));

    // Also test exact all-zero vectors.
    let z_zero = vec![0.0f32; n_samples * dim];
    let (z_sr_loss, z_sr_grad) =
        sigreg_fwd_bwd(&z_zero, n_samples, dim, None, &dirs, num_slices, 17, 3.0);
    assert!(z_sr_loss.is_finite());
    assert!(z_sr_grad.iter().all(|g| g.is_finite()));

    let (z_vr_loss, z_vr_grad) =
        vicreg_unif_fwd_bwd(&z_zero, n_samples, dim, None, 0.05, 0.01, 0.1);
    assert!(z_vr_loss.is_finite());
    assert!(z_vr_grad.iter().all(|g| g.is_finite()));
}

#[test]
fn test_varlen_pool_and_masked_sst_ignore_padding() {
    // Variable-length adaptive avg pooling with explicit bin boundary checks.
    let b = 2;
    let max_len = 5;
    let dim = 3;
    let m_steps = 2;
    let ans_lens = [3usize, 2usize];

    let mut z_ans = vec![0.0f32; b * max_len * dim];
    for bi in 0..b {
        for t in 0..max_len {
            for j in 0..dim {
                z_ans[(bi * max_len + t) * dim + j] = ((bi * 17 + t * 5 + j + 1) as f32) * 0.3;
            }
        }
    }
    let pooled_a = adaptive_avg_pool1d_varlen_fwd(&z_ans, &ans_lens, m_steps, dim);
    assert_eq!(pooled_a.len(), b * m_steps * dim);

    // Mutate padded tokens heavily.
    let mut z_ans_mut = z_ans.clone();
    for bi in 0..b {
        for t in ans_lens[bi]..max_len {
            for j in 0..dim {
                z_ans_mut[(bi * max_len + t) * dim + j] = 9999.0 - (t * 100 + j) as f32;
            }
        }
    }
    let pooled_b = adaptive_avg_pool1d_varlen_fwd(&z_ans_mut, &ans_lens, m_steps, dim);
    for (a, b_val) in pooled_a.iter().zip(pooled_b.iter()) {
        assert_eq!((a - b_val).abs(), 0.0, "padding leaked into varlen pool");
    }

    // Verify exact bin boundaries for L=3, M=2: k=0 -> [0, 2), k=1 -> [1, 3).
    let expected_b0_k0: Vec<f32> = (0..dim)
        .map(|j| 0.5 * (z_ans[j] + z_ans[dim + j]))
        .collect();
    let norm0 = (expected_b0_k0.iter().map(|v| v * v).sum::<f32>()).sqrt();
    for j in 0..dim {
        assert!((pooled_a[j] - expected_b0_k0[j] / norm0).abs() < 1e-6);
    }
    let expected_b0_k1: Vec<f32> = (0..dim)
        .map(|j| 0.5 * (z_ans[dim + j] + z_ans[2 * dim + j]))
        .collect();
    let norm1 = (expected_b0_k1.iter().map(|v| v * v).sum::<f32>()).sqrt();
    for j in 0..dim {
        assert!((pooled_a[dim + j] - expected_b0_k1[j] / norm1).abs() < 1e-6);
    }

    // Also verify masked SST, SIGReg, and VICReg produce 0.0 difference on padded rows.
    let shape = vec![2, 2, 3];
    let pred_a = Tensor::from_vec(
        shape.clone(),
        vec![
            0.2, 0.3, -0.4, 1.0, 2.0, 3.0, -0.5, 0.6, 0.1, 4.0, -5.0, 6.0,
        ],
    )
    .unwrap();
    let tgt_a = Tensor::from_vec(
        shape.clone(),
        vec![
            0.5, -0.2, 0.7, -1.0, 9.0, 2.0, 0.3, 0.4, -0.8, 7.0, 8.0, -9.0,
        ],
    )
    .unwrap();
    let mut pred_b_data = pred_a.data.clone();
    let mut tgt_b_data = tgt_a.data.clone();
    for row in &[1usize, 3usize] {
        for j in 0..3 {
            pred_b_data[row * 3 + j] = -1234.0 + j as f32;
            tgt_b_data[row * 3 + j] = 5678.0 - j as f32;
        }
    }
    let pred_b = Tensor::from_vec(shape.clone(), pred_b_data).unwrap();
    let tgt_b = Tensor::from_vec(shape, tgt_b_data).unwrap();
    let mask = [true, false, true, false];

    let (l1, c1, g1) = cosine_sst_fwd_bwd(&pred_a, &tgt_a, Some(&mask), 4.0);
    let (l2, c2, g2) = cosine_sst_fwd_bwd(&pred_b, &tgt_b, Some(&mask), 4.0);
    assert_eq!((l1 - l2).abs(), 0.0);
    assert_eq!((c1 - c2).abs(), 0.0);
    assert_eq!(g1.data, g2.data);
    for row in &[1usize, 3usize] {
        for j in 0..3 {
            assert_eq!(g1.data[row * 3 + j], 0.0);
        }
    }

    let dirs = vec![0.3, -0.7, 0.5, 0.1, 0.8, -0.2];
    let (sl1, sg1) = sigreg_fwd_bwd(pred_a.as_slice(), 4, 3, Some(&mask), &dirs, 2, 17, 3.0);
    let (sl2, sg2) = sigreg_fwd_bwd(pred_b.as_slice(), 4, 3, Some(&mask), &dirs, 2, 17, 3.0);
    assert_eq!((sl1 - sl2).abs(), 0.0);
    assert_eq!(sg1, sg2);

    let (vl1, vg1) = vicreg_unif_fwd_bwd(pred_a.as_slice(), 4, 3, Some(&mask), 0.1, 0.2, 0.3);
    let (vl2, vg2) = vicreg_unif_fwd_bwd(pred_b.as_slice(), 4, 3, Some(&mask), 0.1, 0.2, 0.3);
    assert_eq!((vl1 - vl2).abs(), 0.0);
    assert_eq!(vg1, vg2);
}

#[test]
fn test_rewarmup_lr_ramp_and_ema_skips_heads() {
    // Cosine LR schedule checks.
    assert_eq!(cosine_lr_multiplier(0, 100, 10, 0.1), 0.0);
    assert!((cosine_lr_multiplier(5, 100, 10, 0.1) - 0.5).abs() < 1e-6);
    assert!((cosine_lr_multiplier(10, 100, 10, 0.1) - 1.0).abs() < 1e-6);
    assert!((cosine_lr_multiplier(55, 100, 10, 0.1) - 0.55).abs() < 1e-6);
    assert!((cosine_lr_multiplier(100, 100, 10, 0.1) - 0.1).abs() < 1e-6);
    assert!((cosine_lr_multiplier(120, 100, 10, 0.1) - 0.1).abs() < 1e-6);
    assert_eq!(cosine_lr_multiplier(5, 0, 10, 0.1), 1.0);

    // Warm-resume re-warmup ramp checks.
    let start = 40;
    let total = 100;
    let warmup = 10;
    let rewarmup = 20;
    let min_r = 0.1;

    // Before/at start_step and after start_step + rewarmup_steps match cosine_lr_multiplier.
    assert_eq!(
        warm_resume_lr_multiplier(35, start, total, warmup, rewarmup, min_r),
        cosine_lr_multiplier(35, total, warmup, min_r)
    );
    assert_eq!(
        warm_resume_lr_multiplier(start, start, total, warmup, rewarmup, min_r),
        cosine_lr_multiplier(start, total, warmup, min_r)
    );
    // Linear ramp inside (start_step, start_step + rewarmup_steps].
    let s1 = start + 1;
    let expected1 = cosine_lr_multiplier(s1, total, warmup, min_r) * (1.0 / rewarmup as f32);
    assert!(
        (warm_resume_lr_multiplier(s1, start, total, warmup, rewarmup, min_r) - expected1).abs()
            < 1e-6
    );

    let smid = start + rewarmup / 2;
    let expected_mid = cosine_lr_multiplier(smid, total, warmup, min_r) * 0.5;
    assert!(
        (warm_resume_lr_multiplier(smid, start, total, warmup, rewarmup, min_r) - expected_mid)
            .abs()
            < 1e-6
    );

    let send = start + rewarmup;
    let expected_end = cosine_lr_multiplier(send, total, warmup, min_r);
    assert!(
        (warm_resume_lr_multiplier(send, start, total, warmup, rewarmup, min_r) - expected_end)
            .abs()
            < 1e-6
    );
    assert_eq!(
        warm_resume_lr_multiplier(send + 1, start, total, warmup, rewarmup, min_r),
        cosine_lr_multiplier(send + 1, total, warmup, min_r)
    );
    // rewarmup_steps == 0 disables ramp.
    assert_eq!(
        warm_resume_lr_multiplier(s1, start, total, warmup, 0, min_r),
        cosine_lr_multiplier(s1, total, warmup, min_r)
    );

    // Cosine EMA momentum checks.
    assert!((cosine_ema_momentum(1, 101, 0.99, 0.999) - 0.99).abs() < 1e-6);
    assert!((cosine_ema_momentum(51, 101, 0.99, 0.999) - 0.9945).abs() < 1e-6);
    assert!((cosine_ema_momentum(101, 101, 0.99, 0.999) - 0.999).abs() < 1e-6);
    assert!((cosine_ema_momentum(1, 1, 0.99, 0.999) - 0.999).abs() < 1e-6);

    // EMA update skips predictor.* and latent_in_proj.*.
    let o_emb = vec![10.0, 20.0];
    let o_blk = vec![2.0, 4.0];
    let o_pred = vec![99.0, 88.0];
    let o_lat = vec![77.0, 66.0];
    let mut t_emb = vec![0.0, 10.0];
    let mut t_blk = vec![1.0, 1.0];
    let mut t_pred = vec![1.23, 4.56];
    let mut t_lat = vec![7.89, 0.12];

    let online = [
        ("tok_emb.weight", o_emb.as_slice()),
        ("blocks.0.qkv.weight", o_blk.as_slice()),
        ("predictor.weight", o_pred.as_slice()),
        ("latent_in_proj.weight", o_lat.as_slice()),
    ];
    let mut target = [
        ("tok_emb.weight", t_emb.as_mut_slice()),
        ("blocks.0.qkv.weight", t_blk.as_mut_slice()),
        ("predictor.weight", t_pred.as_mut_slice()),
        ("latent_in_proj.weight", t_lat.as_mut_slice()),
    ];
    ema_update_backbone(&online, &mut target, 0.9);
    assert!((t_emb[0] - 1.0).abs() < 1e-6);
    assert!((t_emb[1] - 11.0).abs() < 1e-6);
    assert!((t_blk[0] - 1.1).abs() < 1e-6);
    assert!((t_blk[1] - 1.3).abs() < 1e-6);
    assert_eq!(t_pred, vec![1.23, 4.56]);
    assert_eq!(t_lat, vec![7.89, 0.12]);
}

#[test]
fn test_clip_grad_norm_and_adamw_step() {
    let mut g0 = vec![3.0f32, 4.0];
    let mut g1 = vec![0.0f32];
    let norm = {
        let mut refs: Vec<&mut [f32]> = vec![g0.as_mut_slice(), g1.as_mut_slice()];
        clip_grad_norm(&mut refs, 10.0)
    };
    assert!((norm - 5.0).abs() < 1e-6);
    assert!((g0[0] - 3.0).abs() < 1e-6);
    assert!((g0[1] - 4.0).abs() < 1e-6);

    let norm2 = {
        let mut refs: Vec<&mut [f32]> = vec![g0.as_mut_slice(), g1.as_mut_slice()];
        clip_grad_norm(&mut refs, 2.5)
    };
    assert!((norm2 - 5.0).abs() < 1e-6);
    let expected_coef = 2.5 / (5.0 + 1e-6);
    assert!((g0[0] - 3.0 * expected_coef).abs() < 1e-6);
    assert!((g0[1] - 4.0 * expected_coef).abs() < 1e-6);

    // AdamW 2-step hand check with betas=(0.9, 0.95), eps=1e-8.
    let mut p0 = vec![1.0f32, -2.0];
    let mut p1 = vec![0.5f32];
    let grad0 = vec![0.2f32, -0.4];
    let grad1 = vec![0.1f32];
    let meta = vec![
        ParamGroupMeta {
            lr_scale: 1.0,
            weight_decay: 0.1,
        },
        ParamGroupMeta {
            lr_scale: 0.5,
            weight_decay: 0.0,
        },
    ];
    let mut state = AdamWState::new(&[p0.as_slice(), p1.as_slice()], meta);

    let base_lr = 1e-2f32;
    let lr_mult = 0.8f32;
    let mut ref_p0 = p0.clone();
    let mut ref_p1 = p1.clone();
    let mut ref_m0 = [0.0f64; 2];
    let mut ref_v0 = [0.0f64; 2];
    let mut ref_m1 = [0.0f64; 1];
    let mut ref_v1 = [0.0f64; 1];

    for step in 1..=2 {
        {
            let mut p_refs: Vec<&mut [f32]> = vec![p0.as_mut_slice(), p1.as_mut_slice()];
            let g_refs: Vec<&[f32]> = vec![grad0.as_slice(), grad1.as_slice()];
            adamw_step(&mut p_refs, &g_refs, &mut state, lr_mult, base_lr);
        }
        assert_eq!(state.step, step);
        let bc1 = 1.0 - 0.9f64.powi(step as i32);
        let bc2s = (1.0 - 0.95f64.powi(step as i32)).sqrt();
        let lr0 = base_lr as f64 * lr_mult as f64 * 1.0;
        let lr1 = base_lr as f64 * lr_mult as f64 * 0.5;
        for j in 0..2 {
            let g = grad0[j] as f64;
            ref_m0[j] = 0.9 * ref_m0[j] + 0.1 * g;
            ref_v0[j] = 0.95 * ref_v0[j] + 0.05 * g * g;
            let denom = ref_v0[j].sqrt() / bc2s + 1e-8;
            ref_p0[j] =
                (ref_p0[j] as f64 * (1.0 - lr0 * 0.1) - (lr0 / bc1) * (ref_m0[j] / denom)) as f32;
            assert!((p0[j] - ref_p0[j]).abs() < 1e-7);
        }
        let g = grad1[0] as f64;
        ref_m1[0] = 0.9 * ref_m1[0] + 0.1 * g;
        ref_v1[0] = 0.95 * ref_v1[0] + 0.05 * g * g;
        let denom = ref_v1[0].sqrt() / bc2s + 1e-8;
        ref_p1[0] = (ref_p1[0] as f64 - (lr1 / bc1) * (ref_m1[0] / denom)) as f32;
        assert!((p1[0] - ref_p1[0]).abs() < 1e-7);
    }
}
