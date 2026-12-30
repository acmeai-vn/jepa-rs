use jepa_rs::ChaCha20Rng;
use jepa_rs::backend::{Backend, CpuBackend, Tensor, build_rope_tables};

const FD_EPS: f32 = 1e-3;
const FD_TOL: f64 = 1e-3;

fn rand_vec(rng: &mut ChaCha20Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_normal_f32() * scale).collect()
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x as f64 * y as f64)
        .sum()
}

fn assert_close(label: &str, analytic: &[f32], numeric: &[f64], tol: f64) {
    assert_eq!(
        analytic.len(),
        numeric.len(),
        "{label}: len mismatch {} vs {}",
        analytic.len(),
        numeric.len()
    );
    let mut max_diff = 0.0f64;
    let mut max_idx = 0usize;
    for (i, (&a, &n)) in analytic.iter().zip(numeric.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{i}] analytic not finite: {a}");
        assert!(n.is_finite(), "{label}[{i}] numeric not finite: {n}");
        let d = (a as f64 - n).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    assert!(
        max_diff < tol,
        "{label}: max_abs_diff={max_diff:.6e} at idx={max_idx} (analytic={}, numeric={}) >= tol={tol:.6e}",
        analytic[max_idx],
        numeric[max_idx]
    );
}

fn finite_diff<F>(x: &mut [f32], eps: f32, mut f: F) -> Vec<f64>
where
    F: FnMut(&[f32]) -> f64,
{
    let mut grad = vec![0.0f64; x.len()];
    for i in 0..x.len() {
        let orig = x[i];
        x[i] = orig + eps;
        let lp = f(x);
        x[i] = orig - eps;
        let lm = f(x);
        x[i] = orig;
        grad[i] = (lp - lm) / (2.0 * eps as f64);
    }
    grad
}

#[test]
fn test_tensor_helpers_and_shape_errors() {
    let t = Tensor::zeros(vec![2, 3, 4]).unwrap();
    assert_eq!(t.numel(), 24);
    assert_eq!(t.shape(), &[2, 3, 4]);
    assert!(t.as_slice().iter().all(|&v| v == 0.0));

    let data: Vec<f32> = (0..6).map(|i| i as f32).collect();
    let t2 = Tensor::from_vec(vec![2, 3], data.clone()).unwrap();
    let r = t2.reshape(vec![3, 2]).unwrap();
    assert_eq!(r.shape(), &[3, 2]);
    assert_eq!(r.as_slice(), data.as_slice());

    assert!(Tensor::from_vec(vec![2, 4], data).is_err());
    assert!(t2.reshape(vec![2, 4]).is_err());
    assert!(Tensor::zeros(vec![usize::MAX, 2]).is_err());
}

#[test]
fn test_gemm_fwd_and_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(101);
    let (m, n, k) = (3usize, 4usize, 5usize);

    for &(trans_a, trans_b) in &[(false, false), (true, false), (false, true), (true, true)] {
        let mut a = rand_vec(&mut rng, m * k, 0.5);
        let mut b = rand_vec(&mut rng, k * n, 0.5);
        let mut c = vec![0.0f32; m * n];
        let u = rand_vec(&mut rng, m * n, 0.5);

        backend
            .gemm_fwd(&a, &b, &mut c, m, n, k, trans_a, trans_b)
            .unwrap();

        // Check reference matrix product
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    let av = if trans_a { a[p * m + i] } else { a[i * k + p] };
                    let bv = if trans_b { b[j * k + p] } else { b[p * n + j] };
                    acc += av as f64 * bv as f64;
                }
                assert!((c[i * n + j] as f64 - acc).abs() < 1e-5);
            }
        }

        // Derive dA and dB in the original layout of a and b using gemm_fwd
        let mut da = vec![0.0f32; m * k];
        let mut db = vec![0.0f32; k * n];
        if !trans_a {
            // d_opA [m, k] = dC [m, n] * opB^T [n, k]
            backend
                .gemm_fwd(&u, &b, &mut da, m, k, n, false, !trans_b)
                .unwrap();
        } else {
            // dA [k, m] = opB [k, n] * dC^T [n, m]
            backend
                .gemm_fwd(&b, &u, &mut da, k, m, n, trans_b, true)
                .unwrap();
        }
        if !trans_b {
            // dB [k, n] = opA^T [k, m] * dC [m, n]
            backend
                .gemm_fwd(&a, &u, &mut db, k, n, m, !trans_a, false)
                .unwrap();
        } else {
            // dB [n, k] = dC^T [n, m] * opA [m, k]
            backend
                .gemm_fwd(&u, &a, &mut db, n, k, m, true, trans_a)
                .unwrap();
        }

        let num_a = finite_diff(&mut a, FD_EPS, |a_try| {
            let mut out = vec![0.0f32; m * n];
            backend
                .gemm_fwd(a_try, &b, &mut out, m, n, k, trans_a, trans_b)
                .unwrap();
            dot_f64(&out, &u)
        });
        let num_b = finite_diff(&mut b, FD_EPS, |b_try| {
            let mut out = vec![0.0f32; m * n];
            backend
                .gemm_fwd(&a, b_try, &mut out, m, n, k, trans_a, trans_b)
                .unwrap();
            dot_f64(&out, &u)
        });
        let label = format!("gemm(ta={trans_a},tb={trans_b})");
        assert_close(&format!("{label}.dA"), &da, &num_a, FD_TOL);
        assert_close(&format!("{label}.dB"), &db, &num_b, FD_TOL);
    }
}

#[test]
fn test_embedding_fwd_and_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(102);
    let (vocab, dim) = (7usize, 5usize);
    let ids = [2u32, 0, 2, 6, 2, 3]; // repeated id=2 tests scatter-add
    let mut w = rand_vec(&mut rng, vocab * dim, 0.5);
    let mut out = vec![0.0f32; ids.len() * dim];
    let u = rand_vec(&mut rng, ids.len() * dim, 0.5);

    backend.embedding_fwd(&w, &ids, dim, &mut out).unwrap();
    let mut d_w = vec![0.0f32; vocab * dim];
    // Pre-seed to verify scatter-add accumulates rather than overwrites
    let seed_grad = rand_vec(&mut rng, vocab * dim, 0.1);
    d_w.copy_from_slice(&seed_grad);
    backend.embedding_bwd(&u, &ids, dim, &mut d_w).unwrap();
    let d_w_only: Vec<f32> = d_w
        .iter()
        .zip(seed_grad.iter())
        .map(|(a, b)| a - b)
        .collect();

    let num_w = finite_diff(&mut w, FD_EPS, |w_try| {
        let mut o = vec![0.0f32; ids.len() * dim];
        backend.embedding_fwd(w_try, &ids, dim, &mut o).unwrap();
        dot_f64(&o, &u)
    });
    assert_close("embedding.dW", &d_w_only, &num_w, FD_TOL);

    let mut bad_out = vec![0.0f32; dim];
    assert!(
        backend
            .embedding_fwd(&w, &[vocab as u32], dim, &mut bad_out)
            .is_err()
    );
}

#[test]
fn test_rmsnorm_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(103);
    let (rows, dim, eps) = (3usize, 6usize, 1e-5f32);
    let mut x = rand_vec(&mut rng, rows * dim, 0.8);
    let mut w = rand_vec(&mut rng, dim, 0.8);
    let u = rand_vec(&mut rng, rows * dim, 0.5);

    let mut out = vec![0.0f32; rows * dim];
    let mut inv_rms = vec![0.0f32; rows];
    backend
        .rmsnorm_fwd(&x, &w, rows, dim, eps, &mut out, &mut inv_rms)
        .unwrap();

    let mut d_x = vec![0.0f32; rows * dim];
    let init_dw = rand_vec(&mut rng, dim, 0.1);
    let mut d_w = init_dw.clone();
    backend
        .rmsnorm_bwd(&u, &x, &w, &inv_rms, rows, dim, &mut d_x, &mut d_w)
        .unwrap();
    let d_w_only: Vec<f32> = d_w.iter().zip(init_dw.iter()).map(|(a, b)| a - b).collect();

    let num_x = finite_diff(&mut x, FD_EPS, |x_try| {
        let mut o = vec![0.0f32; rows * dim];
        let mut inv = vec![0.0f32; rows];
        backend
            .rmsnorm_fwd(x_try, &w, rows, dim, eps, &mut o, &mut inv)
            .unwrap();
        dot_f64(&o, &u)
    });
    let num_w = finite_diff(&mut w, FD_EPS, |w_try| {
        let mut o = vec![0.0f32; rows * dim];
        let mut inv = vec![0.0f32; rows];
        backend
            .rmsnorm_fwd(&x, w_try, rows, dim, eps, &mut o, &mut inv)
            .unwrap();
        dot_f64(&o, &u)
    });
    assert_close("rmsnorm.dX", &d_x, &num_x, FD_TOL);
    assert_close("rmsnorm.dW", &d_w_only, &num_w, FD_TOL);
}

#[test]
fn test_l2_norm_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(104);
    let (rows, dim, eps) = (3usize, 5usize, 1e-5f32);
    let mut x = rand_vec(&mut rng, rows * dim, 0.7);
    let u = rand_vec(&mut rng, rows * dim, 0.5);

    let mut out = vec![0.0f32; rows * dim];
    let mut norm = vec![0.0f32; rows];
    backend
        .l2_norm_fwd(&x, rows, dim, eps, &mut out, &mut norm)
        .unwrap();

    let mut d_x = vec![0.0f32; rows * dim];
    backend
        .l2_norm_bwd(&u, &x, &norm, rows, dim, eps, &mut d_x)
        .unwrap();

    let num_x = finite_diff(&mut x, FD_EPS, |x_try| {
        let mut o = vec![0.0f32; rows * dim];
        let mut n = vec![0.0f32; rows];
        backend
            .l2_norm_fwd(x_try, rows, dim, eps, &mut o, &mut n)
            .unwrap();
        dot_f64(&o, &u)
    });
    assert_close("l2_norm.dX", &d_x, &num_x, FD_TOL);

    // Exact analytic limit at x = 0: d(x / (||x||_2 + eps))/dx = (1 / eps) * I
    let zero_x = vec![0.0f32; dim];
    let mut z_out = vec![0.0f32; dim];
    let mut z_norm = vec![0.0f32; 1];
    let mut z_dx = vec![0.0f32; dim];
    let eps_z = 1e-3f32;
    let u_z = &u[..dim];
    backend
        .l2_norm_fwd(&zero_x, 1, dim, eps_z, &mut z_out, &mut z_norm)
        .unwrap();
    backend
        .l2_norm_bwd(u_z, &zero_x, &z_norm, 1, dim, eps_z, &mut z_dx)
        .unwrap();
    assert!(z_out.iter().all(|&v| v == 0.0));
    for i in 0..dim {
        assert!((z_dx[i] as f64 - u_z[i] as f64 / eps_z as f64).abs() < 1e-4);
    }
}

#[test]
fn test_hybridnorm_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(105);
    let (rows, dim, eps) = (3usize, 6usize, 1e-5f32);
    let mut x = rand_vec(&mut rng, rows * dim, 0.8);
    let mut w = rand_vec(&mut rng, dim, 0.8);
    let u = rand_vec(&mut rng, rows * dim, 0.5);

    let mut out = vec![0.0f32; rows * dim];
    let mut rms_out = vec![0.0f32; rows * dim];
    let mut inv_rms = vec![0.0f32; rows];
    let mut l2_norm = vec![0.0f32; rows];
    backend
        .hybridnorm_fwd(
            &x,
            &w,
            rows,
            dim,
            eps,
            &mut out,
            &mut rms_out,
            &mut inv_rms,
            &mut l2_norm,
        )
        .unwrap();

    // Cross-check against layers.py:42-45 formula: n = RMSNorm(x), unit = n / (||n||_2 + eps)
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let ms: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (ms + eps as f64).sqrt();
        let n_row: Vec<f64> = (0..dim).map(|j| xr[j] as f64 * inv * w[j] as f64).collect();
        let l2 = n_row.iter().map(|&v| v * v).sum::<f64>().sqrt();
        for j in 0..dim {
            let expected = n_row[j] / (l2 + eps as f64);
            assert!((out[r * dim + j] as f64 - expected).abs() < 1e-6);
        }
    }

    let mut d_x = vec![0.0f32; rows * dim];
    let mut d_w = vec![0.0f32; dim];
    backend
        .hybridnorm_bwd(
            &u, &x, &w, &rms_out, &inv_rms, &l2_norm, rows, dim, eps, &mut d_x, &mut d_w,
        )
        .unwrap();

    let num_x = finite_diff(&mut x, FD_EPS, |x_try| {
        let mut o = vec![0.0f32; rows * dim];
        let mut ro = vec![0.0f32; rows * dim];
        let mut inv = vec![0.0f32; rows];
        let mut l2 = vec![0.0f32; rows];
        backend
            .hybridnorm_fwd(
                x_try, &w, rows, dim, eps, &mut o, &mut ro, &mut inv, &mut l2,
            )
            .unwrap();
        dot_f64(&o, &u)
    });
    let num_w = finite_diff(&mut w, FD_EPS, |w_try| {
        let mut o = vec![0.0f32; rows * dim];
        let mut ro = vec![0.0f32; rows * dim];
        let mut inv = vec![0.0f32; rows];
        let mut l2 = vec![0.0f32; rows];
        backend
            .hybridnorm_fwd(
                &x, w_try, rows, dim, eps, &mut o, &mut ro, &mut inv, &mut l2,
            )
            .unwrap();
        dot_f64(&o, &u)
    });
    assert_close("hybridnorm.dX", &d_x, &num_x, FD_TOL);
    assert_close("hybridnorm.dW", &d_w, &num_w, FD_TOL);
}

#[test]
fn test_rope_inplace_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(106);
    let (b, t, h, hd) = (2usize, 4usize, 3usize, 6usize);
    let pos_offsets = [3usize, 7usize];
    let (cos_tab, sin_tab) = build_rope_tables(16, hd, 10000.0);

    let mut x = rand_vec(&mut rng, b * h * t * hd, 0.7);
    let u = rand_vec(&mut rng, b * h * t * hd, 0.5);

    // Explicit check of GPT-NeoX half-split rotate_half = (-x2, x1)
    let mut y = x.clone();
    backend
        .rope_inplace_fwd(&mut y, &cos_tab, &sin_tab, &pos_offsets, b, t, h, hd)
        .unwrap();
    let half = hd / 2;
    for (bi, &pos_off) in pos_offsets.iter().enumerate().take(b) {
        for hi in 0..h {
            for ti in 0..t {
                let pos = pos_off + ti;
                let base = ((bi * h + hi) * t + ti) * hd;
                for i in 0..half {
                    let x1 = x[base + i];
                    let x2 = x[base + half + i];
                    let c = cos_tab[pos * hd + i];
                    let s = sin_tab[pos * hd + i];
                    assert!((y[base + i] - (x1 * c - x2 * s)).abs() < 1e-6);
                    assert!((y[base + half + i] - (x2 * c + x1 * s)).abs() < 1e-6);
                }
            }
        }
    }

    let mut dx = u.clone();
    backend
        .rope_inplace_bwd(&mut dx, &cos_tab, &sin_tab, &pos_offsets, b, t, h, hd)
        .unwrap();
    let num_x = finite_diff(&mut x, FD_EPS, |x_try| {
        let mut o = x_try.to_vec();
        backend
            .rope_inplace_fwd(&mut o, &cos_tab, &sin_tab, &pos_offsets, b, t, h, hd)
            .unwrap();
        dot_f64(&o, &u)
    });
    assert_close("rope_inplace.dX", &dx, &num_x, FD_TOL);
}

#[test]
fn test_swiglu_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(107);
    let n = 16usize;
    let mut gate = rand_vec(&mut rng, n, 1.0);
    let mut up = rand_vec(&mut rng, n, 1.0);
    let u = rand_vec(&mut rng, n, 0.5);
    let mut out = vec![0.0f32; n];
    backend.swiglu_fwd(&gate, &up, &mut out).unwrap();

    let mut d_gate = vec![0.0f32; n];
    let mut d_up = vec![0.0f32; n];
    backend
        .swiglu_bwd(&u, &gate, &up, &mut d_gate, &mut d_up)
        .unwrap();

    let num_gate = finite_diff(&mut gate, FD_EPS, |g_try| {
        let mut o = vec![0.0f32; n];
        backend.swiglu_fwd(g_try, &up, &mut o).unwrap();
        dot_f64(&o, &u)
    });
    let num_up = finite_diff(&mut up, FD_EPS, |u_try| {
        let mut o = vec![0.0f32; n];
        backend.swiglu_fwd(&gate, u_try, &mut o).unwrap();
        dot_f64(&o, &u)
    });
    assert_close("swiglu.dGate", &d_gate, &num_gate, FD_TOL);
    assert_close("swiglu.dUp", &d_up, &num_up, FD_TOL);
}

#[test]
fn test_dropout_fwd_bwd() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(108);
    let x = rand_vec(&mut rng, 128, 1.0);
    let u = rand_vec(&mut rng, 128, 1.0);

    // p = 0.0 -> identity
    let mut mask0 = vec![0u8; 128];
    let mut out0 = vec![0.0f32; 128];
    let mut dx0 = vec![0.0f32; 128];
    backend
        .dropout_fwd(&x, 0.0, &mut mask0, &mut out0, &mut rng)
        .unwrap();
    backend.dropout_bwd(&u, &mask0, 0.0, &mut dx0).unwrap();
    assert_eq!(out0, x);
    assert_eq!(dx0, u);
    assert!(mask0.iter().all(|&m| m == 1));

    // p = 0.3 -> scaled active entries, zero dropped entries
    let p = 0.3f32;
    let scale = 1.0 / (1.0 - p);
    let mut mask = vec![0u8; 128];
    let mut out = vec![0.0f32; 128];
    let mut dx = vec![0.0f32; 128];
    let mut r1 = ChaCha20Rng::new(999);
    backend
        .dropout_fwd(&x, p, &mut mask, &mut out, &mut r1)
        .unwrap();
    backend.dropout_bwd(&u, &mask, p, &mut dx).unwrap();
    let kept: usize = mask.iter().map(|&m| m as usize).sum();
    assert!(kept > 0 && kept < 128);
    for i in 0..128 {
        if mask[i] != 0 {
            assert!((out[i] - x[i] * scale).abs() < 1e-6);
            assert!((dx[i] - u[i] * scale).abs() < 1e-6);
        } else {
            assert_eq!(out[i], 0.0);
            assert_eq!(dx[i], 0.0);
        }
    }
}

#[test]
fn test_attn_prefill_causal_and_bidir_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(109);
    let (b, t, h, hd) = (2usize, 6usize, 2usize, 4usize);
    let cache_cap = 9usize;
    let valid_lens = [4usize, 6usize];
    let size = b * h * t * hd;

    for &is_causal in &[true, false] {
        let mut q = rand_vec(&mut rng, size, 0.5);
        let mut k = rand_vec(&mut rng, size, 0.5);
        let mut v = rand_vec(&mut rng, size, 0.5);
        let u = rand_vec(&mut rng, size, 0.5);

        let mut out = vec![0.0f32; size];
        let mut lse = vec![0.0f32; b * h * t];
        let mut k_cache = vec![-1.0f32; b * h * cache_cap * hd];
        let mut v_cache = vec![-1.0f32; b * h * cache_cap * hd];

        backend
            .attn_prefill_fwd(
                &q,
                &k,
                &v,
                b,
                t,
                h,
                hd,
                is_causal,
                Some(&valid_lens),
                cache_cap,
                Some(&mut k_cache),
                Some(&mut v_cache),
                &mut out,
                &mut lse,
            )
            .unwrap();

        // Confirm valid K/V slice was copied into static cache [0..valid_len]
        for (bi, &vlen) in valid_lens.iter().enumerate().take(b) {
            for hi in 0..h {
                for ti in 0..vlen {
                    let src = ((bi * h + hi) * t + ti) * hd;
                    let dst = ((bi * h + hi) * cache_cap + ti) * hd;
                    assert_eq!(&k_cache[dst..dst + hd], &k[src..src + hd]);
                    assert_eq!(&v_cache[dst..dst + hd], &v[src..src + hd]);
                }
            }
        }

        let mut dq = vec![0.0f32; size];
        let mut dk = vec![0.0f32; size];
        let mut dv = vec![0.0f32; size];
        backend
            .attn_prefill_bwd(
                &u,
                &q,
                &k,
                &v,
                &out,
                &lse,
                b,
                t,
                h,
                hd,
                is_causal,
                Some(&valid_lens),
                &mut dq,
                &mut dk,
                &mut dv,
            )
            .unwrap();

        let num_q = finite_diff(&mut q, FD_EPS, |q_try| {
            let mut o = vec![0.0f32; size];
            let mut l = vec![0.0f32; b * h * t];
            backend
                .attn_prefill_fwd(
                    q_try,
                    &k,
                    &v,
                    b,
                    t,
                    h,
                    hd,
                    is_causal,
                    Some(&valid_lens),
                    0,
                    None,
                    None,
                    &mut o,
                    &mut l,
                )
                .unwrap();
            dot_f64(&o, &u)
        });
        let num_k = finite_diff(&mut k, FD_EPS, |k_try| {
            let mut o = vec![0.0f32; size];
            let mut l = vec![0.0f32; b * h * t];
            backend
                .attn_prefill_fwd(
                    &q,
                    k_try,
                    &v,
                    b,
                    t,
                    h,
                    hd,
                    is_causal,
                    Some(&valid_lens),
                    0,
                    None,
                    None,
                    &mut o,
                    &mut l,
                )
                .unwrap();
            dot_f64(&o, &u)
        });
        let num_v = finite_diff(&mut v, FD_EPS, |v_try| {
            let mut o = vec![0.0f32; size];
            let mut l = vec![0.0f32; b * h * t];
            backend
                .attn_prefill_fwd(
                    &q,
                    &k,
                    v_try,
                    b,
                    t,
                    h,
                    hd,
                    is_causal,
                    Some(&valid_lens),
                    0,
                    None,
                    None,
                    &mut o,
                    &mut l,
                )
                .unwrap();
            dot_f64(&o, &u)
        });
        let label = format!("attn_prefill(causal={is_causal})");
        assert_close(&format!("{label}.dQ"), &dq, &num_q, FD_TOL);
        assert_close(&format!("{label}.dK"), &dk, &num_k, FD_TOL);
        assert_close(&format!("{label}.dV"), &dv, &num_v, FD_TOL);
    }
}

#[test]
fn test_attn_step_multistep_kv_cache_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(110);
    let (b, h, hd) = (2usize, 2usize, 4usize);
    let cache_cap = 7usize;
    let steps = 3usize;
    let base_offsets = [2usize, 3usize]; // step s attends [0..=base_offsets[b] + s]

    let mut k_cache = rand_vec(&mut rng, b * h * cache_cap * hd, 0.5);
    let mut v_cache = rand_vec(&mut rng, b * h * cache_cap * hd, 0.5);
    let q_steps: Vec<Vec<f32>> = (0..steps)
        .map(|_| rand_vec(&mut rng, b * h * hd, 0.5))
        .collect();
    let u_steps: Vec<Vec<f32>> = (0..steps)
        .map(|_| rand_vec(&mut rng, b * h * hd, 0.5))
        .collect();

    let run_rollout =
        |qs: &[Vec<f32>], kc: &[f32], vc: &[f32]| -> (Vec<Vec<f32>>, Vec<Vec<f32>>, f64) {
            let mut outs = Vec::with_capacity(steps);
            let mut lses = Vec::with_capacity(steps);
            let mut loss = 0.0f64;
            for s in 0..steps {
                let pos: Vec<usize> = base_offsets.iter().map(|&p| p + s).collect();
                let mut out_s = vec![0.0f32; b * h * hd];
                let mut lse_s = vec![0.0f32; b * h];
                backend
                    .attn_step_fwd(
                        &qs[s], kc, vc, b, cache_cap, h, hd, &pos, &mut out_s, &mut lse_s,
                    )
                    .unwrap();
                loss += dot_f64(&out_s, &u_steps[s]);
                outs.push(out_s);
                lses.push(lse_s);
            }
            (outs, lses, loss)
        };

    let (outs, lses, _) = run_rollout(&q_steps, &k_cache, &v_cache);

    let mut dq_steps = vec![vec![0.0f32; b * h * hd]; steps];
    let mut dk_cache = vec![0.0f32; b * h * cache_cap * hd];
    let mut dv_cache = vec![0.0f32; b * h * cache_cap * hd];
    for s in (0..steps).rev() {
        let pos: Vec<usize> = base_offsets.iter().map(|&p| p + s).collect();
        backend
            .attn_step_bwd(
                &u_steps[s],
                &q_steps[s],
                &k_cache,
                &v_cache,
                &outs[s],
                &lses[s],
                b,
                cache_cap,
                h,
                hd,
                &pos,
                &mut dq_steps[s],
                &mut dk_cache,
                &mut dv_cache,
            )
            .unwrap();
    }

    for s in 0..steps {
        let num_q = finite_diff(&mut q_steps[s].clone(), FD_EPS, |qs_try| {
            let mut all_q = q_steps.clone();
            all_q[s] = qs_try.to_vec();
            run_rollout(&all_q, &k_cache, &v_cache).2
        });
        assert_close(&format!("attn_step[{s}].dQ"), &dq_steps[s], &num_q, FD_TOL);
    }

    let num_kc = finite_diff(&mut k_cache, FD_EPS, |kc_try| {
        run_rollout(&q_steps, kc_try, &v_cache).2
    });
    let num_vc = finite_diff(&mut v_cache, FD_EPS, |vc_try| {
        run_rollout(&q_steps, &k_cache, vc_try).2
    });
    assert_close("attn_step.dK_cache", &dk_cache, &num_kc, FD_TOL);
    assert_close("attn_step.dV_cache", &dv_cache, &num_vc, FD_TOL);

    // Unused tail slots beyond base_offsets[b] + steps - 1 must have 0.0 gradient
    for (bi, &base_off) in base_offsets.iter().enumerate().take(b) {
        let max_used = base_off + steps - 1;
        for hi in 0..h {
            for pos in (max_used + 1)..cache_cap {
                let off = ((bi * h + hi) * cache_cap + pos) * hd;
                assert!(dk_cache[off..off + hd].iter().all(|&v| v == 0.0));
                assert!(dv_cache[off..off + hd].iter().all(|&v| v == 0.0));
            }
        }
    }
}

#[test]
fn test_cross_attn_gradcheck() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(111);
    let (b, t_q, m_kv, h, hd) = (2usize, 5usize, 4usize, 2usize, 4usize);
    let q_size = b * h * t_q * hd;
    let kv_size = b * h * m_kv * hd;

    let mut q = rand_vec(&mut rng, q_size, 0.5);
    let mut k = rand_vec(&mut rng, kv_size, 0.5);
    let mut v = rand_vec(&mut rng, kv_size, 0.5);
    let u = rand_vec(&mut rng, q_size, 0.5);

    let mut out = vec![0.0f32; q_size];
    let mut lse = vec![0.0f32; b * h * t_q];
    backend
        .cross_attn_fwd(&q, &k, &v, b, t_q, m_kv, h, hd, &mut out, &mut lse)
        .unwrap();

    let mut dq = vec![0.0f32; q_size];
    let mut dk = vec![0.0f32; kv_size];
    let mut dv = vec![0.0f32; kv_size];
    backend
        .cross_attn_bwd(
            &u, &q, &k, &v, &out, &lse, b, t_q, m_kv, h, hd, &mut dq, &mut dk, &mut dv,
        )
        .unwrap();

    let num_q = finite_diff(&mut q, FD_EPS, |q_try| {
        let mut o = vec![0.0f32; q_size];
        let mut l = vec![0.0f32; b * h * t_q];
        backend
            .cross_attn_fwd(q_try, &k, &v, b, t_q, m_kv, h, hd, &mut o, &mut l)
            .unwrap();
        dot_f64(&o, &u)
    });
    let num_k = finite_diff(&mut k, FD_EPS, |k_try| {
        let mut o = vec![0.0f32; q_size];
        let mut l = vec![0.0f32; b * h * t_q];
        backend
            .cross_attn_fwd(&q, k_try, &v, b, t_q, m_kv, h, hd, &mut o, &mut l)
            .unwrap();
        dot_f64(&o, &u)
    });
    let num_v = finite_diff(&mut v, FD_EPS, |v_try| {
        let mut o = vec![0.0f32; q_size];
        let mut l = vec![0.0f32; b * h * t_q];
        backend
            .cross_attn_fwd(&q, &k, v_try, b, t_q, m_kv, h, hd, &mut o, &mut l)
            .unwrap();
        dot_f64(&o, &u)
    });
    assert_close("cross_attn.dQ", &dq, &num_q, FD_TOL);
    assert_close("cross_attn.dK", &dk, &num_k, FD_TOL);
    assert_close("cross_attn.dV", &dv, &num_v, FD_TOL);
}

#[test]
fn test_varlen_padding_invariance() {
    let backend = CpuBackend;
    let mut rng = ChaCha20Rng::new(112);
    let (h, hd) = (2usize, 4usize);
    let (cos_tab, sin_tab) = build_rope_tables(64, hd, 10000.0);

    for &is_causal in &[true, false] {
        // Case 1: single row unpadded seq_len=5 vs right-padded seq_len=32 with garbage 9999.0
        let (b, t_unpad, t_pad) = (1usize, 5usize, 32usize);
        let pos_offsets = [3usize];
        let q_base = rand_vec(&mut rng, b * h * t_unpad * hd, 0.6);
        let k_base = rand_vec(&mut rng, b * h * t_unpad * hd, 0.6);
        let v_base = rand_vec(&mut rng, b * h * t_unpad * hd, 0.6);
        let u_base = rand_vec(&mut rng, b * h * t_unpad * hd, 0.6);

        // Unpadded run
        let mut q_u = q_base.clone();
        let mut k_u = k_base.clone();
        let v_u = v_base.clone();
        backend
            .rope_inplace_fwd(
                &mut q_u,
                &cos_tab,
                &sin_tab,
                &pos_offsets,
                b,
                t_unpad,
                h,
                hd,
            )
            .unwrap();
        backend
            .rope_inplace_fwd(
                &mut k_u,
                &cos_tab,
                &sin_tab,
                &pos_offsets,
                b,
                t_unpad,
                h,
                hd,
            )
            .unwrap();
        let mut out_u = vec![0.0f32; b * h * t_unpad * hd];
        let mut lse_u = vec![0.0f32; b * h * t_unpad];
        backend
            .attn_prefill_fwd(
                &q_u, &k_u, &v_u, b, t_unpad, h, hd, is_causal, None, 0, None, None, &mut out_u,
                &mut lse_u,
            )
            .unwrap();
        let mut dq_u = vec![0.0f32; b * h * t_unpad * hd];
        let mut dk_u = vec![0.0f32; b * h * t_unpad * hd];
        let mut dv_u = vec![0.0f32; b * h * t_unpad * hd];
        backend
            .attn_prefill_bwd(
                &u_base, &q_u, &k_u, &v_u, &out_u, &lse_u, b, t_unpad, h, hd, is_causal, None,
                &mut dq_u, &mut dk_u, &mut dv_u,
            )
            .unwrap();
        backend
            .rope_inplace_bwd(
                &mut dq_u,
                &cos_tab,
                &sin_tab,
                &pos_offsets,
                b,
                t_unpad,
                h,
                hd,
            )
            .unwrap();
        backend
            .rope_inplace_bwd(
                &mut dk_u,
                &cos_tab,
                &sin_tab,
                &pos_offsets,
                b,
                t_unpad,
                h,
                hd,
            )
            .unwrap();

        // Padded run (garbage 9999.0 at positions 5..32 in q, k, v, AND d_out)
        let mut q_p = vec![9999.0f32; b * h * t_pad * hd];
        let mut k_p = vec![9999.0f32; b * h * t_pad * hd];
        let mut v_p = vec![9999.0f32; b * h * t_pad * hd];
        let mut u_p = vec![9999.0f32; b * h * t_pad * hd];
        for hi in 0..h {
            let src = hi * t_unpad * hd;
            let dst = hi * t_pad * hd;
            q_p[dst..dst + t_unpad * hd].copy_from_slice(&q_base[src..src + t_unpad * hd]);
            k_p[dst..dst + t_unpad * hd].copy_from_slice(&k_base[src..src + t_unpad * hd]);
            v_p[dst..dst + t_unpad * hd].copy_from_slice(&v_base[src..src + t_unpad * hd]);
            u_p[dst..dst + t_unpad * hd].copy_from_slice(&u_base[src..src + t_unpad * hd]);
        }

        backend
            .rope_inplace_fwd(&mut q_p, &cos_tab, &sin_tab, &pos_offsets, b, t_pad, h, hd)
            .unwrap();
        backend
            .rope_inplace_fwd(&mut k_p, &cos_tab, &sin_tab, &pos_offsets, b, t_pad, h, hd)
            .unwrap();
        let mut out_p = vec![0.0f32; b * h * t_pad * hd];
        let mut lse_p = vec![0.0f32; b * h * t_pad];
        backend
            .attn_prefill_fwd(
                &q_p,
                &k_p,
                &v_p,
                b,
                t_pad,
                h,
                hd,
                is_causal,
                Some(&[t_unpad]),
                0,
                None,
                None,
                &mut out_p,
                &mut lse_p,
            )
            .unwrap();
        let mut dq_p = vec![0.0f32; b * h * t_pad * hd];
        let mut dk_p = vec![0.0f32; b * h * t_pad * hd];
        let mut dv_p = vec![0.0f32; b * h * t_pad * hd];
        backend
            .attn_prefill_bwd(
                &u_p,
                &q_p,
                &k_p,
                &v_p,
                &out_p,
                &lse_p,
                b,
                t_pad,
                h,
                hd,
                is_causal,
                Some(&[t_unpad]),
                &mut dq_p,
                &mut dk_p,
                &mut dv_p,
            )
            .unwrap();
        backend
            .rope_inplace_bwd(&mut dq_p, &cos_tab, &sin_tab, &pos_offsets, b, t_pad, h, hd)
            .unwrap();
        backend
            .rope_inplace_bwd(&mut dk_p, &cos_tab, &sin_tab, &pos_offsets, b, t_pad, h, hd)
            .unwrap();

        for hi in 0..h {
            let u_off = hi * t_unpad * hd;
            let p_off = hi * t_pad * hd;
            for i in 0..(t_unpad * hd) {
                assert!(
                    (out_p[p_off + i] - out_u[u_off + i]).abs() < 1e-5,
                    "causal={is_causal} out mismatch at h={hi} i={i}"
                );
                assert!(
                    (dq_p[p_off + i] - dq_u[u_off + i]).abs() < 1e-5,
                    "causal={is_causal} dQ mismatch at h={hi} i={i}"
                );
                assert!(
                    (dk_p[p_off + i] - dk_u[u_off + i]).abs() < 1e-5,
                    "causal={is_causal} dK mismatch at h={hi} i={i}"
                );
                assert!(
                    (dv_p[p_off + i] - dv_u[u_off + i]).abs() < 1e-5,
                    "causal={is_causal} dV mismatch at h={hi} i={i}"
                );
            }
            for i in (t_unpad * hd)..(t_pad * hd) {
                assert_eq!(out_p[p_off + i], 0.0);
                assert_eq!(dq_p[p_off + i], 0.0);
                assert_eq!(dk_p[p_off + i], 0.0);
                assert_eq!(dv_p[p_off + i], 0.0);
            }
        }
    }

    // Case 2: multi-row batch with mixed valid_lens = [5, 11] in t=32
    let (b, t_pad) = (2usize, 32usize);
    let valid_lens = [5usize, 11usize];
    let q = rand_vec(&mut rng, b * h * t_pad * hd, 0.5);
    let k = rand_vec(&mut rng, b * h * t_pad * hd, 0.5);
    let v = rand_vec(&mut rng, b * h * t_pad * hd, 0.5);
    let u = vec![1.0f32; b * h * t_pad * hd];
    let mut out = vec![0.0f32; b * h * t_pad * hd];
    let mut lse = vec![0.0f32; b * h * t_pad];
    backend
        .attn_prefill_fwd(
            &q,
            &k,
            &v,
            b,
            t_pad,
            h,
            hd,
            true,
            Some(&valid_lens),
            0,
            None,
            None,
            &mut out,
            &mut lse,
        )
        .unwrap();
    let mut dq = vec![0.0f32; b * h * t_pad * hd];
    let mut dk = vec![0.0f32; b * h * t_pad * hd];
    let mut dv = vec![0.0f32; b * h * t_pad * hd];
    backend
        .attn_prefill_bwd(
            &u,
            &q,
            &k,
            &v,
            &out,
            &lse,
            b,
            t_pad,
            h,
            hd,
            true,
            Some(&valid_lens),
            &mut dq,
            &mut dk,
            &mut dv,
        )
        .unwrap();
    for (bi, &vlen) in valid_lens.iter().enumerate().take(b) {
        for hi in 0..h {
            let base = (bi * h + hi) * t_pad * hd;
            for ti in vlen..t_pad {
                let off = base + ti * hd;
                assert!(dq[off..off + hd].iter().all(|&x| x == 0.0));
                assert!(dk[off..off + hd].iter().all(|&x| x == 0.0));
                assert!(dv[off..off + hd].iter().all(|&x| x == 0.0));
            }
        }
    }
}

#[test]
fn test_hybridnorm_near_zero_finite() {
    let backend = CpuBackend;
    let dim = 8usize;
    let eps = 1e-6f32;
    let w = vec![1.0f32; dim];
    let u = vec![1.0f32; dim];

    for &fill in &[1e-8f32, 0.0f32, -1e-8f32] {
        let x = vec![fill; dim];
        let mut out = vec![0.0f32; dim];
        let mut rms_out = vec![0.0f32; dim];
        let mut inv_rms = vec![0.0f32; 1];
        let mut l2_norm = vec![0.0f32; 1];
        let mut d_x = vec![0.0f32; dim];
        let mut d_w = vec![0.0f32; dim];

        backend
            .hybridnorm_fwd(
                &x,
                &w,
                1,
                dim,
                eps,
                &mut out,
                &mut rms_out,
                &mut inv_rms,
                &mut l2_norm,
            )
            .unwrap();
        backend
            .hybridnorm_bwd(
                &u, &x, &w, &rms_out, &inv_rms, &l2_norm, 1, dim, eps, &mut d_x, &mut d_w,
            )
            .unwrap();

        assert!(
            out.iter().all(|v| v.is_finite()),
            "fill={fill} out non-finite: {out:?}"
        );
        assert!(
            rms_out.iter().all(|v| v.is_finite()),
            "fill={fill} rms_out non-finite"
        );
        assert!(
            inv_rms.iter().all(|v| v.is_finite()),
            "fill={fill} inv_rms non-finite"
        );
        assert!(
            l2_norm.iter().all(|v| v.is_finite()),
            "fill={fill} l2_norm non-finite"
        );
        assert!(
            d_x.iter().all(|v| v.is_finite()),
            "fill={fill} d_x non-finite: {d_x:?}"
        );
        assert!(
            d_w.iter().all(|v| v.is_finite()),
            "fill={fill} d_w non-finite: {d_w:?}"
        );
    }
}

#[test]
fn test_backend_shape_and_input_validation() {
    let backend = CpuBackend;
    let (cos_tab, sin_tab) = build_rope_tables(8, 4, 10000.0);

    // Odd head_dim
    let mut x = vec![0.0f32; 6];
    assert!(
        backend
            .rope_inplace_fwd(&mut x, &cos_tab, &sin_tab, &[0], 1, 2, 1, 3)
            .is_err()
    );
    // Out-of-bounds pos_offset + t
    let mut x4 = vec![0.0f32; 16];
    assert!(
        backend
            .rope_inplace_fwd(&mut x4, &cos_tab, &sin_tab, &[6], 1, 4, 1, 4)
            .is_err()
    );
    // valid_len > t
    let q = vec![0.0f32; 16];
    let mut out = vec![0.0f32; 16];
    let mut lse = vec![0.0f32; 4];
    assert!(
        backend
            .attn_prefill_fwd(
                &q,
                &q,
                &q,
                1,
                4,
                1,
                4,
                true,
                Some(&[5]),
                0,
                None,
                None,
                &mut out,
                &mut lse
            )
            .is_err()
    );
    // Mismatched k_cache / v_cache Option pairing
    let mut kc = vec![0.0f32; 16];
    assert!(
        backend
            .attn_prefill_fwd(
                &q,
                &q,
                &q,
                1,
                4,
                1,
                4,
                true,
                None,
                4,
                Some(&mut kc),
                None,
                &mut out,
                &mut lse
            )
            .is_err()
    );
    // pos_offset >= cache_cap
    let os = vec![0.0f32; 4];
    let mut ls = vec![0.0f32; 1];
    assert!(
        backend
            .attn_step_fwd(&os, &q, &q, 1, 4, 1, 4, &[4], &mut os.clone(), &mut ls)
            .is_err()
    );
    // Invalid dropout p
    let mut m = vec![0u8; 4];
    let mut o = vec![0.0f32; 4];
    let mut rng = ChaCha20Rng::new(1);
    assert!(
        backend
            .dropout_fwd(&os, 1.0, &mut m, &mut o, &mut rng)
            .is_err()
    );
    assert!(
        backend
            .dropout_fwd(&os, -0.1, &mut m, &mut o, &mut rng)
            .is_err()
    );
}

#[test]
fn test_reasoner_phase1_tied_and_untied_gradcheck() {
    use jepa_rs::config::ModelConfig;
    use jepa_rs::model::ReasonerPhase1;

    let backend = CpuBackend;
    let input_ids = vec![2u32, 5, 7, 1, 3, 4, 6, 8, 9, 2]; // [2, 5]
    let targets = vec![5i32, 7, -100, 3, 10, 6, 8, 9, -100, 11]; // [2, 5], 8 valid
    let (b, t) = (2usize, 5usize);
    let d = 8usize;

    for &tie_embeddings in &[true, false] {
        let cfg = ModelConfig {
            vocab_size: 24,
            ctx_len: 16,
            d_model: d,
            n_heads: 2,
            d_ff: 16,
            n_layers: 2,
            mono_layers: 2,
            dual_enc_layers: 1,
            dual_dec_layers: 2,
            latent_steps: 4,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            tie_embeddings,
            ..ModelConfig::default()
        };
        let mut rng = ChaCha20Rng::new(if tie_embeddings { 501 } else { 502 });
        let mut model = ReasonerPhase1::new(&cfg, &mut rng).unwrap();

        let (nll_eval, valid_eval) = model
            .forward_loss_only(&backend, &input_ids, &targets, b, t)
            .unwrap();
        assert_eq!(valid_eval, 8);
        let loss_eval = (nll_eval / valid_eval as f64) as f32;

        model.zero_grad();
        let (loss_bwd, valid_bwd) = model
            .forward_bwd(&backend, &input_ids, &targets, b, t, 1.0)
            .unwrap();
        assert_eq!(valid_bwd, 8);
        assert!(
            (loss_eval - loss_bwd).abs() < 1e-5,
            "tie={tie_embeddings}: loss_only={loss_eval} vs forward_bwd={loss_bwd}"
        );

        let mut probes: Vec<(&str, usize)> = vec![
            // token 2 appears as input AND token 10 appears only as target (tests tied lm_head grad)
            ("tok_emb.weight", 2 * d + 3),
            ("tok_emb.weight", 10 * d + 5),
            ("blocks.0.attn_norm.weight", 2),
            ("blocks.0.attn.q_proj.weight", 11),
            ("blocks.0.attn.k_proj.weight", 19),
            ("blocks.0.attn.v_proj.weight", 23),
            ("blocks.0.attn.o_proj.weight", 5),
            ("blocks.0.mlp.down_proj.weight", 7),
            ("norm_f.weight", 4),
        ];
        if !tie_embeddings {
            probes.push(("lm_head.weight", 10 * d + 5));
        }

        let eps = 1e-3f32;
        for (target_name, idx) in probes {
            let ana_grad = model
                .named_grads()
                .into_iter()
                .find(|(n, _)| *n == target_name)
                .unwrap()
                .1[idx] as f64;
            assert!(
                ana_grad.is_finite(),
                "tie={tie_embeddings} {target_name}[{idx}] non-finite"
            );

            let mut m_plus = model.clone();
            m_plus
                .named_params_mut()
                .into_iter()
                .find(|(n, _)| *n == target_name)
                .unwrap()
                .1[idx] += eps;
            let (nll_p, vp) = m_plus
                .forward_loss_only(&backend, &input_ids, &targets, b, t)
                .unwrap();

            let mut m_minus = model.clone();
            m_minus
                .named_params_mut()
                .into_iter()
                .find(|(n, _)| *n == target_name)
                .unwrap()
                .1[idx] -= eps;
            let (nll_m, vm) = m_minus
                .forward_loss_only(&backend, &input_ids, &targets, b, t)
                .unwrap();

            let fd = (nll_p / vp as f64 - nll_m / vm as f64) / (2.0 * eps as f64);
            let tol = 5e-3f64.max(fd.abs() * 2e-2);
            assert!(
                (ana_grad - fd).abs() < tol,
                "ReasonerPhase1 gradcheck failed (tie={tie_embeddings}) for {target_name}[{idx}]: ana={ana_grad}, fd={fd}, tol={tol}"
            );
        }

        // Verify loss_scale = 0.5 scales gradients by exactly 0.5 while returning unscaled mean loss.
        let unscaled_q = model
            .named_grads()
            .into_iter()
            .find(|(n, _)| *n == "blocks.0.attn.q_proj.weight")
            .unwrap()
            .1
            .to_vec();
        model.zero_grad();
        let (loss_scaled, valid_scaled) = model
            .forward_bwd(&backend, &input_ids, &targets, b, t, 0.5)
            .unwrap();
        assert_eq!(valid_scaled, 8);
        assert!((loss_scaled - loss_bwd).abs() < 1e-6);
        let half_q = model
            .named_grads()
            .into_iter()
            .find(|(n, _)| *n == "blocks.0.attn.q_proj.weight")
            .unwrap()
            .1;
        for (i, (&u, &h)) in unscaled_q.iter().zip(half_q.iter()).enumerate() {
            assert!(
                (h - 0.5 * u).abs() < 1e-6,
                "tie={tie_embeddings} loss_scale mismatch at [{i}]: half={h}, 0.5*u={}",
                0.5 * u
            );
        }
    }
}
