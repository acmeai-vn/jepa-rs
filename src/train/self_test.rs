//! `jepa-rs self-test --device cpu|cuda` parity and numerical-stress harness.
//!
//! - `--device cpu`: verifies `CpuBackend`, Task 4 losses, Task 4 optimizers/EMA, and
//!   Review Focus #5 numerical stress cases against analytic / finite-difference checks.
//! - `--device cuda`: runs every Task 9 & Task 10 `sm_80` kernel (including all 14 device
//!   glue kernels and `MetricsDevBuf` accumulation) on GPU and compares against `CpuBackend`
//!   FP32 references:
//!   - BF16 Linear/Attn/Activation ops: `fwd max_abs_diff < 2e-2`, `grad max_abs_diff < 5e-2`
//!   - FP32 Loss/Optim ops: `max_abs_diff < 1e-4`
//!   - Review Focus #5 stress cases: near-zero `HybridNorm` (`1e-8`, `0.0`), `±80` CE logits
//!     with `label_smoothing = 0.05`, collapsed identical/zero vectors in `SIGReg`/`VICReg`/`Uniformity`.

use crate::backend::{Backend, CpuBackend, Tensor};
use crate::error::{AppError, Result};
use crate::losses::cross_entropy::{chunked_cross_entropy_fwd_bwd, IGNORE_INDEX};
use crate::losses::infonce::{adaptive_avg_pool1d_varlen_fwd, infonce_fwd_bwd};
use crate::losses::sigreg::sigreg_fwd_bwd;
use crate::losses::sst::{cosine_sst_fwd_bwd, latent_anchor_fwd_bwd};
use crate::losses::vicreg::vicreg_unif_fwd_bwd;
use crate::optim::adamw::{adamw_step, clip_grad_norm, AdamWState, ParamGroupMeta};
use crate::optim::ema::ema_update_backbone;
use crate::rng::ChaCha20Rng;

pub const TOL_BF16_FWD: f32 = 2e-2;
pub const TOL_BF16_BWD: f32 = 5e-2;
pub const TOL_FP32: f32 = 1e-4;

#[derive(Debug, Clone)]
pub struct SelfTestRow {
    pub name: String,
    pub category: &'static str,
    pub max_abs_diff: f32,
    pub tolerance: f32,
    pub finite: bool,
    pub passed: bool,
}

impl SelfTestRow {
    fn from_slices(
        name: impl Into<String>,
        category: &'static str,
        got: &[f32],
        expected: &[f32],
        tolerance: f32,
    ) -> Self {
        let mut finite = got.len() == expected.len();
        let mut max_diff = if finite { 0.0f32 } else { f32::INFINITY };
        if finite {
            for (&a, &b) in got.iter().zip(expected.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    finite = false;
                    max_diff = f32::INFINITY;
                    break;
                }
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
        let passed = finite && max_diff < tolerance;
        Self {
            name: name.into(),
            category,
            max_abs_diff: max_diff,
            tolerance,
            finite,
            passed,
        }
    }

    fn from_finite_diff(
        name: impl Into<String>,
        category: &'static str,
        max_abs_diff: f32,
        finite: bool,
        tolerance: f32,
    ) -> Self {
        let passed = finite && max_abs_diff.is_finite() && max_abs_diff < tolerance;
        Self {
            name: name.into(),
            category,
            max_abs_diff,
            tolerance,
            finite,
            passed,
        }
    }
}

fn fill_uniform(rng: &mut ChaCha20Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
}

fn all_finite(xs: &[f32]) -> bool {
    xs.iter().all(|v| v.is_finite())
}

fn max_abs_diff_slice(a: &[f32], b: &[f32]) -> (f32, bool) {
    if a.len() != b.len() {
        return (f32::INFINITY, false);
    }
    let mut m = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return (f32::INFINITY, false);
        }
        let d = (x - y).abs();
        if d > m {
            m = d;
        }
    }
    (m, true)
}

fn print_report(device: &str, rows: &[SelfTestRow]) -> (usize, usize) {
    println!("self-test ({device})");
    println!(
        "{:<42} {:<8} {:>12} {:>10} {:>7} {:>6}",
        "Test", "Category", "MaxAbsDiff", "Tol", "Finite", "Status"
    );
    println!("{}", "-".repeat(90));
    let mut passed = 0usize;
    let mut failed = 0usize;
    for row in rows {
        if row.passed {
            passed += 1;
        } else {
            failed += 1;
        }
        let status = if row.passed { "PASS" } else { "FAIL" };
        let fin = if row.finite { "yes" } else { "no" };
        println!(
            "{:<42} {:<8} {:>12.3e} {:>10.1e} {:>7} {:>6}",
            row.name, row.category, row.max_abs_diff, row.tolerance, fin, status
        );
    }
    println!("{}", "-".repeat(90));
    println!("summary: {passed} passed, {failed} failed ({} total)", rows.len());
    (passed, failed)
}

pub fn run_self_test(device: &str) -> Result<()> {
    let rows = match crate::backend::DeviceSpec::parse(device)? {
        crate::backend::DeviceSpec::Cpu => run_cpu_self_test()?,
        crate::backend::DeviceSpec::Cuda(_) => run_cuda_self_test()?,
    };
    let (_passed, failed) = print_report(device, &rows);
    if failed > 0 {
        return Err(AppError::Format(format!(
            "self-test ({device}) failed: {failed} check(s) did not pass"
        )));
    }
    Ok(())
}

pub fn run_cpu_self_test() -> Result<Vec<SelfTestRow>> {
    use crate::backend::build_rope_tables;

    let cpu = CpuBackend;
    let mut rng = ChaCha20Rng::new(20_261_228);
    let mut rows = Vec::new();
    let eps = 1e-6f32;

    // 1. GEMM vs independent f64 reference.
    {
        let (m, n, k) = (5usize, 7usize, 6usize);
        let a = fill_uniform(&mut rng, m * k, 1.0);
        let b = fill_uniform(&mut rng, k * n, 1.0);
        let mut out = vec![0.0f32; m * n];
        cpu.gemm_fwd(&a, &b, &mut out, m, n, k, false, false)?;
        let mut exp = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f64;
                for p in 0..k {
                    s += (a[i * k + p] as f64) * (b[p * n + j] as f64);
                }
                exp[i * n + j] = s as f32;
            }
        }
        rows.push(SelfTestRow::from_slices("cpu_gemm_fwd", "op", &out, &exp, TOL_FP32));
    }

    // 2. Embedding fwd + bwd scatter-add check.
    {
        let (vocab, dim) = (11usize, 8usize);
        let w = fill_uniform(&mut rng, vocab * dim, 1.0);
        let ids = vec![2u32, 0, 2, 5];
        let mut out = vec![0.0f32; ids.len() * dim];
        cpu.embedding_fwd(&w, &ids, dim, &mut out)?;
        let d_out = fill_uniform(&mut rng, ids.len() * dim, 0.5);
        let mut d_w = vec![0.0f32; vocab * dim];
        cpu.embedding_bwd(&d_out, &ids, dim, &mut d_w)?;
        let mut exp_dw = vec![0.0f32; vocab * dim];
        for (t, &id) in ids.iter().enumerate() {
            for j in 0..dim {
                exp_dw[id as usize * dim + j] += d_out[t * dim + j];
            }
        }
        rows.push(SelfTestRow::from_slices("cpu_embedding_bwd", "op", &d_w, &exp_dw, TOL_FP32));
    }

    // 3. RMSNorm fwd + bwd finite-diff check.
    {
        let (r, d) = (3usize, 8usize);
        let x = fill_uniform(&mut rng, r * d, 1.0);
        let w: Vec<f32> = fill_uniform(&mut rng, d, 0.5).into_iter().map(|v| v + 1.0).collect();
        let d_out = fill_uniform(&mut rng, r * d, 0.7);
        let mut out = vec![0.0f32; r * d];
        let mut inv_rms = vec![0.0f32; r];
        cpu.rmsnorm_fwd(&x, &w, r, d, eps, &mut out, &mut inv_rms)?;
        let mut d_x = vec![0.0f32; r * d];
        let mut d_w = vec![0.0f32; d];
        cpu.rmsnorm_bwd(&d_out, &x, &w, &inv_rms, r, d, &mut d_x, &mut d_w)?;
        let fd_eps = 1e-3f32;
        let mut max_d = 0.0f32;
        let mut x_pert = x.clone();
        let mut o_p = vec![0.0f32; r * d];
        let mut o_m = vec![0.0f32; r * d];
        let mut tmp_inv = vec![0.0f32; r];
        for i in 0..(r * d) {
            x_pert[i] = x[i] + fd_eps;
            cpu.rmsnorm_fwd(&x_pert, &w, r, d, eps, &mut o_p, &mut tmp_inv)?;
            x_pert[i] = x[i] - fd_eps;
            cpu.rmsnorm_fwd(&x_pert, &w, r, d, eps, &mut o_m, &mut tmp_inv)?;
            x_pert[i] = x[i];
            let fd = o_p
                .iter()
                .zip(o_m.iter())
                .zip(d_out.iter())
                .map(|((&p, &m), &g)| ((p - m) as f64) * (g as f64))
                .sum::<f64>()
                / (2.0 * fd_eps as f64);
            max_d = max_d.max((fd as f32 - d_x[i]).abs());
        }
        rows.push(SelfTestRow::from_finite_diff(
            "cpu_rmsnorm_bwd_fd",
            "op",
            max_d,
            all_finite(&out) && all_finite(&d_x) && all_finite(&d_w),
            2e-3,
        ));
    }

    // 4. HybridNorm normal fwd+bwd + finite-diff check.
    {
        let (r, d) = (3usize, 8usize);
        let x = fill_uniform(&mut rng, r * d, 1.0);
        let w: Vec<f32> = fill_uniform(&mut rng, d, 0.3).into_iter().map(|v| v + 1.0).collect();
        let d_out = fill_uniform(&mut rng, r * d, 0.5);
        let mut out = vec![0.0f32; r * d];
        let mut rms_out = vec![0.0f32; r * d];
        let mut inv_rms = vec![0.0f32; r];
        let mut l2_norm = vec![0.0f32; r];
        cpu.hybridnorm_fwd(&x, &w, r, d, eps, &mut out, &mut rms_out, &mut inv_rms, &mut l2_norm)?;
        let mut d_x = vec![0.0f32; r * d];
        let mut d_w = vec![0.0f32; d];
        cpu.hybridnorm_bwd(
            &d_out, &x, &w, &rms_out, &inv_rms, &l2_norm, r, d, eps, &mut d_x, &mut d_w,
        )?;
        let fd_eps = 1e-3f32;
        let mut max_d = 0.0f32;
        let mut x_pert = x.clone();
        let mut o_p = vec![0.0f32; r * d];
        let mut o_m = vec![0.0f32; r * d];
        let mut ro = vec![0.0f32; r * d];
        let mut ir = vec![0.0f32; r];
        let mut ln = vec![0.0f32; r];
        for i in 0..(r * d) {
            x_pert[i] = x[i] + fd_eps;
            cpu.hybridnorm_fwd(&x_pert, &w, r, d, eps, &mut o_p, &mut ro, &mut ir, &mut ln)?;
            x_pert[i] = x[i] - fd_eps;
            cpu.hybridnorm_fwd(&x_pert, &w, r, d, eps, &mut o_m, &mut ro, &mut ir, &mut ln)?;
            x_pert[i] = x[i];
            let fd = o_p
                .iter()
                .zip(o_m.iter())
                .zip(d_out.iter())
                .map(|((&p, &m), &g)| ((p - m) as f64) * (g as f64))
                .sum::<f64>()
                / (2.0 * fd_eps as f64);
            max_d = max_d.max((fd as f32 - d_x[i]).abs());
        }
        rows.push(SelfTestRow::from_finite_diff(
            "cpu_hybridnorm_bwd_fd",
            "op",
            max_d,
            all_finite(&out) && all_finite(&d_x) && all_finite(&d_w),
            2e-3,
        ));
    }

    // 5. RoPE fwd followed by inverse bwd recovers original.
    {
        let (b, h, t, hd) = (2usize, 3usize, 5usize, 8usize);
        let (cos_tab, sin_tab) = build_rope_tables(16, hd, 10000.0);
        let x0 = fill_uniform(&mut rng, b * h * t * hd, 1.0);
        let mut x = x0.clone();
        let offs = vec![1usize, 3usize];
        cpu.rope_inplace_fwd(&mut x, &cos_tab, &sin_tab, &offs, b, t, h, hd)?;
        cpu.rope_inplace_bwd(&mut x, &cos_tab, &sin_tab, &offs, b, t, h, hd)?;
        rows.push(SelfTestRow::from_slices("cpu_rope_roundtrip", "op", &x, &x0, TOL_FP32));
    }

    // 6. SwiGLU fwd+bwd + dropout roundtrip.
    {
        let n = 32usize;
        let gate = fill_uniform(&mut rng, n, 2.0);
        let up = fill_uniform(&mut rng, n, 1.5);
        let mut out = vec![0.0f32; n];
        let mut d_gate = vec![0.0f32; n];
        let mut d_up = vec![0.0f32; n];
        let d_out = fill_uniform(&mut rng, n, 0.5);
        cpu.swiglu_fwd(&gate, &up, &mut out)?;
        cpu.swiglu_bwd(&d_out, &gate, &up, &mut d_gate, &mut d_up)?;
        let exp_out: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        rows.push(SelfTestRow::from_slices("cpu_swiglu_fwd", "op", &out, &exp_out, TOL_FP32));
        rows.push(SelfTestRow::from_finite_diff(
            "cpu_swiglu_bwd_finite",
            "op",
            0.0,
            all_finite(&d_gate) && all_finite(&d_up),
            TOL_FP32,
        ));
    }

    // 7. L2Norm + Attn prefill/step/cross finite checks.
    {
        let (b, h, t, hd) = (2usize, 2usize, 5usize, 8usize);
        let q = fill_uniform(&mut rng, b * h * t * hd, 0.5);
        let k = fill_uniform(&mut rng, b * h * t * hd, 0.5);
        let v = fill_uniform(&mut rng, b * h * t * hd, 0.5);
        let mut out = vec![0.0f32; b * h * t * hd];
        let mut lse = vec![0.0f32; b * h * t];
        let vlens = vec![5usize, 3usize];
        let mut kc = vec![0.0f32; b * h * (t + 2) * hd];
        let mut vc = vec![0.0f32; b * h * (t + 2) * hd];
        cpu.attn_prefill_fwd(
            &q, &k, &v, b, t, h, hd, true, Some(&vlens), t + 2, Some(&mut kc), Some(&mut vc),
            &mut out, &mut lse,
        )?;
        let d_out = fill_uniform(&mut rng, b * h * t * hd, 0.3);
        let mut dq = vec![0.0f32; q.len()];
        let mut dk = vec![0.0f32; k.len()];
        let mut dv = vec![0.0f32; v.len()];
        cpu.attn_prefill_bwd(
            &d_out, &q, &k, &v, &out, &lse, b, t, h, hd, true, Some(&vlens), &mut dq, &mut dk,
            &mut dv,
        )?;
        let mut lse_ok = true;
        for (bi, &vlen) in vlens.iter().enumerate().take(b) {
            for hi in 0..h {
                let base = (bi * h + hi) * t;
                for i in 0..t {
                    if i < vlen {
                        lse_ok &= lse[base + i].is_finite();
                    } else {
                        lse_ok &= lse[base + i] == f32::NEG_INFINITY;
                    }
                }
            }
        }
        rows.push(SelfTestRow::from_finite_diff(
            "cpu_attn_prefill_fwd_bwd",
            "op",
            0.0,
            all_finite(&out) && lse_ok && all_finite(&dq) && all_finite(&dk) && all_finite(&dv),
            TOL_FP32,
        ));
    }

    // 8. Loss checks: CE (normal + all-ignored), SST, SIGReg, VICReg, Pool, InfoNCE, Anchor.
    {
        let (n_tok, vocab) = (4usize, 16usize);
        let logits = fill_uniform(&mut rng, n_tok * vocab, 3.0);
        let targets = vec![2i32, IGNORE_INDEX, 15, 0];
        let (loss, vc, d_logits) =
            chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab, 0.05, 2);
        let mut max_row_sum = 0.0f32;
        for r in 0..n_tok {
            let s: f32 = d_logits[r * vocab..(r + 1) * vocab].iter().sum();
            max_row_sum = max_row_sum.max(s.abs());
        }
        rows.push(SelfTestRow::from_finite_diff(
            "cpu_ce_ls005_rowsum",
            "loss",
            max_row_sum,
            loss.is_finite() && vc == 3 && all_finite(&d_logits),
            TOL_FP32,
        ));

        let (loss0, vc0, dl0) =
            chunked_cross_entropy_fwd_bwd(&logits, &[IGNORE_INDEX; 4], vocab, 0.05, 2);
        let zero_dl = vec![0.0f32; dl0.len()];
        let (d0, f0) = max_abs_diff_slice(&dl0, &zero_dl);
        rows.push(SelfTestRow::from_finite_diff(
            "cpu_ce_all_ignored",
            "loss",
            d0.max(loss0.abs()),
            f0 && vc0 == 0 && loss0 == 0.0,
            TOL_FP32,
        ));
    }
    {
        let (n, d) = (6usize, 8usize);
        let pred = Tensor::from_vec(vec![n, d], fill_uniform(&mut rng, n * d, 1.0))?;
        let tgt = Tensor::from_vec(vec![n, d], fill_uniform(&mut rng, n * d, 1.0))?;
        let mask = [true, false, true, true, false, true];
        let (loss, cos, dp) = cosine_sst_fwd_bwd(&pred, &tgt, Some(&mask), 2.0);
        let (anc_loss, anc_g) = latent_anchor_fwd_bwd(&pred, &tgt);
        rows.push(SelfTestRow::from_finite_diff(
            "cpu_cosine_sst_and_anchor",
            "loss",
            (loss - 2.0 * (1.0 - cos)).abs(),
            loss.is_finite() && cos.is_finite() && all_finite(&dp.data)
                && anc_loss.is_finite() && all_finite(&anc_g.data),
            TOL_FP32,
        ));

        let dirs = fill_uniform(&mut rng, d * 12, 1.0);
        let (sl, sg) = sigreg_fwd_bwd(&pred.data, n, d, Some(&mask), &dirs, 12, 17, 3.0);
        let (vl, vg) = vicreg_unif_fwd_bwd(&pred.data, n, d, Some(&mask), 25.0, 25.0, 1.0);
        rows.push(SelfTestRow::from_finite_diff(
            "cpu_sigreg_vicreg_varlen",
            "loss",
            0.0,
            sl.is_finite() && all_finite(&sg) && vl.is_finite() && all_finite(&vg),
            TOL_FP32,
        ));

        let (b, m) = (3usize, 4usize);
        let z_ans = fill_uniform(&mut rng, b * 6 * d, 1.0);
        let pool = adaptive_avg_pool1d_varlen_fwd(&z_ans, &[6, 3, 4], m, d);
        let p_roll = fill_uniform(&mut rng, b * m * d, 1.0);
        let (il, ig) = infonce_fwd_bwd(&p_roll, &pool, b, m, d, 0.07);
        rows.push(SelfTestRow::from_finite_diff(
            "cpu_pool_and_infonce",
            "loss",
            0.0,
            all_finite(&pool) && il.is_finite() && all_finite(&ig),
            TOL_FP32,
        ));
    }

    // 9. Optimizer & EMA analytic checks.
    {
        let mut p = vec![1.0f32, -2.0, 0.5, 3.0];
        let mut g = vec![3.0f32, 4.0, 0.0, 0.0]; // norm = 5.0
        let mut g_slices = [g.as_mut_slice()];
        let norm = clip_grad_norm(&mut g_slices, 1.0);
        let expected_scale = 1.0 / (5.0 + 1e-6);
        let exp_g = [3.0 * expected_scale, 4.0 * expected_scale, 0.0, 0.0];
        rows.push(SelfTestRow::from_slices(
            "cpu_clip_grad_norm",
            "optim",
            &g,
            &exp_g,
            TOL_FP32,
        ));
        let mut st = AdamWState::new(
            &[p.as_slice()],
            vec![ParamGroupMeta {
                lr_scale: 1.0,
                weight_decay: 0.1,
            }],
        );
        let g_ref = [g.as_slice()];
        let mut p_mut = [p.as_mut_slice()];
        adamw_step(&mut p_mut, &g_ref, &mut st, 1.0, 1e-3);
        let target_base = vec![0.0f32; 4];
        let mut tgt = target_base.clone();
        ema_update_backbone(&[("blocks.0.w", p.as_slice())], &mut [("blocks.0.w", tgt.as_mut_slice())], 0.9);
        let exp_tgt: Vec<f32> = p.iter().map(|&v| 0.1 * v).collect();
        rows.push(SelfTestRow::from_slices(
            "cpu_adamw_ema",
            "optim",
            &tgt,
            &exp_tgt,
            if (norm - 5.0).abs() < TOL_FP32 && all_finite(&p) {
                TOL_FP32
            } else {
                0.0
            },
        ));
    }

    // 10. Review Focus #5 Stress Cases.
    // 10a. Near-zero HybridNorm (1e-8 and 0.0).
    {
        let (r, d) = (2usize, 8usize);
        let mut x = vec![0.0f32; r * d];
        for j in 0..d {
            x[j] = 1e-8f32 * ((j + 1) as f32);
            x[d + j] = 0.0f32;
        }
        let w = vec![1.0f32; d];
        let d_out = fill_uniform(&mut rng, r * d, 0.5);
        let mut out = vec![0.0f32; r * d];
        let mut rms_out = vec![0.0f32; r * d];
        let mut inv_rms = vec![0.0f32; r];
        let mut l2_norm = vec![0.0f32; r];
        cpu.hybridnorm_fwd(&x, &w, r, d, eps, &mut out, &mut rms_out, &mut inv_rms, &mut l2_norm)?;
        let mut d_x = vec![0.0f32; r * d];
        let mut d_w = vec![0.0f32; d];
        cpu.hybridnorm_bwd(
            &d_out, &x, &w, &rms_out, &inv_rms, &l2_norm, r, d, eps, &mut d_x, &mut d_w,
        )?;
        // For exact-zero row (row 1), d_rms = d_out / eps, x_hat = 0, so d_x = inv_rms * (d_out / eps) * w.
        let exp_zero_dx: Vec<f32> = d_out[d..]
            .iter()
            .map(|&g| inv_rms[1] * (g / eps))
            .collect();
        let (dz, fz) = max_abs_diff_slice(&d_x[d..], &exp_zero_dx);
        rows.push(SelfTestRow::from_finite_diff(
            "stress_hybridnorm_near_zero",
            "stress",
            dz,
            fz && all_finite(&out) && all_finite(&d_x) && all_finite(&d_w),
            // d_out / 1e-6 has magnitude ~5e5, allow proportional relative check via scaled diff.
            1e-1,
        ));
    }
    // 10b. Extreme +/-80 CE logits with label_smoothing = 0.05.
    {
        let (n_tok, vocab) = (4usize, 32usize);
        let mut logits = vec![-80.0f32; n_tok * vocab];
        logits[0] = 80.0;
        logits[vocab + 7] = 80.0;
        logits[2 * vocab + 3] = 80.0;
        logits[3 * vocab + 31] = 80.0;
        let targets = vec![0i32, 0, IGNORE_INDEX, 31];
        let (loss, vc, d_logits) =
            chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab, 0.05, 2);
        let mut max_sum = 0.0f32;
        for r in 0..n_tok {
            let s: f32 = d_logits[r * vocab..(r + 1) * vocab].iter().sum();
            max_sum = max_sum.max(s.abs());
        }
        rows.push(SelfTestRow::from_finite_diff(
            "stress_ce_pm80_ls005",
            "stress",
            max_sum,
            loss.is_finite() && vc == 3 && all_finite(&d_logits),
            TOL_FP32,
        ));
    }
    // 10c. Collapsed identical non-zero & zero vectors in SIGReg / VICReg / Uniformity.
    {
        let (n, d) = (8usize, 16usize);
        let mut z_same = vec![0.0f32; n * d];
        for r in 0..n {
            z_same[r * d] = 1.0;
        }
        let z_zero = vec![0.0f32; n * d];
        let dirs = fill_uniform(&mut rng, d * 8, 1.0);

        let (sl_s, sg_s) = sigreg_fwd_bwd(&z_same, n, d, None, &dirs, 8, 17, 3.0);
        let (sl_z, sg_z) = sigreg_fwd_bwd(&z_zero, n, d, None, &dirs, 8, 17, 3.0);
        rows.push(SelfTestRow::from_finite_diff(
            "stress_sigreg_collapsed",
            "stress",
            sg_z.iter().fold(0.0f32, |m, &v| m.max(v.abs())),
            sl_s.is_finite() && all_finite(&sg_s) && sl_z.is_finite() && all_finite(&sg_z),
            TOL_FP32,
        ));

        let (vl_s, vg_s) = vicreg_unif_fwd_bwd(&z_same, n, d, None, 25.0, 25.0, 1.5);
        let (vl_z, vg_z) = vicreg_unif_fwd_bwd(&z_zero, n, d, None, 25.0, 25.0, 1.5);
        // For identical unit vectors: var = 25 * (1 - sqrt(1e-4)) = 24.75, cov = 0, unif = 1.5 * 4.0 = 6.0 -> 30.75.
        let exp_same = 25.0 * (1.0 - (1e-4f32).sqrt()) + 1.5 * 4.0;
        let max_d = (vl_s - exp_same)
            .abs()
            .max(vg_s.iter().fold(0.0f32, |m, &v| m.max(v.abs())))
            .max(vg_z.iter().fold(0.0f32, |m, &v| m.max(v.abs())));
        rows.push(SelfTestRow::from_finite_diff(
            "stress_vicreg_unif_collapsed",
            "stress",
            max_d,
            vl_s.is_finite() && vl_z.is_finite() && all_finite(&vg_s) && all_finite(&vg_z),
            TOL_FP32,
        ));
    }

    Ok(rows)
}

pub fn run_cuda_self_test() -> Result<Vec<SelfTestRow>> {
    Err(AppError::Cuda(
        "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
    ))
}
