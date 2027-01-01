//! `jepa-rs self-test --device cpu|cuda` parity and numerical-stress harness.
//!
//! - `--device cpu`: verifies `CpuBackend`, losses, optimizers/EMA, and
//!   Review Focus #5 numerical stress cases against analytic / finite-difference checks.
//! - `--device cuda`: runs every `sm_80+` kernel (including all 14 device
//!   glue kernels and `MetricsDevBuf` accumulation) on GPU and compares against `CpuBackend`
//!   FP32 references:
//!   - BF16 Linear/Attn/Activation ops: `fwd max_abs_diff < 2e-2`, `grad max_abs_diff < 5e-2`
//!   - FP32 Loss/Optim ops: `max_abs_diff < 1e-4`
//!   - Review Focus #5 stress cases: near-zero `HybridNorm` (`1e-8`, `0.0`), `±80` CE logits
//!     with `label_smoothing = 0.05`, collapsed identical/zero vectors in `SIGReg`/`VICReg`/`Uniformity`.

use crate::backend::{Backend, CpuBackend, Tensor};
use crate::error::{AppError, Result};
use crate::losses::cross_entropy::{IGNORE_INDEX, chunked_cross_entropy_fwd_bwd};
use crate::losses::infonce::{adaptive_avg_pool1d_varlen_fwd, infonce_fwd_bwd};
use crate::losses::sigreg::sigreg_fwd_bwd;
use crate::losses::sst::{cosine_sst_fwd_bwd, latent_anchor_fwd_bwd};
use crate::losses::vicreg::vicreg_unif_fwd_bwd;
use crate::optim::adamw::{AdamWState, ParamGroupMeta, adamw_step, clip_grad_norm};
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
    (0..n)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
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
    println!(
        "summary: {passed} passed, {failed} failed ({} total)",
        rows.len()
    );
    (passed, failed)
}

pub fn run_self_test(device: &str) -> Result<()> {
    run_self_test_with_weave(device, None)
}

pub fn run_self_test_with_weave(device: &str, weave_out: Option<&std::path::Path>) -> Result<()> {
    let rows = match crate::backend::DeviceSpec::parse(device)? {
        crate::backend::DeviceSpec::Cpu => {
            let _ = weave_out;
            run_cpu_self_test()?
        }
        crate::backend::DeviceSpec::Cuda(ordinal) => run_cuda_self_test(ordinal, weave_out)?,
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
        rows.push(SelfTestRow::from_slices(
            "cpu_gemm_fwd",
            "op",
            &out,
            &exp,
            TOL_FP32,
        ));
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
        rows.push(SelfTestRow::from_slices(
            "cpu_embedding_bwd",
            "op",
            &d_w,
            &exp_dw,
            TOL_FP32,
        ));
    }

    // 3. RMSNorm fwd + bwd finite-diff check.
    {
        let (r, d) = (3usize, 8usize);
        let x = fill_uniform(&mut rng, r * d, 1.0);
        let w: Vec<f32> = fill_uniform(&mut rng, d, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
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
        let w: Vec<f32> = fill_uniform(&mut rng, d, 0.3)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        let d_out = fill_uniform(&mut rng, r * d, 0.5);
        let mut out = vec![0.0f32; r * d];
        let mut rms_out = vec![0.0f32; r * d];
        let mut inv_rms = vec![0.0f32; r];
        let mut l2_norm = vec![0.0f32; r];
        cpu.hybridnorm_fwd(
            &x,
            &w,
            r,
            d,
            eps,
            &mut out,
            &mut rms_out,
            &mut inv_rms,
            &mut l2_norm,
        )?;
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
        rows.push(SelfTestRow::from_slices(
            "cpu_rope_roundtrip",
            "op",
            &x,
            &x0,
            TOL_FP32,
        ));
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
        rows.push(SelfTestRow::from_slices(
            "cpu_swiglu_fwd",
            "op",
            &out,
            &exp_out,
            TOL_FP32,
        ));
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
            &q,
            &k,
            &v,
            b,
            t,
            h,
            hd,
            true,
            Some(&vlens),
            t + 2,
            Some(&mut kc),
            Some(&mut vc),
            &mut out,
            &mut lse,
        )?;
        let d_out = fill_uniform(&mut rng, b * h * t * hd, 0.3);
        let mut dq = vec![0.0f32; q.len()];
        let mut dk = vec![0.0f32; k.len()];
        let mut dv = vec![0.0f32; v.len()];
        cpu.attn_prefill_bwd(
            &d_out,
            &q,
            &k,
            &v,
            &out,
            &lse,
            b,
            t,
            h,
            hd,
            true,
            Some(&vlens),
            &mut dq,
            &mut dk,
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
        let (loss, vc, d_logits) = chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab, 0.05, 2);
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
            loss.is_finite()
                && cos.is_finite()
                && all_finite(&dp.data)
                && anc_loss.is_finite()
                && all_finite(&anc_g.data),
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
        ema_update_backbone(
            &[("blocks.0.w", p.as_slice())],
            &mut [("blocks.0.w", tgt.as_mut_slice())],
            0.9,
        );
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
        cpu.hybridnorm_fwd(
            &x,
            &w,
            r,
            d,
            eps,
            &mut out,
            &mut rms_out,
            &mut inv_rms,
            &mut l2_norm,
        )?;
        let mut d_x = vec![0.0f32; r * d];
        let mut d_w = vec![0.0f32; d];
        cpu.hybridnorm_bwd(
            &d_out, &x, &w, &rms_out, &inv_rms, &l2_norm, r, d, eps, &mut d_x, &mut d_w,
        )?;
        // For exact-zero row (row 1), d_rms = d_out / eps, x_hat = 0, so d_x = inv_rms * (d_out / eps) * w.
        let exp_zero_dx: Vec<f32> = d_out[d..].iter().map(|&g| inv_rms[1] * (g / eps)).collect();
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
        let (loss, vc, d_logits) = chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab, 0.05, 2);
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

    // 11. v0.4.0 StepJEPA halting BCE + InverseDynamicsHead CPU self-tests.
    {
        use crate::config::ModelConfig;
        use crate::io::qa_pack::STEP_QA_IGNORE_LABEL;
        use crate::losses::step_jepa::bce_with_logits_masked_fwd_bwd;
        use crate::model::{InvDynLabels, StepHeads};

        // 11a. cpu_step_jepa_bce_halt: finite-diff + active_count == 0 guard.
        let halt_cfg = ModelConfig {
            vocab_size: 32,
            ctx_len: 8,
            d_model: 16,
            n_heads: 2,
            d_ff: 32,
            n_layers: 1,
            mono_layers: 1,
            dual_enc_layers: 1,
            dual_dec_layers: 1,
            latent_steps: 2,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            tie_embeddings: true,
            step_max_k: 3,
            domain_classes: 0,
            constraint_classes: 0,
            action_classes: 0,
        };
        let mut sh = StepHeads::new(&halt_cfg, &mut rng)?.expect("step_heads");
        sh.zero_grad();
        let rows_h = 6usize;
        let d_h = halt_cfg.d_model;
        let p_step = fill_uniform(&mut rng, rows_h * d_h, 0.8);
        let targets = vec![0.0f32, 1.0, 0.0, 1.0, 1.0, 0.0];
        let mask = vec![1u8, 1, 0, 1, 0, 0];
        let lam_halt = 0.3f32;
        let (logits, _) = sh.halting_fwd(&p_step, rows_h);
        let (loss_h, d_logits) =
            bce_with_logits_masked_fwd_bwd(&logits, &targets, Some(&mask), lam_halt);
        let d_p_step = sh.halting_bwd(&p_step, &d_logits, rows_h);
        let fd_eps = 1e-3f32;
        let mut max_fd = 0.0f32;
        let eval_halt = |head: &StepHeads, p: &[f32]| -> f32 {
            let (lg, _) = head.halting_fwd(p, rows_h);
            bce_with_logits_masked_fwd_bwd(&lg, &targets, Some(&mask), lam_halt).0
        };
        let mut p_pert = p_step.clone();
        for i in 0..p_step.len() {
            p_pert[i] = p_step[i] + fd_eps;
            let lp = eval_halt(&sh, &p_pert) as f64;
            p_pert[i] = p_step[i] - fd_eps;
            let lm = eval_halt(&sh, &p_pert) as f64;
            p_pert[i] = p_step[i];
            let fd = (lp - lm) / (2.0 * fd_eps as f64);
            max_fd = max_fd.max((fd as f32 - d_p_step[i]).abs());
        }
        for j in 0..d_h {
            let orig = sh.halting_weight.data[j];
            sh.halting_weight.data[j] = orig + fd_eps;
            let lp = eval_halt(&sh, &p_step) as f64;
            sh.halting_weight.data[j] = orig - fd_eps;
            let lm = eval_halt(&sh, &p_step) as f64;
            sh.halting_weight.data[j] = orig;
            let fd = (lp - lm) / (2.0 * fd_eps as f64);
            max_fd = max_fd.max((fd as f32 - sh.halting_weight.grad[j]).abs());
        }
        {
            let orig = sh.halting_bias.data[0];
            sh.halting_bias.data[0] = orig + fd_eps;
            let lp = eval_halt(&sh, &p_step) as f64;
            sh.halting_bias.data[0] = orig - fd_eps;
            let lm = eval_halt(&sh, &p_step) as f64;
            sh.halting_bias.data[0] = orig;
            let fd = (lp - lm) / (2.0 * fd_eps as f64);
            max_fd = max_fd.max((fd as f32 - sh.halting_bias.grad[0]).abs());
        }
        let mixed_fin = loss_h.is_finite()
            && all_finite(&d_p_step)
            && all_finite(&sh.halting_weight.grad)
            && all_finite(&sh.halting_bias.grad);

        // Zero active mask (`active_count == 0`) must return exact 0.0 loss and exact 0.0 grads.
        sh.zero_grad();
        let zero_mask = vec![0u8; rows_h];
        let (z_loss, z_dlogits) =
            bce_with_logits_masked_fwd_bwd(&logits, &targets, Some(&zero_mask), lam_halt);
        let z_dp = sh.halting_bwd(&p_step, &z_dlogits, rows_h);
        let zero_ok = z_loss == 0.0
            && z_dlogits.iter().all(|&v| v == 0.0 && v.is_finite())
            && z_dp.iter().all(|&v| v == 0.0 && v.is_finite())
            && sh
                .halting_weight
                .grad
                .iter()
                .all(|&v| v == 0.0 && v.is_finite())
            && sh
                .halting_bias
                .grad
                .iter()
                .all(|&v| v == 0.0 && v.is_finite());

        rows.push(SelfTestRow::from_finite_diff(
            "cpu_step_jepa_bce_halt",
            "step",
            max_fd,
            mixed_fin && zero_ok,
            2e-3,
        ));

        // 11b. cpu_step_jepa_inv_dyn: finite-diff + all-0xFFFF zero-loss/zero-grad guard.
        let inv_cfg = ModelConfig {
            domain_classes: 3,
            constraint_classes: 4,
            action_classes: 5,
            ..halt_cfg
        };
        let mut ish = StepHeads::new(&inv_cfg, &mut rng)?.expect("inv step_heads");
        let b_inv = 4usize;
        let d_inv = inv_cfg.d_model;
        let z_q = fill_uniform(&mut rng, b_inv * d_inv, 0.7);
        let p0 = fill_uniform(&mut rng, b_inv * d_inv, 0.7);
        let dom_lbl = [0u16, STEP_QA_IGNORE_LABEL, 2, 1];
        let con_lbl = [STEP_QA_IGNORE_LABEL, 3, 1, STEP_QA_IGNORE_LABEL];
        let act_lbl = [4u16, 0, STEP_QA_IGNORE_LABEL, 2];
        let lam_inv = 0.25f32;
        let norm_eps = inv_cfg.norm_eps as f32;

        ish.zero_grad();
        let (il_mix, d_zq, d_p0, _) = ish.inv_dyn_fwd_bwd(
            &z_q,
            &p0,
            InvDynLabels {
                domain: &dom_lbl,
                constraint: &con_lbl,
                action: &act_lbl,
            },
            b_inv,
            lam_inv,
            1.0,
            norm_eps,
        );
        let mut inv_fd = 0.0f32;
        let mut ish_probe = ish.clone();
        let mut zq_pert = z_q.clone();
        let mut p0_pert = p0.clone();
        for i in 0..z_q.len() {
            zq_pert[i] = z_q[i] + fd_eps;
            let lp = ish_probe
                .inv_dyn_fwd_bwd(
                    &zq_pert,
                    &p0,
                    InvDynLabels {
                        domain: &dom_lbl,
                        constraint: &con_lbl,
                        action: &act_lbl,
                    },
                    b_inv,
                    lam_inv,
                    0.0,
                    norm_eps,
                )
                .0 as f64;
            zq_pert[i] = z_q[i] - fd_eps;
            let lm = ish_probe
                .inv_dyn_fwd_bwd(
                    &zq_pert,
                    &p0,
                    InvDynLabels {
                        domain: &dom_lbl,
                        constraint: &con_lbl,
                        action: &act_lbl,
                    },
                    b_inv,
                    lam_inv,
                    0.0,
                    norm_eps,
                )
                .0 as f64;
            zq_pert[i] = z_q[i];
            let fd = (lp - lm) / (2.0 * fd_eps as f64);
            inv_fd = inv_fd.max((fd as f32 - d_zq[i]).abs());

            p0_pert[i] = p0[i] + fd_eps;
            let lp2 = ish_probe
                .inv_dyn_fwd_bwd(
                    &z_q,
                    &p0_pert,
                    InvDynLabels {
                        domain: &dom_lbl,
                        constraint: &con_lbl,
                        action: &act_lbl,
                    },
                    b_inv,
                    lam_inv,
                    0.0,
                    norm_eps,
                )
                .0 as f64;
            p0_pert[i] = p0[i] - fd_eps;
            let lm2 = ish_probe
                .inv_dyn_fwd_bwd(
                    &z_q,
                    &p0_pert,
                    InvDynLabels {
                        domain: &dom_lbl,
                        constraint: &con_lbl,
                        action: &act_lbl,
                    },
                    b_inv,
                    lam_inv,
                    0.0,
                    norm_eps,
                )
                .0 as f64;
            p0_pert[i] = p0[i];
            let fd2 = (lp2 - lm2) / (2.0 * fd_eps as f64);
            inv_fd = inv_fd.max((fd2 as f32 - d_p0[i]).abs());
        }
        let inv_mix_fin = il_mix.is_finite()
            && all_finite(&d_zq)
            && all_finite(&d_p0)
            && ish.params().iter().all(|p| all_finite(&p.grad));

        // Explicit all-0xFFFF check: loss == 0.0 and exact 0.0 finite grads.
        ish.zero_grad();
        let all_ign = [STEP_QA_IGNORE_LABEL; 4];
        let (il_ign, dzq_ign, dp0_ign, _) = ish.inv_dyn_fwd_bwd(
            &z_q,
            &p0,
            InvDynLabels {
                domain: &all_ign,
                constraint: &all_ign,
                action: &all_ign,
            },
            b_inv,
            lam_inv,
            1.0,
            norm_eps,
        );
        let inv_ign_ok = il_ign == 0.0
            && dzq_ign.iter().all(|&v| v == 0.0 && v.is_finite())
            && dp0_ign.iter().all(|&v| v == 0.0 && v.is_finite())
            && ish
                .params()
                .iter()
                .all(|p| p.grad.iter().all(|&v| v == 0.0 && v.is_finite()));

        rows.push(SelfTestRow::from_finite_diff(
            "cpu_step_jepa_inv_dyn",
            "step",
            inv_fd,
            inv_mix_fin && inv_ign_ok,
            5e-3,
        ));
    }

    Ok(rows)
}

#[cfg(not(feature = "cuda"))]
pub fn run_cuda_self_test(
    _device_ordinal: i32,
    _weave_out: Option<&std::path::Path>,
) -> Result<Vec<SelfTestRow>> {
    Err(AppError::Cuda(
        "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
    ))
}

#[cfg(feature = "cuda")]
pub fn run_cuda_self_test(
    device_ordinal: i32,
    weave_out: Option<&std::path::Path>,
) -> Result<Vec<SelfTestRow>> {
    use std::rc::Rc;

    use crate::backend::build_rope_tables;
    use crate::backend::cuda::{
        CudaBackend, DeviceBuf, GradCheckpointMode, HalfPrecision, MetricSlot,
    };
    use crate::config::ModelConfig;

    fn upload_bf16(
        stream: &Rc<crate::backend::cuda::CudaStream>,
        src: &[f32],
    ) -> Result<DeviceBuf<u16>> {
        let hp: HalfPrecision = stream.context().half_precision();
        let bits: Vec<u16> = src.iter().map(|&v| hp.f32_to_bits(v)).collect();
        let mut buf = DeviceBuf::alloc(Rc::clone(stream), bits.len())?;
        buf.upload(&bits)?;
        Ok(buf)
    }
    fn upload_f32(
        stream: &Rc<crate::backend::cuda::CudaStream>,
        src: &[f32],
    ) -> Result<DeviceBuf<f32>> {
        let mut buf = DeviceBuf::alloc(Rc::clone(stream), src.len())?;
        buf.upload(src)?;
        Ok(buf)
    }
    fn upload_i32(
        stream: &Rc<crate::backend::cuda::CudaStream>,
        src: &[i32],
    ) -> Result<DeviceBuf<i32>> {
        let mut buf = DeviceBuf::alloc(Rc::clone(stream), src.len())?;
        buf.upload(src)?;
        Ok(buf)
    }
    fn upload_u32(
        stream: &Rc<crate::backend::cuda::CudaStream>,
        src: &[u32],
    ) -> Result<DeviceBuf<u32>> {
        let mut buf = DeviceBuf::alloc(Rc::clone(stream), src.len())?;
        buf.upload(src)?;
        Ok(buf)
    }
    fn upload_u8(
        stream: &Rc<crate::backend::cuda::CudaStream>,
        src: &[u8],
    ) -> Result<DeviceBuf<u8>> {
        let mut buf = DeviceBuf::alloc(Rc::clone(stream), src.len())?;
        buf.upload(src)?;
        Ok(buf)
    }
    fn download_bf16(buf: &DeviceBuf<u16>) -> Result<Vec<f32>> {
        let hp: HalfPrecision = buf.stream().context().half_precision();
        let mut raw = vec![0u16; buf.len()];
        buf.download(&mut raw)?;
        Ok(raw.into_iter().map(|b| hp.bits_to_f32(b)).collect())
    }
    fn download_f32(buf: &DeviceBuf<f32>) -> Result<Vec<f32>> {
        let mut raw = vec![0.0f32; buf.len()];
        buf.download(&mut raw)?;
        Ok(raw)
    }

    let tiny_cfg = ModelConfig {
        vocab_size: 64,
        ctx_len: 16,
        d_model: 32,
        n_heads: 2,
        d_ff: 64,
        n_layers: 1,
        mono_layers: 1,
        dual_enc_layers: 1,
        dual_dec_layers: 1,
        latent_steps: 4,
        rope_theta: 10000.0,
        norm_eps: 1e-6,
        tie_embeddings: true,
        step_max_k: 0,
        domain_classes: 0,
        constraint_classes: 0,
        action_classes: 0,
    };

    let mut gpu = CudaBackend::new(device_ordinal, &tiny_cfg, 4, GradCheckpointMode::Off)?;
    let hp = gpu.half_precision();
    let stream = Rc::clone(&gpu.stream);
    let cpu = CpuBackend;
    let mut rng = ChaCha20Rng::new(20_261_228);
    let mut rows = Vec::new();
    let eps = 1e-6f32;

    // 1. cuBLASLt BF16 GEMM.
    {
        let (m, n, k) = (16usize, 32usize, 24usize);
        let a = fill_uniform(&mut rng, m * k, 0.5);
        let b = fill_uniform(&mut rng, k * n, 0.5);
        let mut ref_out = vec![0.0f32; m * n];
        cpu.gemm_fwd(&a, &b, &mut ref_out, m, n, k, false, false)?;
        let da = upload_bf16(&stream, &a)?;
        let db = upload_bf16(&stream, &b)?;
        let dd = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), m * n)?;
        // SAFETY: Buffers match `[m, k]`, `[k, n]`, `[m, n]` BF16 shapes in `gpu.ctx`.
        unsafe {
            gpu.cublas_lt.matmul_bf16(
                &stream,
                &mut gpu.workspace,
                da.ptr(),
                db.ptr(),
                dd.ptr(),
                m,
                n,
                k,
                false,
                false,
                1.0,
                0.0,
            )?;
        }
        let got = download_bf16(&dd)?;
        rows.push(SelfTestRow::from_slices(
            "cuda_gemm_bf16_fwd",
            "op",
            &got,
            &ref_out,
            TOL_BF16_FWD,
        ));
    }

    // 2. RMSNorm fwd + bwd.
    {
        let (r, d) = (8usize, 32usize);
        let x = fill_uniform(&mut rng, r * d, 0.8);
        let w: Vec<f32> = fill_uniform(&mut rng, d, 0.3)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        let d_out = fill_uniform(&mut rng, r * d, 0.5);
        let mut ref_out = vec![0.0f32; r * d];
        let mut ref_inv = vec![0.0f32; r];
        let mut ref_dx = vec![0.0f32; r * d];
        let mut ref_dw = vec![0.0f32; d];
        cpu.rmsnorm_fwd(&x, &w, r, d, eps, &mut ref_out, &mut ref_inv)?;
        cpu.rmsnorm_bwd(&d_out, &x, &w, &ref_inv, r, d, &mut ref_dx, &mut ref_dw)?;

        let dx_in = upload_bf16(&stream, &x)?;
        let dw_in = upload_f32(&stream, &w)?;
        let dd_out = upload_bf16(&stream, &d_out)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let dinv = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r)?;
        let ddx = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let ddw = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), d)?;
        // SAFETY: Buffers match `[r, d]`, `[d]`, `[r]`.
        unsafe {
            gpu.launch_rmsnorm_fwd(dx_in.ptr(), dw_in.ptr(), r, d, eps, dout.ptr(), dinv.ptr())?;
            gpu.launch_rmsnorm_bwd(
                dd_out.ptr(),
                dx_in.ptr(),
                dw_in.ptr(),
                dinv.ptr(),
                None,
                r,
                d,
                ddx.ptr(),
                ddw.ptr(),
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_rmsnorm_fwd",
            "op",
            &download_bf16(&dout)?,
            &ref_out,
            TOL_BF16_FWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_rmsnorm_bwd_dx",
            "op",
            &download_bf16(&ddx)?,
            &ref_dx,
            TOL_BF16_BWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_rmsnorm_bwd_dw",
            "op",
            &download_f32(&ddw)?,
            &ref_dw,
            TOL_BF16_BWD,
        ));
    }

    // 3. HybridNorm fwd + bwd.
    {
        let (r, d) = (8usize, 32usize);
        let x = fill_uniform(&mut rng, r * d, 0.8);
        let w: Vec<f32> = fill_uniform(&mut rng, d, 0.3)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        let d_out = fill_uniform(&mut rng, r * d, 0.5);
        let mut ref_out = vec![0.0f32; r * d];
        let mut ref_ro = vec![0.0f32; r * d];
        let mut ref_inv = vec![0.0f32; r];
        let mut ref_ln = vec![0.0f32; r];
        let mut ref_dx = vec![0.0f32; r * d];
        let mut ref_dw = vec![0.0f32; d];
        cpu.hybridnorm_fwd(
            &x,
            &w,
            r,
            d,
            eps,
            &mut ref_out,
            &mut ref_ro,
            &mut ref_inv,
            &mut ref_ln,
        )?;
        cpu.hybridnorm_bwd(
            &d_out,
            &x,
            &w,
            &ref_ro,
            &ref_inv,
            &ref_ln,
            r,
            d,
            eps,
            &mut ref_dx,
            &mut ref_dw,
        )?;

        let dx_in = upload_bf16(&stream, &x)?;
        let dw_in = upload_f32(&stream, &w)?;
        let dd_out = upload_bf16(&stream, &d_out)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let dro = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let dinv = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r)?;
        let dln = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r)?;
        let ddx = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let ddw = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), d)?;
        // SAFETY: Buffers match `[r, d]`, `[d]`, `[r]`.
        unsafe {
            gpu.launch_hybridnorm_fwd(
                dx_in.ptr(),
                dw_in.ptr(),
                r,
                d,
                eps,
                dout.ptr(),
                dro.ptr(),
                dinv.ptr(),
                dln.ptr(),
            )?;
            gpu.launch_hybridnorm_bwd(
                dd_out.ptr(),
                dx_in.ptr(),
                dw_in.ptr(),
                dro.ptr(),
                dinv.ptr(),
                dln.ptr(),
                r,
                d,
                eps,
                ddx.ptr(),
                ddw.ptr(),
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_hybridnorm_fwd",
            "op",
            &download_bf16(&dout)?,
            &ref_out,
            TOL_BF16_FWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_hybridnorm_bwd_dx",
            "op",
            &download_bf16(&ddx)?,
            &ref_dx,
            TOL_BF16_BWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_hybridnorm_bwd_dw",
            "op",
            &download_f32(&ddw)?,
            &ref_dw,
            TOL_BF16_BWD,
        ));
    }

    // 4. L2Norm fwd + bwd.
    {
        let (r, d) = (6usize, 32usize);
        let x = fill_uniform(&mut rng, r * d, 0.8);
        let d_out = fill_uniform(&mut rng, r * d, 0.5);
        let mut ref_out = vec![0.0f32; r * d];
        let mut ref_norm = vec![0.0f32; r];
        let mut ref_dx = vec![0.0f32; r * d];
        cpu.l2_norm_fwd(&x, r, d, eps, &mut ref_out, &mut ref_norm)?;
        cpu.l2_norm_bwd(&d_out, &x, &ref_norm, r, d, eps, &mut ref_dx)?;

        let dx_in = upload_bf16(&stream, &x)?;
        let dd_out = upload_bf16(&stream, &d_out)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let dnorm = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r)?;
        let ddx = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        // SAFETY: Buffers match `[r, d]` and `[r]`.
        unsafe {
            gpu.launch_l2_norm_fwd(dx_in.ptr(), r, d, eps, dout.ptr(), dnorm.ptr())?;
            gpu.launch_l2_norm_bwd(dd_out.ptr(), dx_in.ptr(), dnorm.ptr(), r, d, eps, ddx.ptr())?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_l2_norm_fwd",
            "op",
            &download_bf16(&dout)?,
            &ref_out,
            TOL_BF16_FWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_l2_norm_bwd",
            "op",
            &download_bf16(&ddx)?,
            &ref_dx,
            TOL_BF16_BWD,
        ));
    }

    // 5. RoPE, SwiGLU, Embedding, Dropout.
    {
        let (b, h, t, hd) = (2usize, 2usize, 6usize, 16usize);
        let (cos_tab, sin_tab) = build_rope_tables(16, hd, 10000.0);
        let x = fill_uniform(&mut rng, b * h * t * hd, 0.8);
        let offs_u = vec![0usize, 3usize];
        let offs_i = vec![0i32, 3i32];
        let mut ref_x = x.clone();
        cpu.rope_inplace_fwd(&mut ref_x, &cos_tab, &sin_tab, &offs_u, b, t, h, hd)?;
        let dx = upload_bf16(&stream, &x)?;
        let dcos = upload_f32(&stream, &cos_tab)?;
        let dsin = upload_f32(&stream, &sin_tab)?;
        let doffs = upload_i32(&stream, &offs_i)?;
        // SAFETY: Shapes match BHSD `[b, h, t, hd]`, tables `[16, hd]`, offsets `[b]`.
        unsafe {
            gpu.launch_rope_inplace(
                dx.ptr(),
                dcos.ptr(),
                dsin.ptr(),
                doffs.ptr(),
                b,
                t,
                h,
                hd,
                16,
                false,
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_rope_fwd",
            "op",
            &download_bf16(&dx)?,
            &ref_x,
            TOL_BF16_FWD,
        ));
        // SAFETY: Inverse in-place rotation recovers input within BF16 tolerance.
        unsafe {
            gpu.launch_rope_inplace(
                dx.ptr(),
                dcos.ptr(),
                dsin.ptr(),
                doffs.ptr(),
                b,
                t,
                h,
                hd,
                16,
                true,
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_rope_roundtrip",
            "op",
            &download_bf16(&dx)?,
            &x,
            TOL_BF16_FWD,
        ));
    }
    {
        let n = 64usize;
        let gate = fill_uniform(&mut rng, n, 1.5);
        let up = fill_uniform(&mut rng, n, 1.0);
        let d_out = fill_uniform(&mut rng, n, 0.5);
        let mut ref_out = vec![0.0f32; n];
        let mut ref_dg = vec![0.0f32; n];
        let mut ref_du = vec![0.0f32; n];
        cpu.swiglu_fwd(&gate, &up, &mut ref_out)?;
        cpu.swiglu_bwd(&d_out, &gate, &up, &mut ref_dg, &mut ref_du)?;
        let dg = upload_bf16(&stream, &gate)?;
        let du = upload_bf16(&stream, &up)?;
        let dd_out = upload_bf16(&stream, &d_out)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), n)?;
        let ddg = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), n)?;
        let ddu = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), n)?;
        // SAFETY: All buffers hold `n` BF16 elements.
        unsafe {
            gpu.launch_swiglu_fwd(dg.ptr(), du.ptr(), n, dout.ptr())?;
            gpu.launch_swiglu_bwd(dd_out.ptr(), dg.ptr(), du.ptr(), n, ddg.ptr(), ddu.ptr())?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_swiglu_fwd",
            "op",
            &download_bf16(&dout)?,
            &ref_out,
            TOL_BF16_FWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_swiglu_bwd_dg",
            "op",
            &download_bf16(&ddg)?,
            &ref_dg,
            TOL_BF16_BWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_swiglu_bwd_du",
            "op",
            &download_bf16(&ddu)?,
            &ref_du,
            TOL_BF16_BWD,
        ));
    }
    {
        let (vocab, dim) = (16usize, 16usize);
        let w = fill_uniform(&mut rng, vocab * dim, 0.8);
        let ids = vec![1u32, 4, 1, 7];
        let d_out = fill_uniform(&mut rng, ids.len() * dim, 0.5);
        let mut ref_out = vec![0.0f32; ids.len() * dim];
        let mut ref_dw = vec![0.0f32; vocab * dim];
        cpu.embedding_fwd(&w, &ids, dim, &mut ref_out)?;
        cpu.embedding_bwd(&d_out, &ids, dim, &mut ref_dw)?;
        let dw = upload_bf16(&stream, &w)?;
        let dids = upload_u32(&stream, &ids)?;
        let dd_out = upload_bf16(&stream, &d_out)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), ids.len() * dim)?;
        let ddw = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), vocab * dim)?;
        // SAFETY: Buffers match `[vocab, dim]`, `[ids.len()]`, `[ids.len(), dim]`.
        unsafe {
            gpu.launch_embedding_fwd(dw.ptr(), dids.ptr(), vocab, ids.len(), dim, dout.ptr())?;
            gpu.launch_embedding_bwd(dd_out.ptr(), dids.ptr(), vocab, ids.len(), dim, ddw.ptr())?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_embedding_fwd",
            "op",
            &download_bf16(&dout)?,
            &ref_out,
            TOL_BF16_FWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_embedding_bwd",
            "op",
            &download_f32(&ddw)?,
            &ref_dw,
            TOL_BF16_BWD,
        ));
    }
    {
        let n = 64usize;
        let x = fill_uniform(&mut rng, n, 1.0);
        let dx_in = upload_bf16(&stream, &x)?;
        let mask = DeviceBuf::<u8>::alloc_zeroed(Rc::clone(&stream), n)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), n)?;
        let ddx = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), n)?;
        // SAFETY: All buffers hold `n` elements.
        unsafe {
            gpu.launch_dropout_fwd(dx_in.ptr(), n, 0.25, 7, 1, 0, Some(mask.ptr()), dout.ptr())?;
            gpu.launch_dropout_bwd(dout.ptr(), None, n, 0.25, 7, 1, 0, ddx.ptr())?;
        }
        let mut mask_h = vec![0u8; n];
        mask.download(&mut mask_h)?;
        let out_h = download_bf16(&dout)?;
        let dx_h = download_bf16(&ddx)?;
        let mut exp_dx = vec![0.0f32; n];
        let scale = 1.0 / 0.75f32;
        for i in 0..n {
            if mask_h[i] != 0 {
                exp_dx[i] = out_h[i] * scale;
            }
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_dropout_philox_parity",
            "op",
            &dx_h,
            &exp_dx,
            TOL_BF16_FWD,
        ));
    }

    // 6. FlashAttention prefill, step (split-K=1 & 2), cross-attention.
    {
        let (b, h, t, hd) = (2usize, 2usize, 8usize, 16usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let q = fill_uniform(&mut rng, b * h * t * hd, 0.5);
        let k = fill_uniform(&mut rng, b * h * t * hd, 0.5);
        let v = fill_uniform(&mut rng, b * h * t * hd, 0.5);
        let d_out = fill_uniform(&mut rng, b * h * t * hd, 0.3);
        let vlens_u = vec![8usize, 5usize];
        let vlens_i = vec![8i32, 5i32];
        let mut ref_out = vec![0.0f32; q.len()];
        let mut ref_lse = vec![0.0f32; b * h * t];
        let mut ref_dq = vec![0.0f32; q.len()];
        let mut ref_dk = vec![0.0f32; k.len()];
        let mut ref_dv = vec![0.0f32; v.len()];
        cpu.attn_prefill_fwd(
            &q,
            &k,
            &v,
            b,
            t,
            h,
            hd,
            true,
            Some(&vlens_u),
            t,
            None,
            None,
            &mut ref_out,
            &mut ref_lse,
        )?;
        cpu.attn_prefill_bwd(
            &d_out,
            &q,
            &k,
            &v,
            &ref_out,
            &ref_lse,
            b,
            t,
            h,
            hd,
            true,
            Some(&vlens_u),
            &mut ref_dq,
            &mut ref_dk,
            &mut ref_dv,
        )?;
        let dq_in = upload_bf16(&stream, &q)?;
        let dk_in = upload_bf16(&stream, &k)?;
        let dv_in = upload_bf16(&stream, &v)?;
        let dd_out = upload_bf16(&stream, &d_out)?;
        let dvl = upload_i32(&stream, &vlens_i)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), q.len())?;
        let dlse = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), b * h * t)?;
        let ddq = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), q.len())?;
        let ddk = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), k.len())?;
        let ddv = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), v.len())?;
        // SAFETY: Buffers match BHSD `[b, h, t, hd]`.
        unsafe {
            gpu.launch_flash_attn_prefill_fwd(
                dq_in.ptr(),
                dk_in.ptr(),
                dv_in.ptr(),
                b,
                t,
                h,
                hd,
                true,
                Some(dvl.ptr()),
                t,
                None,
                None,
                scale,
                dout.ptr(),
                dlse.ptr(),
            )?;
            gpu.launch_flash_attn_prefill_bwd(
                dd_out.ptr(),
                dq_in.ptr(),
                dk_in.ptr(),
                dv_in.ptr(),
                dout.ptr(),
                dlse.ptr(),
                b,
                t,
                h,
                hd,
                true,
                Some(dvl.ptr()),
                t,
                scale,
                ddq.ptr(),
                ddk.ptr(),
                ddv.ptr(),
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_flash_prefill_fwd",
            "op",
            &download_bf16(&dout)?,
            &ref_out,
            TOL_BF16_FWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_flash_prefill_bwd_dq",
            "op",
            &download_bf16(&ddq)?,
            &ref_dq,
            TOL_BF16_BWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_flash_prefill_bwd_dk",
            "op",
            &download_f32(&ddk)?,
            &ref_dk,
            TOL_BF16_BWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_flash_prefill_bwd_dv",
            "op",
            &download_f32(&ddv)?,
            &ref_dv,
            TOL_BF16_BWD,
        ));
    }
    {
        let (b, h, cap, hd, splits) = (2usize, 2usize, 10usize, 16usize, 2usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let q_step = fill_uniform(&mut rng, b * h * hd, 0.5);
        let kc = fill_uniform(&mut rng, b * h * cap * hd, 0.5);
        let vc = fill_uniform(&mut rng, b * h * cap * hd, 0.5);
        let d_out = fill_uniform(&mut rng, b * h * hd, 0.3);
        let pos_u = vec![7usize, 4usize];
        let pos_i = vec![7i32, 4i32];
        let mut ref_out = vec![0.0f32; q_step.len()];
        let mut ref_lse = vec![0.0f32; b * h];
        let mut ref_dq = vec![0.0f32; q_step.len()];
        let mut ref_dk = vec![0.0f32; kc.len()];
        let mut ref_dv = vec![0.0f32; vc.len()];
        cpu.attn_step_fwd(
            &q_step,
            &kc,
            &vc,
            b,
            cap,
            h,
            hd,
            &pos_u,
            &mut ref_out,
            &mut ref_lse,
        )?;
        cpu.attn_step_bwd(
            &d_out,
            &q_step,
            &kc,
            &vc,
            &ref_out,
            &ref_lse,
            b,
            cap,
            h,
            hd,
            &pos_u,
            &mut ref_dq,
            &mut ref_dk,
            &mut ref_dv,
        )?;
        let dqs = upload_bf16(&stream, &q_step)?;
        let dkc = upload_bf16(&stream, &kc)?;
        let dvc = upload_bf16(&stream, &vc)?;
        let ddout = upload_bf16(&stream, &d_out)?;
        let dpos = upload_i32(&stream, &pos_i)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), q_step.len())?;
        let dlse = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), b * h)?;
        let pout = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), b * h * splits * hd)?;
        let plse = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), b * h * splits)?;
        let ddq = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), q_step.len())?;
        let dqp = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), b * h * splits * hd)?;
        let ddk = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), kc.len())?;
        let ddv = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), vc.len())?;
        // SAFETY: Buffers match documented step-attention split-K shapes.
        unsafe {
            gpu.launch_flash_attn_step_fwd(
                dqs.ptr(),
                None,
                None,
                dkc.ptr(),
                dvc.ptr(),
                dpos.ptr(),
                None,
                b,
                cap,
                h,
                hd,
                splits,
                scale,
                dout.ptr(),
                dlse.ptr(),
                Some(pout.ptr()),
                Some(plse.ptr()),
            )?;
            gpu.launch_flash_attn_step_bwd(
                ddout.ptr(),
                dqs.ptr(),
                dkc.ptr(),
                dvc.ptr(),
                dout.ptr(),
                dlse.ptr(),
                dpos.ptr(),
                None,
                b,
                cap,
                h,
                hd,
                splits,
                scale,
                ddq.ptr(),
                Some(dqp.ptr()),
                ddk.ptr(),
                ddv.ptr(),
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_flash_step_splitk_fwd",
            "op",
            &download_bf16(&dout)?,
            &ref_out,
            TOL_BF16_FWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_flash_step_splitk_bwd_dq",
            "op",
            &download_bf16(&ddq)?,
            &ref_dq,
            TOL_BF16_BWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_flash_step_splitk_bwd_dk",
            "op",
            &download_f32(&ddk)?,
            &ref_dk,
            TOL_BF16_BWD,
        ));
    }
    {
        let (b, h, tq, mkv, hd) = (2usize, 2usize, 6usize, 4usize, 16usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let q = fill_uniform(&mut rng, b * h * tq * hd, 0.5);
        let k = fill_uniform(&mut rng, b * h * mkv * hd, 0.5);
        let v = fill_uniform(&mut rng, b * h * mkv * hd, 0.5);
        let d_out = fill_uniform(&mut rng, b * h * tq * hd, 0.3);
        let mut ref_out = vec![0.0f32; q.len()];
        let mut ref_lse = vec![0.0f32; b * h * tq];
        let mut ref_dq = vec![0.0f32; q.len()];
        let mut ref_dk = vec![0.0f32; k.len()];
        let mut ref_dv = vec![0.0f32; v.len()];
        cpu.cross_attn_fwd(&q, &k, &v, b, tq, mkv, h, hd, &mut ref_out, &mut ref_lse)?;
        cpu.cross_attn_bwd(
            &d_out,
            &q,
            &k,
            &v,
            &ref_out,
            &ref_lse,
            b,
            tq,
            mkv,
            h,
            hd,
            &mut ref_dq,
            &mut ref_dk,
            &mut ref_dv,
        )?;
        let dq_in = upload_bf16(&stream, &q)?;
        let dk_in = upload_bf16(&stream, &k)?;
        let dv_in = upload_bf16(&stream, &v)?;
        let ddout = upload_bf16(&stream, &d_out)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), q.len())?;
        let dlse = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), b * h * tq)?;
        let ddq = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), q.len())?;
        let ddk = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), k.len())?;
        let ddv = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), v.len())?;
        // SAFETY: Buffers match cross-attention BHSD shapes.
        unsafe {
            gpu.launch_cross_attn_fwd(
                dq_in.ptr(),
                dk_in.ptr(),
                dv_in.ptr(),
                b,
                tq,
                mkv,
                h,
                hd,
                scale,
                dout.ptr(),
                dlse.ptr(),
            )?;
            gpu.launch_cross_attn_bwd(
                ddout.ptr(),
                dq_in.ptr(),
                dk_in.ptr(),
                dv_in.ptr(),
                dout.ptr(),
                dlse.ptr(),
                b,
                tq,
                mkv,
                h,
                hd,
                scale,
                ddq.ptr(),
                ddk.ptr(),
                ddv.ptr(),
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_cross_attn_fwd",
            "op",
            &download_bf16(&dout)?,
            &ref_out,
            TOL_BF16_FWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_cross_attn_bwd_dq",
            "op",
            &download_bf16(&ddq)?,
            &ref_dq,
            TOL_BF16_BWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_cross_attn_bwd_dk",
            "op",
            &download_f32(&ddk)?,
            &ref_dk,
            TOL_BF16_BWD,
        ));
    }

    // 7. FP32 Loss kernels + MetricsDevBuf accumulation.
    gpu.metrics.zero_async()?;
    let expected_ce_metric: f32;
    let expected_sst_metric: f32;
    let expected_infonce_metric: f32;
    {
        let (n_tok, vocab) = (6usize, 64usize);
        let logits = fill_uniform(&mut rng, n_tok * vocab, 3.0);
        let targets = vec![3i32, IGNORE_INDEX, 19, 63, IGNORE_INDEX, 0];
        let (ref_loss, ref_vc, ref_dl) =
            chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab, 0.05, 2);
        expected_ce_metric = ref_loss;

        let dlogits = upload_f32(&stream, &logits)?;
        let dtgt = upload_i32(&stream, &targets)?;
        let dloss = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        let dvc = DeviceBuf::<i32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[n_tok, vocab]` FP32 and `[n_tok]` i32; alias d_logits == logits.
        unsafe {
            gpu.launch_chunked_ce_fwd_bwd(
                dlogits.ptr(),
                dtgt.ptr(),
                n_tok,
                vocab,
                IGNORE_INDEX,
                0.05,
                1.0,
                dlogits.ptr(),
                Some(dloss.ptr()),
                Some(dvc.ptr()),
                Some(&gpu.metrics),
                Some(MetricSlot::CeLoss),
                Some(MetricSlot::ValidTokens),
            )?;
        }
        let loss_h = download_f32(&dloss)?;
        let mut vc_h = [0i32; 1];
        dvc.download(&mut vc_h)?;
        rows.push(SelfTestRow::from_slices(
            "cuda_ce_inplace_loss",
            "loss",
            &loss_h,
            &[ref_loss],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_ce_inplace_grad",
            "loss",
            &download_f32(&dlogits)?,
            &ref_dl,
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_ce_valid_count",
            "loss",
            (vc_h[0] - ref_vc as i32).abs() as f32,
            true,
            0.5,
        ));

        // All-ignored case.
        let dtgt_ig = upload_i32(&stream, &[IGNORE_INDEX; 6])?;
        let ddl_ig = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n_tok * vocab)?;
        let dloss_ig = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        let dvc_ig = DeviceBuf::<i32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Valid shapes for all-ignored CE test.
        unsafe {
            gpu.launch_chunked_ce_fwd_bwd(
                dlogits.ptr(),
                dtgt_ig.ptr(),
                n_tok,
                vocab,
                IGNORE_INDEX,
                0.05,
                1.0,
                ddl_ig.ptr(),
                Some(dloss_ig.ptr()),
                Some(dvc_ig.ptr()),
                None,
                None,
                None,
            )?;
        }
        let dl_ig_h = download_f32(&ddl_ig)?;
        let loss_ig_h = download_f32(&dloss_ig)?;
        let mut vc_ig_h = [0i32; 1];
        dvc_ig.download(&mut vc_ig_h)?;
        rows.push(SelfTestRow::from_slices(
            "cuda_ce_all_ignored",
            "loss",
            &dl_ig_h,
            &vec![0.0f32; dl_ig_h.len()],
            if loss_ig_h[0] == 0.0 && vc_ig_h[0] == 0 {
                TOL_FP32
            } else {
                0.0
            },
        ));
    }
    {
        let (r, d) = (8usize, 16usize);
        let pred = fill_uniform(&mut rng, r * d, 1.0);
        let tgt = fill_uniform(&mut rng, r * d, 1.0);
        let mask_b = [true, false, true, true, false, true, true, false];
        let mask_u: Vec<u8> = mask_b.iter().map(|&v| u8::from(v)).collect();
        let (ref_loss, ref_cos, ref_dp) = cosine_sst_fwd_bwd(
            &Tensor::from_vec(vec![r, d], pred.clone())?,
            &Tensor::from_vec(vec![r, d], tgt.clone())?,
            Some(&mask_b),
            2.5,
        );
        expected_sst_metric = ref_loss;
        let dp_in = upload_f32(&stream, &pred)?;
        let dt_in = upload_f32(&stream, &tgt)?;
        let dm = upload_u8(&stream, &mask_u)?;
        let dd_p = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let dloss = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        let dcos = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[r, d]` FP32 and `[r]` u8 mask.
        unsafe {
            gpu.launch_cosine_sst_fwd_bwd(
                dp_in.ptr(),
                dt_in.ptr(),
                Some(dm.ptr()),
                r,
                d,
                2.5,
                1e-8,
                dd_p.ptr(),
                Some(dloss.ptr()),
                Some(dcos.ptr()),
                Some(&gpu.metrics),
                Some(MetricSlot::PrefixLoss),
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_cosine_sst_loss",
            "loss",
            &download_f32(&dloss)?,
            &[ref_loss],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_cosine_sst_cos",
            "loss",
            &download_f32(&dcos)?,
            &[ref_cos],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_cosine_sst_grad",
            "loss",
            &download_f32(&dd_p)?,
            &ref_dp.data,
            TOL_FP32,
        ));

        let (ref_anc, ref_anc_g) = latent_anchor_fwd_bwd(
            &Tensor::from_vec(vec![r, d], pred.clone())?,
            &Tensor::from_vec(vec![r, d], tgt.clone())?,
        );
        let danc_l = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        let danc_g = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        // SAFETY: Buffers match `[r, d]` FP32.
        unsafe {
            gpu.launch_latent_anchor_fwd_bwd(
                dp_in.ptr(),
                dt_in.ptr(),
                r,
                d,
                1.0,
                1e-8,
                danc_g.ptr(),
                Some(danc_l.ptr()),
                None,
                None,
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_latent_anchor_loss",
            "loss",
            &download_f32(&danc_l)?,
            &[ref_anc],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_latent_anchor_grad",
            "loss",
            &download_f32(&danc_g)?,
            &ref_anc_g.data,
            TOL_FP32,
        ));
    }
    {
        let (n, d, slices, knots, t_max) = (12usize, 16usize, 10usize, 17usize, 3.0f32);
        let z = fill_uniform(&mut rng, n * d, 0.7);
        let dirs = fill_uniform(&mut rng, d * slices, 1.0);
        let mask_b = [
            true, true, false, true, true, true, false, true, true, false, true, true,
        ];
        let mask_u: Vec<u8> = mask_b.iter().map(|&v| u8::from(v)).collect();
        let (ref_sl, ref_sg) = sigreg_fwd_bwd(&z, n, d, Some(&mask_b), &dirs, slices, knots, t_max);
        let dz_in = upload_f32(&stream, &z)?;
        let ddirs = upload_f32(&stream, &dirs)?;
        let dm = upload_u8(&stream, &mask_u)?;
        let ddz = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n * d)?;
        let dl = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[n, d]`, `[d, slices]`, `[n]`.
        unsafe {
            gpu.launch_sigreg_epps_pulley_fwd_bwd(
                dz_in.ptr(),
                Some(dm.ptr()),
                ddirs.ptr(),
                n,
                d,
                slices,
                knots,
                t_max,
                1.0,
                ddz.ptr(),
                Some(dl.ptr()),
                None,
                None,
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_sigreg_loss",
            "loss",
            &download_f32(&dl)?,
            &[ref_sl],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_sigreg_grad",
            "loss",
            &download_f32(&ddz)?,
            &ref_sg,
            TOL_FP32,
        ));

        let (ref_vl, ref_vg) = vicreg_unif_fwd_bwd(&z, n, d, Some(&mask_b), 25.0, 25.0, 1.0);
        let ddz_v = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n * d)?;
        let dl_v = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[n, d]` FP32 and `[n]` u8 mask.
        unsafe {
            gpu.launch_vicreg_unif_fwd_bwd(
                dz_in.ptr(),
                Some(dm.ptr()),
                n,
                d,
                25.0,
                25.0,
                1.0,
                ddz_v.ptr(),
                Some(dl_v.ptr()),
                None,
                None,
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_vicreg_unif_loss",
            "loss",
            &download_f32(&dl_v)?,
            &[ref_vl],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_vicreg_unif_grad",
            "loss",
            &download_f32(&ddz_v)?,
            &ref_vg,
            TOL_FP32,
        ));
    }
    // Multi-tile + N > 512 subsampling + pre-existing `d_z` accumulation parity check.
    {
        let (n, d) = (600usize, 68usize);
        let z = fill_uniform(&mut rng, n * d, 0.5);
        let mask_b: Vec<bool> = (0..n).map(|i| i % 7 != 0).collect();
        let mask_u: Vec<u8> = mask_b.iter().map(|&v| u8::from(v)).collect();
        let d_z_init = fill_uniform(&mut rng, n * d, 0.25);
        let (ref_vl, ref_vg) = vicreg_unif_fwd_bwd(&z, n, d, Some(&mask_b), 0.35, 0.02, 0.15);
        let ref_vg_accum: Vec<f32> = d_z_init
            .iter()
            .zip(ref_vg.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let dz_in = upload_f32(&stream, &z)?;
        let dm = upload_u8(&stream, &mask_u)?;
        let ddz_v = upload_f32(&stream, &d_z_init)?;
        let dl_v = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[n, d]` FP32 and `[n]` u8 mask.
        unsafe {
            gpu.launch_vicreg_unif_fwd_bwd(
                dz_in.ptr(),
                Some(dm.ptr()),
                n,
                d,
                0.35,
                0.02,
                0.15,
                ddz_v.ptr(),
                Some(dl_v.ptr()),
                None,
                None,
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_vicreg_large_loss",
            "loss",
            &download_f32(&dl_v)?,
            &[ref_vl],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_vicreg_large_grad_accum",
            "loss",
            &download_f32(&ddz_v)?,
            &ref_vg_accum,
            TOL_FP32,
        ));
    }
    // Real-scale d=640, n=512 parity check for coalesced FP32 vicreg_tiled + 1-pass unif_bwd.
    {
        let (n, d) = (512usize, 640usize);
        let z = fill_uniform(&mut rng, n * d, 0.5);
        let mask_b: Vec<bool> = (0..n).map(|i| i % 11 != 0).collect();
        let mask_u: Vec<u8> = mask_b.iter().map(|&v| u8::from(v)).collect();
        let (ref_vl, ref_vg) = vicreg_unif_fwd_bwd(&z, n, d, Some(&mask_b), 0.40, 0.02, 0.15);
        let dz_in = upload_f32(&stream, &z)?;
        let dm = upload_u8(&stream, &mask_u)?;
        let ddz_v = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n * d)?;
        let dl_v = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[n, d]` FP32 and `[n]` u8 mask.
        unsafe {
            gpu.launch_vicreg_unif_fwd_bwd(
                dz_in.ptr(),
                Some(dm.ptr()),
                n,
                d,
                0.40,
                0.02,
                0.15,
                ddz_v.ptr(),
                Some(dl_v.ptr()),
                None,
                None,
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_vicreg_d640_loss",
            "loss",
            &download_f32(&dl_v)?,
            &[ref_vl],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_vicreg_d640_grad",
            "loss",
            &download_f32(&ddz_v)?,
            &ref_vg,
            TOL_FP32,
        ));
    }
    {
        let (b, max_len, m, d) = (4usize, 7usize, 4usize, 16usize);
        let z_ans = fill_uniform(&mut rng, b * max_len * d, 0.8);
        let lens_u = vec![7usize, 3, 5, 1];
        let lens_i = vec![7i32, 3, 5, 1];
        let ref_pool = adaptive_avg_pool1d_varlen_fwd(&z_ans, &lens_u, m, d);
        let dz_ans = upload_f32(&stream, &z_ans)?;
        let dlens = upload_i32(&stream, &lens_i)?;
        let dpool = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), b * m * d)?;
        // SAFETY: Buffers match `[b, max_len, d]`, `[b]`, `[b, m, d]`.
        unsafe {
            gpu.launch_adaptive_avg_pool1d_varlen_fwd(
                dz_ans.ptr(),
                dlens.ptr(),
                b,
                max_len,
                m,
                d,
                1e-6,
                dpool.ptr(),
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_adaptive_pool_fwd",
            "loss",
            &download_f32(&dpool)?,
            &ref_pool,
            TOL_FP32,
        ));

        let p_roll = fill_uniform(&mut rng, b * m * d, 0.8);
        let (ref_il, ref_ig) = infonce_fwd_bwd(&p_roll, &ref_pool, b, m, d, 0.07);
        expected_infonce_metric = ref_il;
        let dp_roll = upload_f32(&stream, &p_roll)?;
        let dd_p = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), b * m * d)?;
        let dl_i = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[b, m, d]` FP32.
        unsafe {
            gpu.launch_infonce_fwd_bwd(
                dp_roll.ptr(),
                dpool.ptr(),
                b,
                m,
                d,
                0.07,
                1e-12,
                1.0,
                dd_p.ptr(),
                Some(dl_i.ptr()),
                Some(&gpu.metrics),
                Some(MetricSlot::InfoNceLoss),
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_infonce_loss",
            "loss",
            &download_f32(&dl_i)?,
            &[ref_il],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_infonce_grad",
            "loss",
            &download_f32(&dd_p)?,
            &ref_ig,
            TOL_FP32,
        ));
    }
    {
        let m_host = gpu.metrics.read_host()?;
        let got = [
            m_host[MetricSlot::CeLoss as usize],
            m_host[MetricSlot::ValidTokens as usize],
            m_host[MetricSlot::PrefixLoss as usize],
            m_host[MetricSlot::InfoNceLoss as usize],
        ];
        let exp = [
            expected_ce_metric,
            4.0,
            expected_sst_metric,
            expected_infonce_metric,
        ];
        rows.push(SelfTestRow::from_slices(
            "cuda_metrics_dev_buf",
            "loss",
            &got,
            &exp,
            TOL_FP32,
        ));
    }

    // 8. Optimizer & EMA kernels.
    {
        let n = 64usize;
        let mut p = fill_uniform(&mut rng, n, 1.0);
        let mut g = fill_uniform(&mut rng, n, 2.0);
        let m_init = fill_uniform(&mut rng, n, 0.2);
        let v_init: Vec<f32> = fill_uniform(&mut rng, n, 0.2)
            .into_iter()
            .map(|v| v.abs() + 0.01)
            .collect();

        let dp = upload_f32(&stream, &p)?;
        let dp_bf16 = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), n)?;
        let dg = upload_f32(&stream, &g)?;
        let dm = upload_f32(&stream, &m_init)?;
        let dv = upload_f32(&stream, &v_init)?;
        let dnorm_sq = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;

        let mut g_slices = [g.as_mut_slice()];
        let ref_norm = clip_grad_norm(&mut g_slices, 1.0);
        let mut st = AdamWState {
            step: 3,
            steps: vec![3],
            meta: vec![ParamGroupMeta {
                lr_scale: 1.0,
                weight_decay: 0.1,
            }],
            m: vec![m_init.clone()],
            v: vec![v_init.clone()],
        };
        {
            let g_ref = [g.as_slice()];
            let mut p_mut = [p.as_mut_slice()];
            adamw_step(&mut p_mut, &g_ref, &mut st, 1.0, 1e-3);
        }

        // SAFETY: Buffers hold `n` elements (and 1 scalar for `dnorm_sq`).
        unsafe {
            gpu.launch_global_grad_norm_sq(dg.ptr(), n, dnorm_sq.ptr())?;
            gpu.launch_grad_clip_scale(dg.ptr(), n, dnorm_sq.ptr(), 1.0, 1e-6)?;
            gpu.launch_adamw_step_and_cast_bf16(
                dp.ptr(),
                Some(dp_bf16.ptr()),
                dg.ptr(),
                dm.ptr(),
                dv.ptr(),
                n,
                1e-3,
                0.9,
                0.95,
                1e-8,
                0.1,
                4,
            )?;
        }
        let nsq_h = download_f32(&dnorm_sq)?;
        rows.push(SelfTestRow::from_slices(
            "cuda_grad_norm_sq",
            "optim",
            &[nsq_h[0].sqrt()],
            &[ref_norm],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_grad_clip_scale",
            "optim",
            &download_f32(&dg)?,
            &g,
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_adamw_param_f32",
            "optim",
            &download_f32(&dp)?,
            &p,
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_adamw_m_f32",
            "optim",
            &download_f32(&dm)?,
            &st.m[0],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_adamw_v_f32",
            "optim",
            &download_f32(&dv)?,
            &st.v[0],
            TOL_FP32,
        ));
        let exp_bf16: Vec<f32> = p.iter().map(|&v| hp.quantize_f32(v)).collect();
        rows.push(SelfTestRow::from_slices(
            "cuda_adamw_shadow_bf16",
            "optim",
            &download_bf16(&dp_bf16)?,
            &exp_bf16,
            TOL_FP32,
        ));

        let mut tgt = fill_uniform(&mut rng, n, 1.0);
        let dtgt = upload_f32(&stream, &tgt)?;
        let dtgt_bf16 = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), n)?;
        ema_update_backbone(
            &[("w", p.as_slice())],
            &mut [("w", tgt.as_mut_slice())],
            0.99,
        );
        // SAFETY: Buffers hold `n` elements.
        unsafe {
            gpu.launch_ema_update(dp.ptr(), dtgt.ptr(), Some(dtgt_bf16.ptr()), n, 0.99)?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_ema_update_f32",
            "optim",
            &download_f32(&dtgt)?,
            &tgt,
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_ema_update_bf16",
            "optim",
            &download_bf16(&dtgt_bf16)?,
            &tgt,
            TOL_BF16_FWD,
        ));
    }

    // 8b. v0.2.0 CUDA kernel parity checks: Weak-SIGReg, PolarReg (dir/radial), ASM-Muon.
    {
        use crate::config::OptimizerKind;
        use crate::losses::polarreg::{
            POLAR_MAX_SAMPLES, chi_norm_quantiles, even_indices_capped, polarreg_dir_fwd_bwd,
            polarreg_radial_fwd_bwd, sphere_dot_quantiles,
        };
        use crate::losses::weak_sigreg::weak_sigreg_fwd_bwd;
        use crate::model::Param;
        use crate::model::cuda_model::{CudaHybridOptimizer, CudaParam};
        use crate::optim::muon::{HybridOptimizerState, MuonHyperparams};

        // Weak-SIGReg (pure FP32, S > D with valid_mask)
        let (n, d, s) = (40usize, 16usize, 48usize);
        let z = fill_uniform(&mut rng, n * d, 0.7);
        let dirs = fill_uniform(&mut rng, d * s, 1.0);
        let mask_b: Vec<bool> = (0..n).map(|i| i % 5 != 0).collect();
        let mask_u: Vec<u8> = mask_b.iter().map(|&v| u8::from(v)).collect();
        let (ref_wl, ref_wg) = weak_sigreg_fwd_bwd(&z, n, d, Some(&mask_b), &dirs, s);
        let dz_w = upload_f32(&stream, &z)?;
        let ddirs_w = upload_f32(&stream, &dirs)?;
        let dmask_w = upload_u8(&stream, &mask_u)?;
        let ddz_w = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n * d)?;
        let dl_w = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[n, d]`, `[d, s]`, `[n]`, `[1]`.
        unsafe {
            gpu.launch_weak_sigreg_fwd_bwd(
                dz_w.ptr(),
                Some(dmask_w.ptr()),
                ddirs_w.ptr(),
                n,
                d,
                s,
                1.0,
                ddz_w.ptr(),
                Some(dl_w.ptr()),
                None,
                None,
            )?;
        }
        let w_loss_diff = (download_f32(&dl_w)?[0] - ref_wl).abs();
        let w_grad_got = download_f32(&ddz_w)?;
        let w_grad_diff = w_grad_got
            .iter()
            .zip(ref_wg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let w_fin = w_loss_diff.is_finite() && w_grad_diff.is_finite();
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_weak_sigreg",
            "loss",
            w_loss_diff.max(w_grad_diff),
            w_fin,
            1e-4,
        ));

        // PolarReg directional (with valid_mask + near-zero norm row matching F.normalize)
        let (pn, pd) = (20usize, 16usize);
        let mut pz = fill_uniform(&mut rng, pn * pd, 0.8);
        for j in 0..pd {
            pz[3 * pd + j] = 0.0;
        }
        let pmask_b: Vec<bool> = (0..pn).map(|i| i % 4 != 1).collect();
        let valid_idx: Vec<usize> = pmask_b
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect();
        let sub_orig: Vec<i32> = even_indices_capped(valid_idx.len(), POLAR_MAX_SAMPLES)
            .into_iter()
            .map(|vr| valid_idx[vr] as i32)
            .collect();
        let pm = sub_orig.len();
        let q_dir = sphere_dot_quantiles(pm * (pm - 1) / 2, pd);
        let (ref_pdl, ref_pdg) = polarreg_dir_fwd_bwd(&pz, pn, pd, Some(&pmask_b));
        let dpz = upload_f32(&stream, &pz)?;
        let dsub = upload_i32(&stream, &sub_orig)?;
        let dqdir = upload_f32(&stream, &q_dir)?;
        let ddz_pd = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), pn * pd)?;
        let dl_pd = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[pn, pd]`, `[pm]`, `[pm*(pm-1)/2]`.
        unsafe {
            gpu.launch_polarreg_dir_fwd_bwd(
                dpz.ptr(),
                dsub.ptr(),
                dqdir.ptr(),
                pm,
                pd,
                1.0,
                ddz_pd.ptr(),
                Some(dl_pd.ptr()),
                None,
                None,
            )?;
        }
        let pd_loss_diff = (download_f32(&dl_pd)?[0] - ref_pdl).abs();
        let pd_grad_got = download_f32(&ddz_pd)?;
        let mut pd_nonzero_diff = 0.0f32;
        let mut pd_zero_rel_diff = 0.0f32;
        let mut pd_fin = pd_loss_diff.is_finite();
        for (idx, (&gpu_g, &cpu_g)) in pd_grad_got.iter().zip(ref_pdg.iter()).enumerate() {
            if !gpu_g.is_finite() || !cpu_g.is_finite() {
                pd_fin = false;
                continue;
            }
            if idx / pd == 3 {
                let denom = cpu_g.abs().max(gpu_g.abs()).max(1.0);
                pd_zero_rel_diff = pd_zero_rel_diff.max((gpu_g - cpu_g).abs() / denom);
            } else {
                pd_nonzero_diff = pd_nonzero_diff.max((gpu_g - cpu_g).abs());
            }
        }
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_polarreg_dir",
            "loss",
            pd_loss_diff.max(pd_nonzero_diff).max(pd_zero_rel_diff),
            pd_fin,
            1e-4,
        ));

        // PolarReg radial (valid_count > POLAR_MAX_SAMPLES with valid_mask)
        let rn = 650usize;
        let rnorms: Vec<f32> = fill_uniform(&mut rng, rn, 0.5)
            .into_iter()
            .map(|v| 0.5 + v.abs())
            .collect();
        let rmask_b: Vec<bool> = (0..rn).map(|i| i % 6 != 0).collect();
        let rvalid_idx: Vec<usize> = rmask_b
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect();
        let rsub_orig: Vec<i32> = even_indices_capped(rvalid_idx.len(), POLAR_MAX_SAMPLES)
            .into_iter()
            .map(|vr| rvalid_idx[vr] as i32)
            .collect();
        let rm = rsub_orig.len();
        let q_rad = chi_norm_quantiles(rm, pd);
        let (ref_prl, ref_prg) = polarreg_radial_fwd_bwd(&rnorms, rn, pd, Some(&rmask_b));
        let drn = upload_f32(&stream, &rnorms)?;
        let drsub = upload_i32(&stream, &rsub_orig)?;
        let dqrad = upload_f32(&stream, &q_rad)?;
        let ddr_pr = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), rn)?;
        let dl_pr = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[rn]`, `[rm]`, `[rm]`.
        unsafe {
            gpu.launch_polarreg_radial_fwd_bwd(
                drn.ptr(),
                drsub.ptr(),
                dqrad.ptr(),
                rm,
                1.0,
                ddr_pr.ptr(),
                Some(dl_pr.ptr()),
                None,
                None,
            )?;
        }
        let pr_loss_diff = (download_f32(&dl_pr)?[0] - ref_prl).abs();
        let pr_grad_got = download_f32(&ddr_pr)?;
        let pr_grad_diff = pr_grad_got
            .iter()
            .zip(ref_prg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let pr_fin = pr_loss_diff.is_finite() && pr_grad_diff.is_finite();
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_polarreg_radial",
            "loss",
            pr_loss_diff.max(pr_grad_diff),
            pr_fin,
            1e-4,
        ));

        // Hybrid ASM-Muon step (wide matrix rows<=cols, tall matrix rows>cols, and 1D AdamW norm)
        let mut w_wide = fill_uniform(&mut rng, 16 * 32, 0.2);
        let mut g_wide = fill_uniform(&mut rng, 16 * 32, 0.5);
        let mut w_tall = fill_uniform(&mut rng, 32 * 16, 0.2);
        let mut g_tall = fill_uniform(&mut rng, 32 * 16, 0.5);
        let mut w_norm = fill_uniform(&mut rng, 16, 0.5);
        let mut g_norm = fill_uniform(&mut rng, 16, 0.2);
        let named_shapes: [(&str, &[usize]); 3] = [
            ("blk.0.attn.q_proj", &[16, 32]),
            ("blk.0.mlp.up_proj", &[32, 16]),
            ("blk.0.attn_norm.weight", &[16]),
        ];
        let meta = vec![
            ParamGroupMeta {
                lr_scale: 1.0,
                weight_decay: 0.1,
            },
            ParamGroupMeta {
                lr_scale: 1.0,
                weight_decay: 0.1,
            },
            ParamGroupMeta {
                lr_scale: 1.0,
                weight_decay: 0.0,
            },
        ];
        let hp = MuonHyperparams {
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            theta_peak: 0.016,
            ..MuonHyperparams::default()
        };
        let p_wide_cpu = Param {
            name: "blk.0.attn.q_proj".to_string(),
            shape: vec![16, 32],
            data: w_wide.clone(),
            grad: vec![0.0; 16 * 32],
        };
        let p_tall_cpu = Param {
            name: "blk.0.mlp.up_proj".to_string(),
            shape: vec![32, 16],
            data: w_tall.clone(),
            grad: vec![0.0; 32 * 16],
        };
        let p_norm_cpu = Param {
            name: "blk.0.attn_norm.weight".to_string(),
            shape: vec![16],
            data: w_norm.clone(),
            grad: vec![0.0; 16],
        };
        let mut cp_wide = CudaParam::from_param(&gpu, &p_wide_cpu, true, true)?;
        let mut cp_tall = CudaParam::from_param(&gpu, &p_tall_cpu, true, true)?;
        let mut cp_norm = CudaParam::from_param(&gpu, &p_norm_cpu, false, true)?;
        cp_wide.grad_f32.as_mut().unwrap().upload(&g_wide)?;
        cp_tall.grad_f32.as_mut().unwrap().upload(&g_tall)?;
        cp_norm.grad_f32.as_mut().unwrap().upload(&g_norm)?;

        let mut h_cpu = HybridOptimizerState::new(
            &named_shapes,
            &[&w_wide, &w_tall, &w_norm],
            meta.clone(),
            OptimizerKind::AsmMuon,
            hp,
        );
        let mut h_gpu =
            CudaHybridOptimizer::new(&stream, &named_shapes, meta, OptimizerKind::AsmMuon, hp)?;

        {
            let mut ps: Vec<&mut [f32]> = vec![&mut w_wide, &mut w_tall, &mut w_norm];
            let mut gs: Vec<&mut [f32]> = vec![&mut g_wide, &mut g_tall, &mut g_norm];
            h_cpu.step_all(&mut ps, &mut gs, 1.0, 1e-3, 1.0)?;
        }
        {
            let mut cps: Vec<&mut CudaParam> = vec![&mut cp_wide, &mut cp_tall, &mut cp_norm];
            h_gpu.step_all(&mut gpu, &mut cps, 1.0, 1e-3, 1.0)?;
        }
        let g_w_wide = download_f32(&cp_wide.f32_master)?;
        let g_w_tall = download_f32(&cp_tall.f32_master)?;
        let g_w_norm = download_f32(&cp_norm.f32_master)?;
        let mut max_muon_diff = 0.0f32;
        for (&a, &b) in g_w_wide
            .iter()
            .zip(w_wide.iter())
            .chain(g_w_tall.iter().zip(w_tall.iter()))
            .chain(g_w_norm.iter().zip(w_norm.iter()))
        {
            max_muon_diff = max_muon_diff.max((a - b).abs());
        }
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_asm_muon_step",
            "optim",
            max_muon_diff,
            max_muon_diff.is_finite(),
            5e-3,
        ));

        // AF-Muon AdamW-Free checks (vocab finite-cap LMO + 1D/scalar/LoRA RMS + full mixed step).
        let (vocab_r, vocab_c) = (4usize, 16usize);
        let mut w_vocab = fill_uniform(&mut rng, vocab_r * vocab_c, 0.25);
        let mut g_vocab = vec![0.0f32; vocab_r * vocab_c];
        // Row 0: inactive zero row
        // Row 1: sparse saturated support (2 entries, 2 * 2.5^2 = 12.5 <= 16)
        g_vocab[vocab_c + 2] = 0.05;
        g_vocab[vocab_c + 11] = -3.0;
        // Row 2: spiky interior bisection row
        for j in 0..vocab_c {
            g_vocab[2 * vocab_c + j] = if j == 0 {
                12.0
            } else if j == 1 {
                -7.0
            } else {
                0.2 * ((j as f32) * 0.37).sin()
            };
        }
        // Row 3: dense uncapped RMS row
        for j in 0..vocab_c {
            g_vocab[3 * vocab_c + j] = if j % 2 == 0 { 0.5 } else { -0.5 };
        }
        let mut w_af_1d = fill_uniform(&mut rng, 16, 0.5);
        let mut g_af_1d = fill_uniform(&mut rng, 16, 0.5);
        let mut w_af_scalar = vec![0.3f32];
        let mut g_af_scalar = vec![-1.2f32];
        let mut w_af_lora = fill_uniform(&mut rng, 16, 0.1);
        let mut g_af_lora = fill_uniform(&mut rng, 16, 0.3);
        let mut w_af_2d = fill_uniform(&mut rng, 16 * 16, 0.2);
        let mut g_af_2d = fill_uniform(&mut rng, 16 * 16, 0.5);

        let af_shapes = [
            ("tok_emb.weight", &[vocab_r, vocab_c][..]),
            ("blk.0.attn.q_proj.weight", &[16usize, 16usize][..]),
            ("blk.0.attn_norm.weight", &[16usize][..]),
            ("latent_in_proj.alpha", &[1usize][..]),
            ("blk.0.attn.q_proj.lora_a", &[4usize, 4usize][..]),
        ];
        let af_meta = vec![
            ParamGroupMeta {
                lr_scale: 1.0,
                weight_decay: 0.05,
            };
            5
        ];
        let af_hp = MuonHyperparams {
            momentum: 0.9,
            nesterov: true,
            ns_steps: 3,
            theta_peak: 0.016,
            af_cap: 2.5,
            af_eps: 1e-8,
            af_aux_lr_scale: 1.0,
        };

        let mut cp_vocab = CudaParam::from_param(
            &gpu,
            &Param {
                name: "tok_emb.weight".to_string(),
                shape: vec![vocab_r, vocab_c],
                data: w_vocab.clone(),
                grad: vec![0.0; vocab_r * vocab_c],
            },
            true,
            true,
        )?;
        let mut cp_af_2d = CudaParam::from_param(
            &gpu,
            &Param {
                name: "blk.0.attn.q_proj.weight".to_string(),
                shape: vec![16, 16],
                data: w_af_2d.clone(),
                grad: vec![0.0; 16 * 16],
            },
            true,
            true,
        )?;
        let mut cp_af_1d = CudaParam::from_param(
            &gpu,
            &Param {
                name: "blk.0.attn_norm.weight".to_string(),
                shape: vec![16],
                data: w_af_1d.clone(),
                grad: vec![0.0; 16],
            },
            false,
            true,
        )?;
        let mut cp_af_scalar = CudaParam::from_param(
            &gpu,
            &Param {
                name: "latent_in_proj.alpha".to_string(),
                shape: vec![1],
                data: w_af_scalar.clone(),
                grad: vec![0.0; 1],
            },
            false,
            true,
        )?;
        let mut cp_af_lora = CudaParam::from_param(
            &gpu,
            &Param {
                name: "blk.0.attn.q_proj.lora_a".to_string(),
                shape: vec![4, 4],
                data: w_af_lora.clone(),
                grad: vec![0.0; 16],
            },
            false,
            true,
        )?;
        cp_vocab.grad_f32.as_mut().unwrap().upload(&g_vocab)?;
        cp_af_2d.grad_f32.as_mut().unwrap().upload(&g_af_2d)?;
        cp_af_1d.grad_f32.as_mut().unwrap().upload(&g_af_1d)?;
        cp_af_scalar
            .grad_f32
            .as_mut()
            .unwrap()
            .upload(&g_af_scalar)?;
        cp_af_lora.grad_f32.as_mut().unwrap().upload(&g_af_lora)?;

        let mut af_cpu = HybridOptimizerState::new(
            &af_shapes,
            &[&w_vocab, &w_af_2d, &w_af_1d, &w_af_scalar, &w_af_lora],
            af_meta.clone(),
            OptimizerKind::AfMuon,
            af_hp,
        );
        let mut af_gpu =
            CudaHybridOptimizer::new(&stream, &af_shapes, af_meta, OptimizerKind::AfMuon, af_hp)?;
        let zero_adamw = af_gpu.adamw_m.iter().all(Option::is_none)
            && af_gpu.adamw_v.iter().all(Option::is_none);

        {
            let mut ps: Vec<&mut [f32]> = vec![
                &mut w_vocab,
                &mut w_af_2d,
                &mut w_af_1d,
                &mut w_af_scalar,
                &mut w_af_lora,
            ];
            let mut gs: Vec<&mut [f32]> = vec![
                &mut g_vocab,
                &mut g_af_2d,
                &mut g_af_1d,
                &mut g_af_scalar,
                &mut g_af_lora,
            ];
            af_cpu.step_all(&mut ps, &mut gs, 1.0, 1e-3, 1.0)?;
        }
        {
            let mut cps: Vec<&mut CudaParam> = vec![
                &mut cp_vocab,
                &mut cp_af_2d,
                &mut cp_af_1d,
                &mut cp_af_scalar,
                &mut cp_af_lora,
            ];
            af_gpu.step_all(&mut gpu, &mut cps, 1.0, 1e-3, 1.0)?;
        }

        let g_wv = download_f32(&cp_vocab.f32_master)?;
        let g_w2 = download_f32(&cp_af_2d.f32_master)?;
        let g_w1 = download_f32(&cp_af_1d.f32_master)?;
        let g_ws = download_f32(&cp_af_scalar.f32_master)?;
        let g_wl = download_f32(&cp_af_lora.f32_master)?;

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let vocab_diff = max_diff(&g_wv, &w_vocab);
        let rms1d_diff = max_diff(&g_w1, &w_af_1d)
            .max(max_diff(&g_ws, &w_af_scalar))
            .max(max_diff(&g_wl, &w_af_lora));
        let full_diff = vocab_diff.max(rms1d_diff).max(max_diff(&g_w2, &w_af_2d));

        rows.push(SelfTestRow::from_finite_diff(
            "cuda_af_muon_vocab_lmo",
            "optim",
            vocab_diff,
            vocab_diff.is_finite(),
            5e-3,
        ));
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_af_muon_rms1d",
            "optim",
            rms1d_diff,
            rms1d_diff.is_finite(),
            5e-3,
        ));
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_af_muon_full_step",
            "optim",
            full_diff,
            zero_adamw && full_diff.is_finite(),
            5e-3,
        ));
    }

    // 9. Device glue kernel smoke/parity checks (all 14 kernels).
    {
        let n = 48usize;
        let a = fill_uniform(&mut rng, n, 1.0);
        let b = fill_uniform(&mut rng, n, 1.0);
        let da_f32 = upload_f32(&stream, &a)?;
        let da_bf16 = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), n)?;
        let db_bf16 = upload_bf16(&stream, &b)?;
        let db_f32 = upload_f32(&stream, &b)?;
        let dout_bf16 = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), n)?;
        let dout_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n)?;
        let dround_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n)?;
        // SAFETY: All buffers hold `n` elements.
        unsafe {
            gpu.launch_f32_to_bf16(da_f32.ptr(), n, da_bf16.ptr())?;
            gpu.launch_bf16_to_f32(da_bf16.ptr(), n, dround_f32.ptr())?;
            gpu.launch_add_bf16(da_bf16.ptr(), db_bf16.ptr(), n, dout_bf16.ptr())?;
            gpu.launch_add_scaled_f32_to_bf16(
                dout_bf16.ptr(),
                db_f32.ptr(),
                -0.5,
                n,
                dout_bf16.ptr(),
            )?;
            gpu.launch_add_scaled_f32(dout_f32.ptr(), da_f32.ptr(), 2.0, n)?;
        }
        let exp_cast: Vec<f32> = a.iter().map(|&v| hp.quantize_f32(v)).collect();
        rows.push(SelfTestRow::from_slices(
            "cuda_glue_cast_roundtrip",
            "op",
            &download_f32(&dround_f32)?,
            &exp_cast,
            TOL_FP32,
        ));
        let exp_add_s: Vec<f32> = a.iter().map(|&v| 2.0 * v).collect();
        rows.push(SelfTestRow::from_slices(
            "cuda_glue_add_scaled_f32",
            "op",
            &download_f32(&dout_f32)?,
            &exp_add_s,
            TOL_FP32,
        ));
        let exp_add_bf16: Vec<f32> = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                hp.quantize_f32(hp.quantize_f32(hp.quantize_f32(x) + hp.quantize_f32(y)) - 0.5 * y)
            })
            .collect();
        rows.push(SelfTestRow::from_slices(
            "cuda_glue_add_bf16_scaled",
            "op",
            &download_bf16(&dout_bf16)?,
            &exp_add_bf16,
            TOL_BF16_FWD,
        ));

        let (bs, t, h, hd) = (2usize, 3usize, 2usize, 4usize);
        let total = bs * t * h * hd;
        let bshd = fill_uniform(&mut rng, total, 1.0);
        let d_bshd = upload_bf16(&stream, &bshd)?;
        let d_bhsd = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), total)?;
        let d_back = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), total)?;
        // SAFETY: Buffers hold `bs * t * h * hd` BF16 elements.
        unsafe {
            gpu.launch_bshd_to_bhsd_bf16(d_bshd.ptr(), bs, t, h, hd, d_bhsd.ptr())?;
            gpu.launch_bhsd_to_bshd_bf16(d_bhsd.ptr(), bs, h, t, hd, d_back.ptr())?;
        }
        let exp_bshd: Vec<f32> = bshd.iter().map(|&v| hp.quantize_f32(v)).collect();
        rows.push(SelfTestRow::from_slices(
            "cuda_glue_bshd_bhsd_roundtrip",
            "op",
            &download_bf16(&d_back)?,
            &exp_bshd,
            TOL_FP32,
        ));

        let (cap, vlen) = (5usize, 3usize);
        let kv_src = fill_uniform(&mut rng, bs * h * cap * hd, 1.0);
        let d_kv_src = upload_f32(&stream, &kv_src)?;
        let d_kv_dst = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), bs * h * cap * hd)?;
        let d_rlens = upload_i32(&stream, &[3i32, 2i32])?;
        let d_sliced = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), bs * vlen * h * hd)?;
        // SAFETY: Buffers match `[bs, h, cap, hd]` / `[bs, vlen, h*hd]`.
        unsafe {
            gpu.launch_accumulate_kv_prefix_f32(
                d_kv_dst.ptr(),
                d_kv_src.ptr(),
                bs,
                h,
                cap,
                cap,
                vlen,
                hd,
                Some(d_rlens.ptr()),
            )?;
            gpu.launch_bhsd_f32_to_bshd_bf16(
                d_kv_dst.ptr(),
                bs,
                h,
                cap,
                vlen,
                hd,
                Some(d_rlens.ptr()),
                d_sliced.ptr(),
            )?;
        }
        let sliced_h = download_bf16(&d_sliced)?;
        let row_lens_h = [3usize, 2usize];
        let mut exp_sliced = vec![0.0f32; bs * vlen * h * hd];
        for (bi, &row_len) in row_lens_h.iter().enumerate().take(bs) {
            let limit = row_len.min(vlen);
            for hi in 0..h {
                for ti in 0..limit {
                    for di in 0..hd {
                        let src_idx = ((bi * h + hi) * cap + ti) * hd + di;
                        let dst_idx = (bi * vlen + ti) * (h * hd) + hi * hd + di;
                        exp_sliced[dst_idx] = hp.quantize_f32(kv_src[src_idx]);
                    }
                }
            }
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_glue_kv_prefix_slice",
            "op",
            &sliced_h,
            &exp_sliced,
            TOL_FP32,
        ));

        let d_pref = upload_bf16(&stream, &bshd)?;
        let d_t0s = upload_i32(&stream, &[2i32, 3i32])?;
        let d_zcur = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), bs * h * hd)?;
        let d_dpref = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), bs * t * h * hd)?;
        // SAFETY: Buffers match `[bs, t, h*hd]` and `[bs, h*hd]`.
        unsafe {
            gpu.launch_gather_prefix_last_bf16(
                d_pref.ptr(),
                d_t0s.ptr(),
                bs,
                t,
                h * hd,
                d_zcur.ptr(),
            )?;
            gpu.launch_scatter_add_prefix_last_bf16(
                d_zcur.ptr(),
                d_t0s.ptr(),
                bs,
                t,
                h * hd,
                d_dpref.ptr(),
            )?;
        }
        let dpref_h = download_bf16(&d_dpref)?;
        let zcur_h = download_bf16(&d_zcur)?;
        let d_w = h * hd;
        let t0s_h = [2usize, 3usize];
        let mut exp_zcur = vec![0.0f32; bs * d_w];
        let mut exp_dpref = vec![0.0f32; bs * t * d_w];
        for (bi, &t0) in t0s_h.iter().enumerate().take(bs) {
            let pos = t0 - 1;
            let src_off = (bi * t + pos) * d_w;
            let z_off = bi * d_w;
            for j in 0..d_w {
                let v = hp.quantize_f32(bshd[src_off + j]);
                exp_zcur[z_off + j] = v;
                exp_dpref[src_off + j] = v;
            }
        }
        let (zg_err, zg_fin) = max_abs_diff_slice(&zcur_h, &exp_zcur);
        let (dp_err, dp_fin) = max_abs_diff_slice(&dpref_h, &exp_dpref);
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_glue_gather_scatter_last",
            "op",
            zg_err.max(dp_err),
            zg_fin && dp_fin,
            TOL_FP32,
        ));

        let pm_h = [1u8, 0, 1, 1, 0, 0];
        let d_xdrop = upload_bf16(&stream, &bshd)?;
        let d_xdrop2 = upload_bf16(&stream, &bshd)?;
        let d_pm = upload_u8(&stream, &pm_h)?;
        let d_dm = DeviceBuf::<u8>::alloc_zeroed(Rc::clone(&stream), bs * t)?;
        let d_dm2 = DeviceBuf::<u8>::alloc_zeroed(Rc::clone(&stream), bs * t)?;
        // SAFETY: Buffers match `[bs * t, d_w]` and `[bs * t]`.
        unsafe {
            gpu.launch_context_dropout_bf16(
                d_xdrop.ptr(),
                Some(d_pm.ptr()),
                None,
                Some(d_dm.ptr()),
                bs,
                t,
                d_w,
                0.5,
                42,
                1,
                0,
            )?;
            gpu.launch_context_dropout_bf16(
                d_xdrop2.ptr(),
                Some(d_pm.ptr()),
                None,
                Some(d_dm2.ptr()),
                bs,
                t,
                d_w,
                0.5,
                42,
                1,
                0,
            )?;
        }
        let xdrop_h = download_bf16(&d_xdrop)?;
        let xdrop2_h = download_bf16(&d_xdrop2)?;
        let mut dm_h = vec![0u8; bs * t];
        let mut dm2_h = vec![0u8; bs * t];
        d_dm.download(&mut dm_h)?;
        d_dm2.download(&mut dm2_h)?;
        let mut drop_ok = all_finite(&xdrop_h) && dm_h == dm2_h && xdrop_h == xdrop2_h;
        let mut drop_max_err = 0.0f32;
        for idx in 0..(bs * t) {
            let off = idx * d_w;
            if pm_h[idx] == 0 {
                if dm_h[idx] != 0 {
                    drop_ok = false;
                }
                let (err, fin) =
                    max_abs_diff_slice(&xdrop_h[off..off + d_w], &exp_bshd[off..off + d_w]);
                drop_ok &= fin;
                drop_max_err = drop_max_err.max(err);
            } else if dm_h[idx] != 0 {
                for &v in &xdrop_h[off..off + d_w] {
                    drop_max_err = drop_max_err.max(v.abs());
                }
            } else {
                let (err, fin) =
                    max_abs_diff_slice(&xdrop_h[off..off + d_w], &exp_bshd[off..off + d_w]);
                drop_ok &= fin;
                drop_max_err = drop_max_err.max(err);
            }
        }
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_glue_context_dropout",
            "op",
            drop_max_err,
            drop_ok,
            TOL_FP32,
        ));

        let (m_s, dim_s) = (2usize, 4usize);
        let z_mid = fill_uniform(&mut rng, bs * m_s * dim_s, 1.0);
        let p_ro = fill_uniform(&mut rng, bs * m_s * dim_s, 1.0);
        let d_zm = upload_bf16(&stream, &z_mid)?;
        let d_pr = upload_bf16(&stream, &p_ro)?;
        let d_packed = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), bs * 2 * m_s * dim_s)?;
        let d_packed_f32 =
            DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), bs * 2 * m_s * dim_s)?;
        let d_um = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), bs * m_s * dim_s)?;
        let d_up = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), bs * m_s * dim_s)?;
        // SAFETY: Buffers match `[bs, m_s, dim_s]` and `[bs, 2*m_s, dim_s]`.
        unsafe {
            gpu.launch_pack_multilayer_bf16(
                d_zm.ptr(),
                d_pr.ptr(),
                bs,
                m_s,
                dim_s,
                d_packed.ptr(),
            )?;
            gpu.launch_bf16_to_f32(d_packed.ptr(), bs * 2 * m_s * dim_s, d_packed_f32.ptr())?;
            gpu.launch_unpack_multilayer_grad(
                d_packed_f32.ptr(),
                bs,
                m_s,
                dim_s,
                d_um.ptr(),
                d_up.ptr(),
            )?;
        }
        let exp_zm: Vec<f32> = z_mid.iter().map(|&v| hp.quantize_f32(v)).collect();
        let exp_pr: Vec<f32> = p_ro.iter().map(|&v| hp.quantize_f32(v)).collect();
        let (dm_err, fm) = max_abs_diff_slice(&download_f32(&d_um)?, &exp_zm);
        let (dp_err, fp) = max_abs_diff_slice(&download_f32(&d_up)?, &exp_pr);
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_glue_pack_unpack_ml",
            "op",
            dm_err.max(dp_err),
            fm && fp,
            TOL_FP32,
        ));
    }

    // 10. Review Focus #5 Stress Cases on GPU.
    {
        let (r, d) = (2usize, 16usize);
        let mut x = vec![0.0f32; r * d];
        for (j, slot) in x.iter_mut().enumerate().take(d) {
            *slot = 1e-8f32 * ((j + 1) as f32);
        }
        let w = vec![1.0f32; d];
        let (hn_eps, d_out_scale) = if hp.is_fp16() {
            // Keep HybridNorm backward magnitude safely inside FP16 range (max 65504) on sm_75.
            (1e-3f32, 1e-2f32)
        } else {
            (eps, 0.5f32)
        };
        let d_out = fill_uniform(&mut rng, r * d, d_out_scale);
        let dx_in = upload_bf16(&stream, &x)?;
        let dw_in = upload_f32(&stream, &w)?;
        let dd_out = upload_bf16(&stream, &d_out)?;
        let dout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let dro = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let dinv = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r)?;
        let dln = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), r)?;
        let ddx = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), r * d)?;
        let ddw = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), d)?;
        // SAFETY: Buffers match `[r, d]`, `[d]`, `[r]`.
        unsafe {
            gpu.launch_hybridnorm_fwd(
                dx_in.ptr(),
                dw_in.ptr(),
                r,
                d,
                hn_eps,
                dout.ptr(),
                dro.ptr(),
                dinv.ptr(),
                dln.ptr(),
            )?;
            gpu.launch_hybridnorm_bwd(
                dd_out.ptr(),
                dx_in.ptr(),
                dw_in.ptr(),
                dro.ptr(),
                dinv.ptr(),
                dln.ptr(),
                r,
                d,
                hn_eps,
                ddx.ptr(),
                ddw.ptr(),
            )?;
        }
        let x_q: Vec<f32> = x.iter().map(|&v| hp.quantize_f32(v)).collect();
        let d_out_q: Vec<f32> = d_out.iter().map(|&v| hp.quantize_f32(v)).collect();
        let mut ref_out = vec![0.0f32; r * d];
        let mut ref_ro = vec![0.0f32; r * d];
        let mut ref_inv = vec![0.0f32; r];
        let mut ref_ln = vec![0.0f32; r];
        let mut ref_dx = vec![0.0f32; r * d];
        let mut ref_dw = vec![0.0f32; d];
        cpu.hybridnorm_fwd(
            &x_q,
            &w,
            r,
            d,
            hn_eps,
            &mut ref_out,
            &mut ref_ro,
            &mut ref_inv,
            &mut ref_ln,
        )?;
        cpu.hybridnorm_bwd(
            &d_out_q,
            &x_q,
            &w,
            &ref_ro,
            &ref_inv,
            &ref_ln,
            r,
            d,
            hn_eps,
            &mut ref_dx,
            &mut ref_dw,
        )?;
        let out_h = download_bf16(&dout)?;
        let ro_h = download_f32(&dro)?;
        let inv_h = download_f32(&dinv)?;
        let ln_h = download_f32(&dln)?;
        let dx_h = download_bf16(&ddx)?;
        let dw_h = download_f32(&ddw)?;
        // BF16 outputs on near-zero/exact-zero rows reach ~5e8 (BF16 ULP ~4e6), so check
        // relative error against CPU ref alongside strict FP32 checks on FP32 buffers.
        let mut dx_rel_err = 0.0f32;
        let mut dx_fin = dx_h.len() == ref_dx.len();
        if dx_fin {
            for (&a, &b) in dx_h.iter().zip(ref_dx.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    dx_fin = false;
                    dx_rel_err = f32::INFINITY;
                    break;
                }
                dx_rel_err = dx_rel_err.max((a - b).abs() / b.abs().max(1.0));
            }
        }
        let mut inv_rel_err = 0.0f32;
        let mut inv_fin = inv_h.len() == ref_inv.len();
        if inv_fin {
            for (&a, &b) in inv_h.iter().zip(ref_inv.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    inv_fin = false;
                    inv_rel_err = f32::INFINITY;
                    break;
                }
                inv_rel_err = inv_rel_err.max((a - b).abs() / b.abs().max(1.0));
            }
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_hybridnorm_zero_out",
            "stress",
            &out_h,
            &ref_out,
            TOL_BF16_FWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_hybridnorm_zero_ro",
            "stress",
            &ro_h,
            &ref_ro,
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_stress_hybridnorm_zero_inv",
            "stress",
            inv_rel_err,
            inv_fin,
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_hybridnorm_zero_ln",
            "stress",
            &ln_h,
            &ref_ln,
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_stress_hybridnorm_zero_dx",
            "stress",
            dx_rel_err,
            dx_fin,
            TOL_BF16_BWD,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_hybridnorm_zero_dw",
            "stress",
            &dw_h,
            &ref_dw,
            TOL_FP32,
        ));
    }
    {
        let (n_tok, vocab) = (4usize, 32usize);
        let mut logits = vec![-80.0f32; n_tok * vocab];
        logits[0] = 80.0;
        logits[vocab + 7] = 80.0;
        logits[2 * vocab + 3] = 80.0;
        logits[3 * vocab + 31] = 80.0;
        let targets = vec![0i32, 0, IGNORE_INDEX, 31];
        let (ref_loss, _ref_vc, ref_dl) =
            chunked_cross_entropy_fwd_bwd(&logits, &targets, vocab, 0.05, 2);
        let dlogits = upload_f32(&stream, &logits)?;
        let dtgt = upload_i32(&stream, &targets)?;
        let ddl = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n_tok * vocab)?;
        let dloss = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[n_tok, vocab]` FP32 and `[n_tok]` i32.
        unsafe {
            gpu.launch_chunked_ce_fwd_bwd(
                dlogits.ptr(),
                dtgt.ptr(),
                n_tok,
                vocab,
                IGNORE_INDEX,
                0.05,
                1.0,
                ddl.ptr(),
                Some(dloss.ptr()),
                None,
                None,
                None,
                None,
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_ce_pm80_loss",
            "stress",
            &download_f32(&dloss)?,
            &[ref_loss],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_ce_pm80_grad",
            "stress",
            &download_f32(&ddl)?,
            &ref_dl,
            TOL_FP32,
        ));
    }
    {
        let (n, d) = (8usize, 16usize);
        let mut z_same = vec![0.0f32; n * d];
        for r in 0..n {
            z_same[r * d] = 1.0;
        }
        let z_zero = vec![0.0f32; n * d];
        let dirs = fill_uniform(&mut rng, d * 8, 1.0);
        let (ref_sl, ref_sg) = sigreg_fwd_bwd(&z_same, n, d, None, &dirs, 8, 17, 3.0);
        let (ref_vl, ref_vg) = vicreg_unif_fwd_bwd(&z_same, n, d, None, 25.0, 25.0, 1.5);
        let (ref_zl, ref_zg) = vicreg_unif_fwd_bwd(&z_zero, n, d, None, 25.0, 25.0, 1.5);

        let dz_s = upload_f32(&stream, &z_same)?;
        let dz_z = upload_f32(&stream, &z_zero)?;
        let ddirs = upload_f32(&stream, &dirs)?;
        let dg_s = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n * d)?;
        let dl_s = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        let dg_v = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n * d)?;
        let dl_v = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        let dg_vz = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), n * d)?;
        let dl_vz = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        // SAFETY: Buffers match `[n, d]` and `[d, 8]`.
        unsafe {
            gpu.launch_sigreg_epps_pulley_fwd_bwd(
                dz_s.ptr(),
                None,
                ddirs.ptr(),
                n,
                d,
                8,
                17,
                3.0,
                1.0,
                dg_s.ptr(),
                Some(dl_s.ptr()),
                None,
                None,
            )?;
            gpu.launch_vicreg_unif_fwd_bwd(
                dz_s.ptr(),
                None,
                n,
                d,
                25.0,
                25.0,
                1.5,
                dg_v.ptr(),
                Some(dl_v.ptr()),
                None,
                None,
            )?;
            gpu.launch_vicreg_unif_fwd_bwd(
                dz_z.ptr(),
                None,
                n,
                d,
                25.0,
                25.0,
                1.5,
                dg_vz.ptr(),
                Some(dl_vz.ptr()),
                None,
                None,
            )?;
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_sigreg_collapsed",
            "stress",
            &download_f32(&dl_s)?,
            &[ref_sl],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_sigreg_collapsed_g",
            "stress",
            &download_f32(&dg_s)?,
            &ref_sg,
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_vicreg_collapsed",
            "stress",
            &download_f32(&dl_v)?,
            &[ref_vl],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_vicreg_collapsed_g",
            "stress",
            &download_f32(&dg_v)?,
            &ref_vg,
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_vicreg_zero",
            "stress",
            &download_f32(&dl_vz)?,
            &[ref_zl],
            TOL_FP32,
        ));
        rows.push(SelfTestRow::from_slices(
            "cuda_stress_vicreg_zero_g",
            "stress",
            &download_f32(&dg_vz)?,
            &ref_zg,
            TOL_FP32,
        ));
    }

    // 10d. New device glue kernels added for GPU-resident model loops.
    {
        let (bs, h, cap, hd) = (2usize, 2usize, 6usize, 8usize);
        let d_w = h * hd;
        let kv_f32 = fill_uniform(&mut rng, bs * h * cap * hd, 1.0);
        let d_kv = upload_f32(&stream, &kv_f32)?;
        let d_pos = upload_i32(&stream, &[3i32, 0i32])?;
        let d_act = upload_i32(&stream, &[1i32, 0i32])?;
        let d_out_kv = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), bs * d_w)?;
        // SAFETY: Buffers match `[bs, h, cap, hd]` FP32 and `[bs, h, hd]` BF16.
        unsafe {
            gpu.launch_gather_kv_pos_f32_to_bf16(
                d_kv.ptr(),
                d_pos.ptr(),
                Some(d_act.ptr()),
                bs,
                h,
                cap,
                hd,
                d_out_kv.ptr(),
            )?;
        }
        let mut exp_kv = vec![0.0f32; bs * d_w];
        for hi in 0..h {
            for di in 0..hd {
                let src_idx = (hi * cap + 3) * hd + di;
                exp_kv[hi * hd + di] = hp.quantize_f32(kv_f32[src_idx]);
            }
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_glue_gather_kv_pos",
            "op",
            &download_bf16(&d_out_kv)?,
            &exp_kv,
            TOL_FP32,
        ));

        let t_max = 4usize;
        let pref = fill_uniform(&mut rng, bs * t_max * d_w, 1.0);
        let d_pref = upload_bf16(&stream, &pref)?;
        let d_lens = upload_i32(&stream, &[3i32, 2i32])?;
        // SAFETY: Buffers match `[bs, t_max, d_w]` BF16 and `[bs]` i32.
        unsafe {
            gpu.launch_mask_prefix_rows_bf16(d_pref.ptr(), d_lens.ptr(), bs, t_max, d_w)?;
        }
        let mut exp_pref = vec![0.0f32; bs * t_max * d_w];
        let lens_h = [3usize, 2usize];
        for (bi, &len) in lens_h.iter().enumerate().take(bs) {
            for ti in 0..len {
                for j in 0..d_w {
                    let idx = (bi * t_max + ti) * d_w + j;
                    exp_pref[idx] = hp.quantize_f32(pref[idx]);
                }
            }
        }
        rows.push(SelfTestRow::from_slices(
            "cuda_glue_mask_prefix_rows",
            "op",
            &download_bf16(&d_pref)?,
            &exp_pref,
            TOL_FP32,
        ));

        let row_vec = fill_uniform(&mut rng, bs * d_w, 1.0);
        let d_rb = upload_bf16(&stream, &row_vec)?;
        let d_rf = upload_f32(&stream, &row_vec)?;
        let d_alpha = upload_f32(&stream, &[0.75f32])?;
        let d_dot = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), 1)?;
        let d_scaled = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), bs * d_w)?;
        // SAFETY: Buffers match `[bs, d_w]` and 1-element scalar buffers.
        unsafe {
            gpu.launch_mask_active_rows_bf16(d_rb.ptr(), d_act.ptr(), bs, d_w)?;
            gpu.launch_mask_active_rows_f32(d_rf.ptr(), d_act.ptr(), bs, d_w)?;
            gpu.launch_scale_by_f32_ptr_bf16(d_rb.ptr(), d_alpha.ptr(), bs * d_w, d_scaled.ptr())?;
            gpu.launch_dot_bf16_accum_f32(d_rb.ptr(), d_scaled.ptr(), bs * d_w, d_dot.ptr())?;
        }
        let mut exp_rf = vec![0.0f32; bs * d_w];
        let mut exp_sc = vec![0.0f32; bs * d_w];
        let mut exp_dot = 0.0f64;
        for j in 0..d_w {
            let v_q = hp.quantize_f32(row_vec[j]);
            let s_q = hp.quantize_f32(v_q * 0.75);
            exp_rf[j] = row_vec[j];
            exp_sc[j] = s_q;
            exp_dot += (v_q as f64) * (s_q as f64);
        }
        let (me1, mf1) = max_abs_diff_slice(&download_f32(&d_rf)?, &exp_rf);
        let (me2, mf2) = max_abs_diff_slice(&download_bf16(&d_scaled)?, &exp_sc);
        let (me3, mf3) = max_abs_diff_slice(&download_f32(&d_dot)?, &[exp_dot as f32]);
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_glue_mask_scale_dot",
            "op",
            me1.max(me2).max(me3),
            mf1 && mf2 && mf3,
            TOL_FP32,
        ));

        let m_steps = 3usize;
        let d_roll_bf16 = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), bs * m_steps * d_w)?;
        let d_roll_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), bs * m_steps * d_w)?;
        let d_step_dst = upload_bf16(&stream, &row_vec)?;
        let d_offs_sh = upload_i32(&stream, &[1i32, 0i32])?;
        let d_lens_sh = upload_i32(&stream, &[2i32, 1i32])?;
        let d_shifted = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), bs * m_steps * d_w)?;
        let d_pref_full = upload_bf16(&stream, &pref)?;
        // SAFETY: Buffers match `[bs, m_steps, d_w]` and `[bs, t_max, d_w]`.
        unsafe {
            gpu.launch_scatter_rollout_step_bf16(
                d_rb.ptr(),
                d_act.ptr(),
                bs,
                m_steps,
                1,
                d_w,
                d_roll_bf16.ptr(),
            )?;
            gpu.launch_bf16_to_f32(d_roll_bf16.ptr(), bs * m_steps * d_w, d_roll_f32.ptr())?;
            gpu.launch_gather_add_rollout_step_f32_to_bf16(
                d_roll_f32.ptr(),
                d_act.ptr(),
                bs,
                m_steps,
                1,
                d_w,
                d_step_dst.ptr(),
            )?;
            gpu.launch_build_shifted_targets_f32(
                d_pref_full.ptr(),
                d_offs_sh.ptr(),
                d_lens_sh.ptr(),
                bs,
                t_max,
                m_steps,
                d_w,
                d_shifted.ptr(),
            )?;
        }
        let mut exp_step_dst = vec![0.0f32; bs * d_w];
        for j in 0..d_w {
            let v_q = hp.quantize_f32(row_vec[j]);
            exp_step_dst[j] = hp.quantize_f32(v_q + v_q);
        }
        let mut exp_shifted = vec![0.0f32; bs * m_steps * d_w];
        for j in 0..d_w {
            exp_shifted[j] = hp.quantize_f32(pref[d_w + j]);
            exp_shifted[d_w + j] = hp.quantize_f32(pref[2 * d_w + j]);
            exp_shifted[m_steps * d_w + j] = hp.quantize_f32(pref[t_max * d_w + j]);
        }
        let (re1, rf1) = max_abs_diff_slice(&download_bf16(&d_step_dst)?, &exp_step_dst);
        let (re2, rf2) = max_abs_diff_slice(&download_f32(&d_shifted)?, &exp_shifted);
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_glue_rollout_shift_ops",
            "op",
            re1.max(re2),
            rf1 && rf2,
            TOL_FP32,
        ));
    }

    // 11. 2-step end-to-end GPU-vs-CPU parity checks on tiny models.
    {
        use crate::config::{ExperimentConfig, TrainConfig};
        use crate::model::cuda_model::{
            CudaAdamW, CudaDualTalker, CudaLoRAAdapter, CudaMonoTalker, CudaParam, CudaReasoner,
            CudaReasonerPhase1, ema_update_backbone_cuda,
        };
        use crate::model::{DualTalker, JEPAReasoner, LoRAAdapter, MonoTalker, ReasonerPhase1};
        use crate::train::build_param_group_meta;
        use crate::train::cuda_trainer::{
            evaluate_dual_qa_val_loss_cuda, phase2_answer_align_cuda, phase2_parallel_sst_cuda,
            phase2_rollout_sst_cuda, run_collapse_probe_cuda,
        };
        use crate::train::dual::{
            evaluate_dual_qa_val_loss, pack_reasoner_latents, split_multilayer_grad,
        };
        use crate::train::is_latent_bridge_param;
        use crate::train::phase2::{
            answer_align_step_with_dirs, parallel_sst_step_with_dirs, rollout_sst_step_with_dirs,
            run_collapse_probe,
        };
        use crate::train::step_optimizer_masked;

        let e2e_model_cfg = ModelConfig {
            vocab_size: 32,
            ctx_len: 8,
            d_model: 16,
            n_heads: 2,
            d_ff: 32,
            n_layers: 2,
            mono_layers: 1,
            dual_enc_layers: 1,
            dual_dec_layers: 1,
            latent_steps: 2,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            tie_embeddings: true,
            step_max_k: 0,
            domain_classes: 0,
            constraint_classes: 0,
            action_classes: 0,
        };
        let e2e_cfg = ExperimentConfig {
            name: "self_test_e2e".to_string(),
            tier: "test".to_string(),
            model: e2e_model_cfg.clone(),
            train: TrainConfig {
                use_vicreg_reg: false,
                use_sigreg: true,
                lambda_sigreg: 0.1,
                sigreg_num_slices: 8,
                rollout_loss_weight: 0.65,
                cosine_k: 4.0,
                batch_size: 2,
                grad_accum_steps: 1,
                lr: 1e-3,
                weight_decay: 0.01,
                grad_clip: 1.0,
                use_multilayer_latents: true,
                reasoner_lora_rank: 2,
                reasoner_lora_alpha: 4.0,
                reasoner_lora_layers: 1,
                reasoner_lora_lr_scale: 0.5,
                latent_anchor_weight: 0.1,
                context_dropout_p: 0.0,
                ..TrainConfig::default()
            },
            data: None,
        };

        let mut e2e_gpu =
            CudaBackend::new(device_ordinal, &e2e_model_cfg, 2, GradCheckpointMode::Off)?;
        let mut init_rng = ChaCha20Rng::new(9001);

        // 11a. CudaReasoner 2-step Phase 2 (parallel SST -> rollout SST) + Answer-Align vs CPU.
        {
            let mut on_cpu = JEPAReasoner::new_phase2_sst(&e2e_model_cfg, &mut init_rng)?;
            let mut tgt_cpu = on_cpu.clone();
            let mut on_gpu = CudaReasoner::from_cpu(&e2e_gpu, &on_cpu, true)?;
            let mut tgt_gpu = CudaReasoner::from_cpu(&e2e_gpu, &tgt_cpu, false)?;

            let shapes_owned: Vec<(String, Vec<usize>)> = on_cpu
                .named_shapes()
                .into_iter()
                .map(|(n, s)| (n.to_string(), s.to_vec()))
                .collect();
            let shapes_refs: Vec<(&str, &[usize])> = shapes_owned
                .iter()
                .map(|(n, s)| (n.as_str(), s.as_slice()))
                .collect();
            let p_lens: Vec<usize> = on_cpu
                .named_params()
                .into_iter()
                .map(|(_, p)| p.len())
                .collect();
            let meta =
                build_param_group_meta(&shapes_refs, e2e_cfg.train.weight_decay, 0.1, 2.0, 1.0);
            let mut opt_cpu = {
                let ps: Vec<&[f32]> = on_cpu.named_params().into_iter().map(|(_, p)| p).collect();
                AdamWState::new(&ps, meta.clone())
            };
            let mut opt_gpu = CudaAdamW::new(&e2e_gpu.stream, &p_lens, meta)?;

            let d_m = e2e_model_cfg.d_model;
            let ns = e2e_cfg.train.sigreg_num_slices;
            let dirs_e = fill_uniform(&mut rng, d_m * ns, 1.0);
            let dirs_p = fill_uniform(&mut rng, d_m * ns, 1.0);
            let ids = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 2, 4, 6, 8, 10, 12, 0, 0];
            let vlens = vec![8usize, 6];
            let t0s = vec![5usize, 3];
            let rks = vec![2usize, 2];
            let mut dummy_rng = ChaCha20Rng::new(1);

            // Step 1: parallel SST + AdamW + EMA
            on_cpu.zero_grad();
            on_gpu.zero_grad_async()?;
            e2e_gpu.metrics.zero_async()?;
            let m1_cpu = parallel_sst_step_with_dirs(
                &e2e_cfg,
                &mut on_cpu,
                &tgt_cpu,
                &cpu,
                &ids,
                2,
                8,
                &vlens,
                1.0,
                &mut dummy_rng,
                Some((&dirs_e, &dirs_p, 17, 3.0)),
                None,
            )?;
            phase2_parallel_sst_cuda(
                &e2e_cfg,
                &mut on_gpu,
                &mut tgt_gpu,
                &mut e2e_gpu,
                &ids,
                2,
                8,
                &vlens,
                1.0,
                &mut dummy_rng,
                Some((&dirs_e, &dirs_p, 17, 3.0)),
                false,
                true,
            )?;
            let mh1 = e2e_gpu.metrics.read_host()?;
            let l1_gpu = mh1[MetricSlot::PrefixLoss as usize] + mh1[MetricSlot::RegLoss as usize];
            {
                let mut pg = on_cpu.named_params_grads_mut();
                let mut ps: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
                let mut gs: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
                for (_, _, p, g) in &mut pg {
                    ps.push(&mut **p);
                    gs.push(&mut **g);
                }
                let _ = clip_grad_norm(&mut gs, e2e_cfg.train.grad_clip as f32);
                let gr: Vec<&[f32]> = gs.iter().map(|g| &**g).collect();
                adamw_step(&mut ps, &gr, &mut opt_cpu, 1.0, e2e_cfg.train.lr as f32);
                let on_n = on_cpu.named_params();
                let mut tg_n = tgt_cpu.named_params_mut();
                ema_update_backbone(&on_n, &mut tg_n, 0.98);
            }
            {
                let mut pm = on_gpu.params_mut();
                opt_gpu.step_all(
                    &e2e_gpu,
                    &mut pm,
                    1.0,
                    e2e_cfg.train.lr as f32,
                    e2e_cfg.train.grad_clip as f32,
                )?;
            }
            ema_update_backbone_cuda(&e2e_gpu, &on_gpu, &mut tgt_gpu, 0.98)?;

            // Step 2: BPTT rollout SST + AdamW + EMA
            on_cpu.zero_grad();
            on_gpu.zero_grad_async()?;
            e2e_gpu.metrics.zero_async()?;
            let m2_cpu = rollout_sst_step_with_dirs(
                &e2e_cfg,
                &mut on_cpu,
                &tgt_cpu,
                &cpu,
                &ids,
                2,
                8,
                &vlens,
                &t0s,
                &rks,
                1.0,
                &mut dummy_rng,
                Some((&dirs_e, &dirs_p, 17, 3.0)),
                None,
            )?;
            phase2_rollout_sst_cuda(
                &e2e_cfg,
                &mut on_gpu,
                &mut tgt_gpu,
                &mut e2e_gpu,
                &ids,
                2,
                8,
                &vlens,
                &t0s,
                &rks,
                1.0,
                &mut dummy_rng,
                Some((&dirs_e, &dirs_p, 17, 3.0)),
                false,
                true,
            )?;
            let mh2 = e2e_gpu.metrics.read_host()?;
            let l2_gpu = mh2[MetricSlot::PrefixLoss as usize]
                + mh2[MetricSlot::RolloutLoss as usize]
                + mh2[MetricSlot::RegLoss as usize];
            {
                let mut pg = on_cpu.named_params_grads_mut();
                let mut ps: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
                let mut gs: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
                for (_, _, p, g) in &mut pg {
                    ps.push(&mut **p);
                    gs.push(&mut **g);
                }
                let _ = clip_grad_norm(&mut gs, e2e_cfg.train.grad_clip as f32);
                let gr: Vec<&[f32]> = gs.iter().map(|g| &**g).collect();
                adamw_step(&mut ps, &gr, &mut opt_cpu, 1.0, e2e_cfg.train.lr as f32);
                let on_n = on_cpu.named_params();
                let mut tg_n = tgt_cpu.named_params_mut();
                ema_update_backbone(&on_n, &mut tg_n, 0.99);
            }
            {
                let mut pm = on_gpu.params_mut();
                opt_gpu.step_all(
                    &e2e_gpu,
                    &mut pm,
                    1.0,
                    e2e_cfg.train.lr as f32,
                    e2e_cfg.train.grad_clip as f32,
                )?;
            }
            ema_update_backbone_cuda(&e2e_gpu, &on_gpu, &mut tgt_gpu, 0.99)?;

            let mut on_sync = on_cpu.clone();
            let mut tgt_sync = tgt_cpu.clone();
            on_gpu.sync_to_cpu(&mut on_sync)?;
            tgt_gpu.sync_to_cpu(&mut tgt_sync)?;
            let mut max_w_diff = 0.0f32;
            let mut w_fin = true;
            for ((_, a), (_, b)) in on_sync
                .named_params()
                .into_iter()
                .zip(on_cpu.named_params())
            {
                let (d, f) = max_abs_diff_slice(a, b);
                w_fin &= f;
                max_w_diff = max_w_diff.max(d);
            }
            for ((_, a), (_, b)) in tgt_sync
                .named_params()
                .into_iter()
                .zip(tgt_cpu.named_params())
            {
                let (d, f) = max_abs_diff_slice(a, b);
                w_fin &= f;
                max_w_diff = max_w_diff.max(d);
            }
            rows.push(SelfTestRow::from_slices(
                "e2e_phase2_step1_loss",
                "e2e",
                &[l1_gpu],
                &[m1_cpu.total as f32],
                TOL_BF16_FWD,
            ));
            rows.push(SelfTestRow::from_slices(
                "e2e_phase2_step2_loss",
                "e2e",
                &[l2_gpu],
                &[m2_cpu.total as f32],
                TOL_BF16_FWD,
            ));
            rows.push(SelfTestRow::from_finite_diff(
                "e2e_phase2_2step_weights",
                "e2e",
                max_w_diff,
                w_fin,
                TOL_BF16_FWD,
            ));

            // Answer-Align step (varlen + InfoNCE + SIGReg) + prefill checkpointing parity.
            let p_pad = vec![1u32, 3, 5, 0, 2, 4, 6, 8];
            let p_lens_aa = vec![3usize, 4];
            let a_pad = vec![7u32, 9, 11, 13, 8, 10, 0, 0];
            let a_lens_aa = vec![4usize, 2];
            on_cpu.zero_grad();
            on_gpu.zero_grad_async()?;
            e2e_gpu.metrics.zero_async()?;
            let aa_cpu = answer_align_step_with_dirs(
                &e2e_cfg,
                &mut on_cpu,
                &tgt_cpu,
                &cpu,
                &p_pad,
                2,
                4,
                &p_lens_aa,
                &a_pad,
                4,
                &a_lens_aa,
                1.0,
                &mut dummy_rng,
                Some((&dirs_e, 17, 3.0)),
                None,
            )?;
            phase2_answer_align_cuda(
                &e2e_cfg,
                &mut on_gpu,
                &mut tgt_gpu,
                &mut e2e_gpu,
                &p_pad,
                2,
                4,
                &p_lens_aa,
                &a_pad,
                4,
                &a_lens_aa,
                1.0,
                &mut dummy_rng,
                Some((&dirs_e, 17, 3.0)),
                true,
                true,
            )?;
            let mhaa = e2e_gpu.metrics.read_host()?;
            let aa_gpu = mhaa[MetricSlot::AlignLoss as usize]
                + mhaa[MetricSlot::InfoNceLoss as usize]
                + mhaa[MetricSlot::RegLoss as usize];
            rows.push(SelfTestRow::from_slices(
                "e2e_answer_align_ckpt_loss",
                "e2e",
                &[aa_gpu],
                &[aa_cpu.total as f32],
                TOL_BF16_FWD,
            ));
        }

        // 11b. CudaMonoTalker 2-step parity vs CPU (t_tgt < m_steps + IGNORE_INDEX).
        {
            let mut m_cpu = MonoTalker::new(&e2e_model_cfg, &mut init_rng)?;
            let mut m_gpu = CudaMonoTalker::from_cpu(&e2e_gpu, &m_cpu)?;
            let shapes_owned: Vec<(String, Vec<usize>)> = m_cpu
                .named_shapes()
                .into_iter()
                .map(|(n, s)| (n.to_string(), s.to_vec()))
                .collect();
            let shapes_refs: Vec<(&str, &[usize])> = shapes_owned
                .iter()
                .map(|(n, s)| (n.as_str(), s.as_slice()))
                .collect();
            let lens: Vec<usize> = m_cpu
                .named_params()
                .into_iter()
                .map(|(_, p)| p.len())
                .collect();
            let meta =
                build_param_group_meta(&shapes_refs, e2e_cfg.train.weight_decay, 1.0, 1.0, 1.0);
            let mut opt_cpu = {
                let ps: Vec<&[f32]> = m_cpu.named_params().into_iter().map(|(_, p)| p).collect();
                AdamWState::new(&ps, meta.clone())
            };
            let mut opt_gpu = CudaAdamW::new(&e2e_gpu.stream, &lens, meta)?;

            let lat = fill_uniform(&mut rng, 2 * 2 * e2e_model_cfg.d_model, 0.5);
            let lat_dev = upload_bf16(&e2e_gpu.stream, &lat)?;
            let tgts = vec![3i32, IGNORE_INDEX]; // [2, t_tgt=1] with t_tgt < m_steps=2
            let mut losses_ok = true;
            let mut max_l_diff = 0.0f32;
            for _step in 0..2 {
                m_cpu.zero_grad();
                m_gpu.zero_grad_async()?;
                e2e_gpu.metrics.zero_async()?;
                let out_c = m_cpu.forward_bwd(&cpu, &lat, 2, 2, &tgts, 1, None)?;
                let _ =
                    m_gpu.forward_bwd(&mut e2e_gpu, &lat_dev, 2, 2, &tgts, 1, 1.0, None, true)?;
                let mh = e2e_gpu.metrics.read_host()?;
                let lg = mh[MetricSlot::CeLoss as usize];
                losses_ok &= lg.is_finite() && out_c.loss.is_finite();
                max_l_diff = max_l_diff.max((lg - out_c.loss).abs());
                {
                    let mut pg = m_cpu.named_params_grads_mut();
                    let mut ps: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
                    let mut gs: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
                    for (_, _, p, g) in &mut pg {
                        ps.push(&mut **p);
                        gs.push(&mut **g);
                    }
                    let _ = clip_grad_norm(&mut gs, e2e_cfg.train.grad_clip as f32);
                    let gr: Vec<&[f32]> = gs.iter().map(|g| &**g).collect();
                    adamw_step(&mut ps, &gr, &mut opt_cpu, 1.0, e2e_cfg.train.lr as f32);
                }
                {
                    let mut pm = m_gpu.params_mut();
                    opt_gpu.step_all(
                        &e2e_gpu,
                        &mut pm,
                        1.0,
                        e2e_cfg.train.lr as f32,
                        e2e_cfg.train.grad_clip as f32,
                    )?;
                }
            }
            let mut m_sync = m_cpu.clone();
            m_gpu.sync_to_cpu(&mut m_sync)?;
            let mut max_w_diff = 0.0f32;
            let mut w_fin = true;
            for ((_, a), (_, b)) in m_sync.named_params().into_iter().zip(m_cpu.named_params()) {
                let (d, f) = max_abs_diff_slice(a, b);
                w_fin &= f;
                max_w_diff = max_w_diff.max(d);
            }
            rows.push(SelfTestRow::from_finite_diff(
                "e2e_mono_2step_loss",
                "e2e",
                max_l_diff,
                losses_ok,
                TOL_BF16_FWD,
            ));
            rows.push(SelfTestRow::from_finite_diff(
                "e2e_mono_2step_weights",
                "e2e",
                max_w_diff,
                w_fin,
                TOL_BF16_FWD,
            ));
        }

        // 11c. CudaDualTalker + CudaLoRA (tied, multilayer, ls=0.05, anchor=0.1) 2-step + freeze check.
        {
            let mut d_cpu = DualTalker::new(&e2e_model_cfg, &mut init_rng)?;
            let mut r_cpu = JEPAReasoner::new_phase2_sst(&e2e_model_cfg, &mut init_rng)?;
            let ref_cpu = r_cpu.clone();
            let mut l_cpu =
                LoRAAdapter::inject_top_n(&e2e_model_cfg, 2, 4.0, 1, 0.0, &mut init_rng)?;

            let mut d_gpu = CudaDualTalker::from_cpu(&e2e_gpu, &d_cpu)?;
            let mut r_gpu = CudaReasoner::from_cpu(&e2e_gpu, &r_cpu, false)?;
            let mut ref_gpu = CudaReasoner::from_cpu(&e2e_gpu, &ref_cpu, false)?;
            let mut l_gpu = CudaLoRAAdapter::from_cpu(&e2e_gpu, &l_cpu)?;

            let d_shapes_owned: Vec<(String, Vec<usize>)> = d_cpu
                .named_shapes()
                .into_iter()
                .map(|(n, s)| (n.to_string(), s.to_vec()))
                .collect();
            let d_shapes_refs: Vec<(&str, &[usize])> = d_shapes_owned
                .iter()
                .map(|(n, s)| (n.as_str(), s.as_slice()))
                .collect();
            let mut meta =
                build_param_group_meta(&d_shapes_refs, e2e_cfg.train.weight_decay, 1.0, 1.0, 2.5);
            let mut lens: Vec<usize> = d_cpu
                .named_params()
                .into_iter()
                .map(|(_, p)| p.len())
                .collect();
            let mut bridge_active: Vec<bool> = d_shapes_owned
                .iter()
                .map(|(n, _)| is_latent_bridge_param(n))
                .collect();
            for (_, p) in l_cpu.named_params() {
                lens.push(p.len());
                meta.push(ParamGroupMeta {
                    lr_scale: e2e_cfg.train.reasoner_lora_lr_scale as f32,
                    weight_decay: 0.0,
                });
                bridge_active.push(false);
            }
            let all_active = vec![true; lens.len()];
            let mut opt_cpu = {
                let mut ps: Vec<&[f32]> =
                    d_cpu.named_params().into_iter().map(|(_, p)| p).collect();
                for (_, p) in l_cpu.named_params() {
                    ps.push(p);
                }
                AdamWState::new(&ps, meta.clone())
            };
            let mut opt_gpu = CudaAdamW::new(&e2e_gpu.stream, &lens, meta)?;

            let rp_pad = vec![1u32, 2, 3, 0, 4, 5, 6, 7];
            let rp_lens = vec![3usize, 4];
            let ctx_ids = vec![1u32, 2, 3, 4, 2, 6, 7, 8];
            let tgts = vec![
                IGNORE_INDEX,
                IGNORE_INDEX,
                4,
                5,
                IGNORE_INDEX,
                7,
                8,
                IGNORE_INDEX,
            ];
            let pm_b = vec![true, true, false, false, true, false, false, false];
            let rks = vec![2usize, 2];
            let m_s = e2e_model_cfg.latent_steps;
            let m_lat = 2 * m_s;
            let d_m = e2e_model_cfg.d_model;
            let anc_w = e2e_cfg.train.latent_anchor_weight as f32;

            // Freeze-warmup check: non-bridge Dual params & LoRA must change by exact 0.0.
            let d_before = d_cpu.clone();
            {
                d_gpu.zero_grad_async()?;
                let (ref_out, _) = r_gpu.prefill_and_rollout_fwd_cached(
                    &mut e2e_gpu,
                    &rp_pad,
                    2,
                    4,
                    &rp_lens,
                    &rp_lens,
                    &rks,
                    true,
                    None,
                    false,
                    0,
                    0,
                    false,
                )?;
                let lat_bf16 =
                    DeviceBuf::<u16>::alloc(Rc::clone(&e2e_gpu.stream), 2 * m_lat * d_m)?;
                // SAFETY: Pack `[z_mid, p_rollout]` -> `[2, 2*M, D]`.
                unsafe {
                    e2e_gpu.launch_pack_multilayer_bf16(
                        ref_out
                            .z_mid_rollout
                            .as_ref()
                            .ok_or_else(|| AppError::InvalidInput("missing z_mid".to_string()))?
                            .ptr(),
                        ref_out.p_rollout.ptr(),
                        2,
                        m_s,
                        d_m,
                        lat_bf16.ptr(),
                    )?;
                }
                let mut dummy_off = 0u64;
                let _ = d_gpu.forward_bwd(
                    &mut e2e_gpu,
                    &ctx_ids,
                    2,
                    4,
                    &lat_bf16,
                    m_lat,
                    &tgts,
                    None,
                    0.0,
                    0.05,
                    true,
                    7,
                    1,
                    &mut dummy_off,
                    1.0,
                    None,
                    false,
                    false,
                )?;
                let mut dp = d_gpu.params_mut();
                let mut lp = l_gpu.params_mut();
                let mut all_p: Vec<&mut CudaParam> = Vec::with_capacity(dp.len() + lp.len());
                all_p.append(&mut dp);
                all_p.append(&mut lp);
                opt_gpu.step_masked(
                    &e2e_gpu,
                    &mut all_p,
                    &bridge_active,
                    1.0,
                    e2e_cfg.train.lr as f32,
                    1.0,
                )?;

                let mut d_after_freeze = d_cpu.clone();
                d_gpu.sync_to_cpu(&mut d_after_freeze)?;
                let mut max_frozen_delta = 0.0f32;
                for ((n, a), (_, b)) in d_after_freeze
                    .named_params()
                    .into_iter()
                    .zip(d_before.named_params())
                {
                    if !is_latent_bridge_param(n) {
                        let (diff, _) = max_abs_diff_slice(a, b);
                        max_frozen_delta = max_frozen_delta.max(diff);
                    }
                }
                rows.push(SelfTestRow::from_finite_diff(
                    "e2e_dual_freeze_warmup",
                    "e2e",
                    max_frozen_delta,
                    true,
                    TOL_FP32,
                ));
            }

            // Reset GPU dual/opt to match CPU cleanly for 2-step full Dual+LoRA parity.
            let mut d_gpu = CudaDualTalker::from_cpu(&e2e_gpu, &d_cpu)?;
            let mut l_gpu = CudaLoRAAdapter::from_cpu(&e2e_gpu, &l_cpu)?;
            let mut opt_gpu = CudaAdamW::new(&e2e_gpu.stream, &lens, opt_cpu.meta.clone())?;
            let mut max_l_diff = 0.0f32;
            let mut losses_ok = true;
            for step in 1..=2 {
                d_cpu.zero_grad();
                l_cpu.zero_grad();
                d_gpu.zero_grad_async()?;
                l_gpu.zero_grad_async()?;
                e2e_gpu.metrics.zero_async()?;

                // CPU step
                let (rc_out, rc_cache) = r_cpu.prefill_and_rollout_fwd_cached(
                    &cpu,
                    &rp_pad,
                    2,
                    4,
                    &rp_lens,
                    &rp_lens,
                    &rks,
                    true,
                    Some(&l_cpu),
                    true,
                    None,
                )?;
                let lat_c = pack_reasoner_latents(&rc_out, m_s, d_m, true)?;
                let (zr_out, _) = ref_cpu.prefill_and_rollout_fwd_cached(
                    &cpu, &rp_pad, 2, 4, &rp_lens, &rp_lens, &rks, true, None, false, None,
                )?;
                let zr_c = pack_reasoner_latents(&zr_out, m_s, d_m, true)?;
                let mut d_lat_c = vec![0.0f32; 2 * m_lat * d_m];
                let dc_out = d_cpu.forward_bwd(
                    &cpu,
                    &ctx_ids,
                    2,
                    4,
                    &lat_c,
                    m_lat,
                    &tgts,
                    Some(&pm_b),
                    0.0,
                    0.05,
                    true,
                    Some(&mut d_lat_c),
                    None,
                )?;
                let (al_c, dal_c) = latent_anchor_fwd_bwd(
                    &Tensor::from_vec(vec![2, m_lat, d_m], lat_c)?,
                    &Tensor::from_vec(vec![2, m_lat, d_m], zr_c)?,
                );
                for (a, &b) in d_lat_c.iter_mut().zip(dal_c.data.iter()) {
                    *a += anc_w * b;
                }
                let (dm_c, dp_c) = split_multilayer_grad(&d_lat_c, 2, m_s, d_m);
                r_cpu.prefill_and_rollout_bwd(
                    &cpu,
                    &rc_cache,
                    None,
                    None,
                    None,
                    Some(&dp_c),
                    Some(&dm_c),
                    Some(&mut l_cpu),
                )?;
                let tot_c = dc_out.loss + anc_w * al_c;
                {
                    let mut dpg = d_cpu.named_params_grads_mut();
                    let mut lpg = l_cpu.named_params_grads_mut();
                    let mut ps: Vec<&mut [f32]> = Vec::with_capacity(dpg.len() + lpg.len());
                    let mut gs: Vec<&mut [f32]> = Vec::with_capacity(dpg.len() + lpg.len());
                    for (_, _, p, g) in &mut dpg {
                        ps.push(&mut **p);
                        gs.push(&mut **g);
                    }
                    for (_, _, p, g) in &mut lpg {
                        ps.push(&mut **p);
                        gs.push(&mut **g);
                    }
                    let _ = step_optimizer_masked(
                        &mut ps,
                        &mut gs,
                        &all_active,
                        &mut opt_cpu,
                        1.0,
                        e2e_cfg.train.lr as f32,
                        1.0,
                    )?;
                }

                // GPU step (run ref_gpu before r_gpu so kv_arena holds r_gpu's cache!)
                let (zrg_out, _) = ref_gpu.prefill_and_rollout_fwd_cached(
                    &mut e2e_gpu,
                    &rp_pad,
                    2,
                    4,
                    &rp_lens,
                    &rp_lens,
                    &rks,
                    true,
                    None,
                    false,
                    0,
                    0,
                    false,
                )?;
                let zrg_bf16 =
                    DeviceBuf::<u16>::alloc(Rc::clone(&e2e_gpu.stream), 2 * m_lat * d_m)?;
                // SAFETY: Pack `[z_mid, p_rollout]` on ref reasoner.
                unsafe {
                    e2e_gpu.launch_pack_multilayer_bf16(
                        zrg_out
                            .z_mid_rollout
                            .as_ref()
                            .ok_or_else(|| AppError::InvalidInput("missing z_mid".to_string()))?
                            .ptr(),
                        zrg_out.p_rollout.ptr(),
                        2,
                        m_s,
                        d_m,
                        zrg_bf16.ptr(),
                    )?;
                }
                let zrg_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&e2e_gpu.stream), 2 * m_lat * d_m)?;
                // SAFETY: Convert ref latents BF16 -> FP32.
                unsafe {
                    e2e_gpu.launch_bf16_to_f32(zrg_bf16.ptr(), zrg_bf16.len(), zrg_f32.ptr())?
                };

                let (rg_out, rg_cache) = r_gpu.prefill_and_rollout_fwd_cached(
                    &mut e2e_gpu,
                    &rp_pad,
                    2,
                    4,
                    &rp_lens,
                    &rp_lens,
                    &rks,
                    true,
                    Some(&l_gpu),
                    true,
                    7,
                    step as u64,
                    false,
                )?;
                let latg_bf16 =
                    DeviceBuf::<u16>::alloc(Rc::clone(&e2e_gpu.stream), 2 * m_lat * d_m)?;
                // SAFETY: Pack `[z_mid, p_rollout]` on adapted reasoner.
                unsafe {
                    e2e_gpu.launch_pack_multilayer_bf16(
                        rg_out
                            .z_mid_rollout
                            .as_ref()
                            .ok_or_else(|| AppError::InvalidInput("missing z_mid".to_string()))?
                            .ptr(),
                        rg_out.p_rollout.ptr(),
                        2,
                        m_s,
                        d_m,
                        latg_bf16.ptr(),
                    )?;
                }
                let mut d_latg =
                    DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&e2e_gpu.stream), 2 * m_lat * d_m)?;
                let mut dummy_off = 0u64;
                let _ = d_gpu.forward_bwd(
                    &mut e2e_gpu,
                    &ctx_ids,
                    2,
                    4,
                    &latg_bf16,
                    m_lat,
                    &tgts,
                    None,
                    0.0,
                    0.05,
                    true,
                    7,
                    step as u64,
                    &mut dummy_off,
                    1.0,
                    Some(&mut d_latg),
                    true,
                    false,
                )?;
                let latg_f32 =
                    DeviceBuf::<f32>::alloc(Rc::clone(&e2e_gpu.stream), 2 * m_lat * d_m)?;
                let d_anc =
                    DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&e2e_gpu.stream), 2 * m_lat * d_m)?;
                let d_mid = DeviceBuf::<f32>::alloc(Rc::clone(&e2e_gpu.stream), 2 * m_s * d_m)?;
                let d_p = DeviceBuf::<f32>::alloc(Rc::clone(&e2e_gpu.stream), 2 * m_s * d_m)?;
                // SAFETY: Anchor loss + unpack multilayer grads.
                unsafe {
                    e2e_gpu.launch_bf16_to_f32(latg_bf16.ptr(), latg_bf16.len(), latg_f32.ptr())?;
                    e2e_gpu.launch_latent_anchor_fwd_bwd(
                        latg_f32.ptr(),
                        zrg_f32.ptr(),
                        2 * m_lat,
                        d_m,
                        anc_w,
                        1e-8,
                        d_anc.ptr(),
                        None,
                        Some(&e2e_gpu.metrics),
                        Some(MetricSlot::AnchorLoss),
                    )?;
                    e2e_gpu.launch_add_scaled_f32(d_latg.ptr(), d_anc.ptr(), 1.0, d_latg.len())?;
                    e2e_gpu.launch_unpack_multilayer_grad(
                        d_latg.ptr(),
                        2,
                        m_s,
                        d_m,
                        d_mid.ptr(),
                        d_p.ptr(),
                    )?;
                }
                r_gpu.prefill_and_rollout_bwd(
                    &mut e2e_gpu,
                    &rg_cache,
                    None,
                    None,
                    None,
                    Some(&d_p),
                    Some(&d_mid),
                    Some(&mut l_gpu),
                )?;
                let mh = e2e_gpu.metrics.read_host()?;
                let tot_g = mh[MetricSlot::CeLoss as usize] + mh[MetricSlot::AnchorLoss as usize];
                losses_ok &= tot_g.is_finite() && tot_c.is_finite();
                max_l_diff = max_l_diff.max((tot_g - tot_c).abs());

                let mut dp = d_gpu.params_mut();
                let mut lp = l_gpu.params_mut();
                let mut all_p: Vec<&mut CudaParam> = Vec::with_capacity(dp.len() + lp.len());
                all_p.append(&mut dp);
                all_p.append(&mut lp);
                opt_gpu.step_masked(
                    &e2e_gpu,
                    &mut all_p,
                    &all_active,
                    1.0,
                    e2e_cfg.train.lr as f32,
                    1.0,
                )?;
            }

            let mut d_sync = d_cpu.clone();
            let mut l_sync = l_cpu.clone();
            d_gpu.sync_to_cpu(&mut d_sync)?;
            l_gpu.sync_to_cpu(&mut l_sync)?;
            let mut max_w_diff = 0.0f32;
            let mut w_fin = true;
            for ((_, a), (_, b)) in d_sync.named_params().into_iter().zip(d_cpu.named_params()) {
                let (d, f) = max_abs_diff_slice(a, b);
                w_fin &= f;
                max_w_diff = max_w_diff.max(d);
            }
            for ((_, a), (_, b)) in l_sync.named_params().into_iter().zip(l_cpu.named_params()) {
                let (d, f) = max_abs_diff_slice(a, b);
                w_fin &= f;
                max_w_diff = max_w_diff.max(d);
            }
            rows.push(SelfTestRow::from_finite_diff(
                "e2e_dual_lora_2step_loss",
                "e2e",
                max_l_diff,
                losses_ok,
                TOL_BF16_FWD,
            ));
            rows.push(SelfTestRow::from_finite_diff(
                "e2e_dual_lora_2step_weights",
                "e2e",
                max_w_diff,
                w_fin,
                TOL_BF16_FWD,
            ));

            // 12. GPU collapse probe and Dual val-loss parity vs CPU (`< 2e-2`).
            let probe_cpu = run_collapse_probe(
                &r_cpu,
                &r_cpu,
                &cpu,
                &rp_pad,
                2,
                4,
                &rp_lens,
                e2e_cfg.train.cosine_k as f32,
            )?
            .map(|(cm, _)| cm);
            let mut r_tgt_probe = CudaReasoner::from_cpu(&e2e_gpu, &r_cpu, false)?;
            let probe_gpu = run_collapse_probe_cuda(
                &mut r_gpu,
                &mut r_tgt_probe,
                &mut e2e_gpu,
                &rp_pad,
                2,
                4,
                &rp_lens,
                e2e_cfg.train.cosine_k as f32,
            )?
            .map(|(cm, _)| cm);
            let (probe_diff, probe_fin) = match (probe_cpu, probe_gpu) {
                (Some(c), Some(g)) => (
                    (c.std_per_dim - g.std_per_dim)
                        .abs()
                        .max((c.avg_pairwise_cos - g.avg_pairwise_cos).abs())
                        .max((c.effective_rank - g.effective_rank).abs()),
                    c.std_per_dim.is_finite()
                        && g.std_per_dim.is_finite()
                        && c.avg_pairwise_cos.is_finite()
                        && g.avg_pairwise_cos.is_finite()
                        && c.effective_rank.is_finite()
                        && g.effective_rank.is_finite(),
                ),
                (None, None) => (0.0, true),
                _ => (f32::INFINITY, false),
            };
            rows.push(SelfTestRow::from_finite_diff(
                "cuda_collapse_probe_parity",
                "e2e",
                probe_diff,
                probe_fin,
                2e-2,
            ));

            let mut r_cpu_ep = r_cpu.clone();
            let mut r_gpu_ep = CudaReasoner::from_cpu(&e2e_gpu, &r_cpu_ep, true)?;
            let mut r_tgt_gpu_ep = CudaReasoner::from_cpu(&e2e_gpu, &r_cpu_ep, false)?;
            let mut ep_cfg = e2e_cfg.clone();
            ep_cfg.train.endpoint_loss_weight = 0.25;
            ep_cfg.train.use_sigreg = false;
            ep_cfg.train.use_vicreg_reg = false;
            r_cpu_ep.zero_grad();
            r_gpu_ep.zero_grad_async()?;
            e2e_gpu.metrics.zero_async()?;
            let ep_ids = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 6, 7, 8, 9];
            let ep_vlens = vec![8usize, 8];
            let ep_t0s = vec![4usize, 5];
            let ep_rks = vec![2usize, 2];
            let mut ep_rng = crate::rng::ChaCha20Rng::new(99);
            let _ = rollout_sst_step_with_dirs(
                &ep_cfg,
                &mut r_cpu_ep,
                &r_cpu,
                &cpu,
                &ep_ids,
                2,
                8,
                &ep_vlens,
                &ep_t0s,
                &ep_rks,
                1.0,
                &mut ep_rng,
                None,
                None,
            )?;
            phase2_rollout_sst_cuda(
                &ep_cfg,
                &mut r_gpu_ep,
                &mut r_tgt_gpu_ep,
                &mut e2e_gpu,
                &ep_ids,
                2,
                8,
                &ep_vlens,
                &ep_t0s,
                &ep_rks,
                1.0,
                &mut ep_rng,
                None,
                false,
                true,
            )?;
            let mut ep_max_g_diff = 0.0f32;
            let ep_cpu_pg = r_cpu_ep.named_params_grads_mut();
            let ep_gpu_ps = r_gpu_ep.params();
            for ((_, _, _, cg), gp) in ep_cpu_pg.iter().zip(ep_gpu_ps.iter()) {
                let gg = download_f32(gp.grad_f32.as_ref().unwrap())?;
                for (&a, &b) in gg.iter().zip(cg.iter()) {
                    ep_max_g_diff = ep_max_g_diff.max((a - b).abs());
                }
            }
            rows.push(SelfTestRow::from_finite_diff(
                "cuda_endpoint_anchor_matches_cpu",
                "e2e",
                ep_max_g_diff,
                ep_max_g_diff.is_finite(),
                5e-2,
            ));

            let val_records = vec![
                crate::io::qa_pack::QaDualRecord {
                    rp_ids: vec![1, 2, 3],
                    ctx_ids: vec![1, 2, 3, 4],
                    tgt_ids: vec![IGNORE_INDEX, IGNORE_INDEX, 4, 5],
                    prompt_len: 2,
                },
                crate::io::qa_pack::QaDualRecord {
                    rp_ids: vec![4, 5, 6, 7],
                    ctx_ids: vec![2, 6, 7, 8],
                    tgt_ids: vec![IGNORE_INDEX, 7, 8, IGNORE_INDEX],
                    prompt_len: 1,
                },
            ];
            let val_cpu = evaluate_dual_qa_val_loss(
                &d_sync,
                &r_cpu,
                Some(&l_sync),
                &val_records,
                &e2e_cfg,
                &cpu,
                true,
            )?;
            let val_gpu = evaluate_dual_qa_val_loss_cuda(
                &mut d_gpu,
                &mut r_gpu,
                Some(&l_gpu),
                &val_records,
                &e2e_cfg,
                &mut e2e_gpu,
                true,
            )?;
            let val_diff = (val_gpu - val_cpu).abs() as f32;
            rows.push(SelfTestRow::from_finite_diff(
                "cuda_dual_val_eval_parity",
                "e2e",
                val_diff,
                val_cpu.is_finite() && val_gpu.is_finite(),
                2e-2,
            ));

            // 13. CudaDualTalker block gradient checkpointing parity (2 enc + 2 dec layers, context dropout).
            {
                let ckpt_model_cfg = ModelConfig {
                    dual_enc_layers: 2,
                    dual_dec_layers: 2,
                    ..e2e_model_cfg.clone()
                };
                let mut ckpt_rng = ChaCha20Rng::new(98_765);
                let d_ckpt_cpu = DualTalker::new(&ckpt_model_cfg, &mut ckpt_rng)?;
                let mut d_full = CudaDualTalker::from_cpu(&e2e_gpu, &d_ckpt_cpu)?;
                let mut d_ckpt = CudaDualTalker::from_cpu(&e2e_gpu, &d_ckpt_cpu)?;
                d_full.zero_grad_async()?;
                d_ckpt.zero_grad_async()?;

                let lat_host = fill_uniform(&mut ckpt_rng, 2 * m_lat * d_m, 0.5);
                let lat_bf16 = upload_bf16(&e2e_gpu.stream, &lat_host)?;
                let pm_u8: Vec<u8> = pm_b.iter().copied().map(u8::from).collect();

                let mut d_lat_full =
                    DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&e2e_gpu.stream), 2 * m_lat * d_m)?;
                let mut d_lat_ckpt =
                    DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&e2e_gpu.stream), 2 * m_lat * d_m)?;
                let mut off_full = 0u64;
                let mut off_ckpt = 0u64;

                e2e_gpu.metrics.zero_async()?;
                let _ = d_full.forward_bwd(
                    &mut e2e_gpu,
                    &ctx_ids,
                    2,
                    4,
                    &lat_bf16,
                    m_lat,
                    &tgts,
                    Some(&pm_u8),
                    0.35,
                    0.05,
                    true,
                    42,
                    7,
                    &mut off_full,
                    1.0,
                    Some(&mut d_lat_full),
                    true,
                    false,
                )?;
                let loss_full = e2e_gpu.metrics.read_host()?[MetricSlot::CeLoss as usize];

                e2e_gpu.metrics.zero_async()?;
                let _ = d_ckpt.forward_bwd(
                    &mut e2e_gpu,
                    &ctx_ids,
                    2,
                    4,
                    &lat_bf16,
                    m_lat,
                    &tgts,
                    Some(&pm_u8),
                    0.35,
                    0.05,
                    true,
                    42,
                    7,
                    &mut off_ckpt,
                    1.0,
                    Some(&mut d_lat_ckpt),
                    true,
                    true,
                )?;
                let loss_ckpt = e2e_gpu.metrics.read_host()?[MetricSlot::CeLoss as usize];

                let loss_diff = (loss_full - loss_ckpt).abs();
                let loss_fin =
                    loss_full.is_finite() && loss_ckpt.is_finite() && off_full == off_ckpt;
                rows.push(SelfTestRow::from_finite_diff(
                    "cuda_dual_talker_ckpt_loss",
                    "e2e",
                    loss_diff,
                    loss_fin,
                    TOL_FP32,
                ));

                let (mut max_g_diff, mut g_fin) =
                    max_abs_diff_slice(&download_f32(&d_lat_full)?, &download_f32(&d_lat_ckpt)?);
                for (pf, pc) in d_full.params().into_iter().zip(d_ckpt.params()) {
                    let gf = pf.grad_f32.as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing grad_f32 for {}", pf.name))
                    })?;
                    let gc = pc.grad_f32.as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing grad_f32 for {}", pc.name))
                    })?;
                    let (d, f) = max_abs_diff_slice(&download_f32(gf)?, &download_f32(gc)?);
                    g_fin &= f;
                    max_g_diff = max_g_diff.max(d);
                }
                rows.push(SelfTestRow::from_finite_diff(
                    "cuda_dual_talker_ckpt_grad",
                    "e2e",
                    max_g_diff,
                    g_fin,
                    TOL_FP32,
                ));
            }

            // 14. CudaReasonerPhase1 parity vs CPU (loss, loss_only, grads, and checkpointing).
            {
                let mut p1_rng = ChaCha20Rng::new(54_321);
                let mut p1_cpu = ReasonerPhase1::new(&e2e_model_cfg, &mut p1_rng)?;
                let mut p1_gpu = CudaReasonerPhase1::from_cpu(&e2e_gpu, &p1_cpu)?;
                let mut p1_ckpt = CudaReasonerPhase1::from_cpu(&e2e_gpu, &p1_cpu)?;

                let p1_ids = vec![1u32, 2, 3, 4, 2, 6, 7, 8];
                let p1_tgts = vec![2i32, 3, IGNORE_INDEX, 5, 6, 7, 8, IGNORE_INDEX];

                let (nll_c, vc_c) = p1_cpu.forward_loss_only(&cpu, &p1_ids, &p1_tgts, 2, 4)?;
                let (nll_g, vc_g) =
                    p1_gpu.forward_loss_only(&mut e2e_gpu, &p1_ids, &p1_tgts, 2, 4, false)?;
                let eval_diff =
                    ((nll_c / vc_c.max(1) as f64) - (nll_g / vc_g.max(1) as f64)).abs() as f32;

                p1_cpu.zero_grad();
                p1_gpu.zero_grad_async()?;
                p1_ckpt.zero_grad_async()?;
                e2e_gpu.metrics.zero_async()?;

                let (loss_c, v_c) = p1_cpu.forward_bwd(&cpu, &p1_ids, &p1_tgts, 2, 4, 1.0)?;
                let v_g =
                    p1_gpu.forward_bwd(&mut e2e_gpu, &p1_ids, &p1_tgts, 2, 4, 1.0, false, true)?;
                let loss_g = e2e_gpu.metrics.read_host()?[MetricSlot::CeLoss as usize];

                e2e_gpu.metrics.zero_async()?;
                let v_ckpt =
                    p1_ckpt.forward_bwd(&mut e2e_gpu, &p1_ids, &p1_tgts, 2, 4, 1.0, true, true)?;
                let loss_ckpt = e2e_gpu.metrics.read_host()?[MetricSlot::CeLoss as usize];

                let max_loss_diff = (loss_g - loss_c).abs().max(eval_diff);
                let loss_fin = loss_c.is_finite()
                    && loss_g.is_finite()
                    && nll_c.is_finite()
                    && nll_g.is_finite()
                    && vc_c == vc_g
                    && v_c == v_g;
                rows.push(SelfTestRow::from_finite_diff(
                    "cuda_phase1_loss",
                    "e2e",
                    max_loss_diff,
                    loss_fin,
                    TOL_BF16_FWD,
                ));

                let mut max_g_diff = 0.0f32;
                let mut g_fin = true;
                let cpu_grads = p1_cpu.named_grads();
                for ((_, cg), pg) in cpu_grads.into_iter().zip(p1_gpu.params()) {
                    let gf = pg.grad_f32.as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing grad_f32 for {}", pg.name))
                    })?;
                    let (d, f) = max_abs_diff_slice(&download_f32(gf)?, cg);
                    g_fin &= f;
                    max_g_diff = max_g_diff.max(d);
                }
                rows.push(SelfTestRow::from_finite_diff(
                    "cuda_phase1_grad",
                    "e2e",
                    max_g_diff,
                    g_fin,
                    TOL_BF16_BWD,
                ));

                rows.push(SelfTestRow::from_finite_diff(
                    "cuda_phase1_ckpt_loss",
                    "e2e",
                    (loss_g - loss_ckpt).abs(),
                    loss_g.is_finite() && loss_ckpt.is_finite() && v_g == v_ckpt,
                    TOL_FP32,
                ));
                let mut max_ckpt_g_diff = 0.0f32;
                let mut ckpt_g_fin = true;
                for (pf, pc) in p1_gpu.params().into_iter().zip(p1_ckpt.params()) {
                    let gf = pf.grad_f32.as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing grad_f32 for {}", pf.name))
                    })?;
                    let gc = pc.grad_f32.as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing grad_f32 for {}", pc.name))
                    })?;
                    let (d, f) = max_abs_diff_slice(&download_f32(gf)?, &download_f32(gc)?);
                    ckpt_g_fin &= f;
                    max_ckpt_g_diff = max_ckpt_g_diff.max(d);
                }
                rows.push(SelfTestRow::from_finite_diff(
                    "cuda_phase1_ckpt_grad",
                    "e2e",
                    max_ckpt_g_diff,
                    ckpt_g_fin,
                    TOL_FP32,
                ));
            }
        }
    }

    // 10z. In-place FP32 scaling kernel (DynamicGradScaler unscale + clip path).
    {
        let src = fill_uniform(&mut rng, 137, 3.0);
        let scale = 0.00390625f32;
        let expected: Vec<f32> = src.iter().map(|&v| v * scale).collect();
        let d_buf = upload_f32(&stream, &src)?;
        // SAFETY: `d_buf` holds `src.len()` FP32 elements.
        unsafe { gpu.launch_scale_f32_inplace(d_buf.ptr(), src.len(), scale)? };
        rows.push(SelfTestRow::from_slices(
            "cuda_scale_f32_inplace",
            "optim",
            &download_f32(&d_buf)?,
            &expected,
            TOL_FP32,
        ));
    }

    // 10aa. FP16 scale=1.0 NaN guard: must skip update when check_finite=true even if grad_scale==1.0.
    {
        use crate::config::OptimizerKind;
        use crate::model::Param;
        use crate::model::cuda_model::{CudaHybridOptimizer, CudaParam};
        use crate::optim::adamw::ParamGroupMeta;
        use crate::optim::muon::MuonHyperparams;

        let init_w = fill_uniform(&mut rng, 8, 0.5);
        let mut p_gpu = CudaParam::from_param(
            &gpu,
            &Param {
                name: "blk.0.attn.q_proj.weight".to_string(),
                shape: vec![2, 4],
                data: init_w.clone(),
                grad: vec![0.0; 8],
            },
            true,
            true,
        )?;
        let meta = vec![ParamGroupMeta {
            weight_decay: 0.0,
            lr_scale: 1.0,
        }];
        let mut opt = CudaHybridOptimizer::new(
            &stream,
            &[("blk.0.attn.q_proj.weight", &[2usize, 4usize][..])],
            meta,
            OptimizerKind::AfMuon,
            MuonHyperparams::default(),
        )?;
        let before = download_f32(&p_gpu.f32_master)?;

        let mut g_nan = vec![0.1f32; 8];
        g_nan[3] = f32::NAN;
        p_gpu.grad_f32.as_mut().unwrap().upload(&g_nan)?;
        let stepped_nan = {
            let mut ps = [&mut p_gpu];
            opt.step_all_scaled(&mut gpu, &mut ps, 1.0, 1e-3, 1.0, 1.0, true)?
        };
        let after_nan = download_f32(&p_gpu.f32_master)?;
        let nan_diff = before
            .iter()
            .zip(after_nan.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let after_nan_finite = after_nan.iter().all(|v| v.is_finite());

        let g_ok = vec![0.25f32; 8];
        p_gpu.grad_f32.as_mut().unwrap().upload(&g_ok)?;
        let stepped_ok = {
            let mut ps = [&mut p_gpu];
            opt.step_all_scaled(&mut gpu, &mut ps, 1.0, 1e-3, 1.0, 1.0, true)?
        };
        let after_ok = download_f32(&p_gpu.f32_master)?;
        let after_ok_finite = after_ok.iter().all(|v| v.is_finite());
        let changed = before
            .iter()
            .zip(after_ok.iter())
            .any(|(&a, &b)| (a - b).abs() > 0.0);

        let guard_ok = !stepped_nan
            && after_nan_finite
            && nan_diff == 0.0
            && stepped_ok
            && after_ok_finite
            && changed;
        let metric = if guard_ok { nan_diff } else { f32::INFINITY };
        rows.push(SelfTestRow::from_finite_diff(
            "cuda_fp16_scale1_nan_guard",
            "optim",
            metric,
            guard_ok,
            TOL_FP32,
        ));
    }

    // 11. v0.4.0 StepJEPA / A^2-JEPA CUDA self-tests.
    {
        use crate::config::{ExperimentConfig, OptimizerKind, RegMode, TrainConfig};
        use crate::io::qa_pack::{STEP_QA_IGNORE_LABEL, StepQaRecord};
        use crate::losses::step_jepa::bce_with_logits_masked_fwd_bwd;
        use crate::model::cuda_model::{
            CudaHybridOptimizer, CudaReasoner, CudaStepHeads, ema_update_backbone_cuda,
        };
        use crate::model::{InvDynLabels, JEPAReasoner, StepHeads};
        use crate::optim::muon::{HybridOptimizerState, MuonHyperparams};
        use crate::train::build_param_group_meta;
        use crate::train::cuda_trainer::phase2_step_qa_cuda_traced;
        use crate::train::phase2::{
            SIGREG_NUM_KNOTS, SIGREG_T_MAX, sample_sigreg_dirs, step_qa_step_traced,
        };

        let v4_cfg_model = ModelConfig {
            vocab_size: 32,
            ctx_len: 8,
            d_model: 16,
            n_heads: 2,
            d_ff: 32,
            n_layers: 2,
            mono_layers: 1,
            dual_enc_layers: 1,
            dual_dec_layers: 1,
            latent_steps: 2,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            tie_embeddings: true,
            step_max_k: 3,
            domain_classes: 3,
            constraint_classes: 4,
            action_classes: 5,
        };
        let mut v4_gpu =
            CudaBackend::new(device_ordinal, &v4_cfg_model, 4, GradCheckpointMode::Off)?;
        let v4_hp = v4_gpu.half_precision();
        let v4_stream = Rc::clone(&v4_gpu.stream);

        // 11a. cuda_step_jepa_bce_halt: loss + d_p_step + d_w + d_b vs CPU reference.
        {
            let mut sh_cpu = StepHeads::new(&v4_cfg_model, &mut rng)?.expect("step_heads");
            sh_cpu.zero_grad();
            let mut sh_gpu = CudaStepHeads::from_cpu(&v4_gpu, &sh_cpu, true)?;
            for p in sh_gpu.params() {
                p.zero_grad_async()?;
            }
            let rows_h = 6usize;
            let d_h = v4_cfg_model.d_model;
            let p_step = fill_uniform(&mut rng, rows_h * d_h, 0.8);
            let targets = vec![0.0f32, 1.0, 0.0, 1.0, 1.0, 0.0];
            let mask = vec![1u8, 1, 0, 1, 0, 0];
            let lam_halt = 0.35f32;
            let grad_scale = 0.7f32;

            let (lg_cpu, _) = sh_cpu.halting_fwd(&p_step, rows_h);
            let (loss_cpu, mut dl_cpu) =
                bce_with_logits_masked_fwd_bwd(&lg_cpu, &targets, Some(&mask), lam_halt);
            for g in &mut dl_cpu {
                *g *= grad_scale;
            }
            let dp_cpu = sh_cpu.halting_bwd(&p_step, &dl_cpu, rows_h);

            let p_dev = upload_f32(&v4_stream, &p_step)?;
            let t_dev = upload_f32(&v4_stream, &targets)?;
            let m_dev = upload_u8(&v4_stream, &mask)?;
            let dp_dev = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&v4_stream), rows_h * d_h)?;
            v4_gpu.metrics.zero_async()?;
            let lg_gpu = sh_gpu
                .halting_fwd_bwd(
                    &v4_gpu,
                    &p_dev,
                    &t_dev,
                    Some(&m_dev),
                    rows_h,
                    3,
                    lam_halt,
                    grad_scale,
                    &dp_dev,
                    true,
                    true,
                )?
                .expect("halt trace logits");
            let mh = v4_gpu.metrics.read_host()?;
            let loss_gpu = mh[MetricSlot::HaltLoss as usize];
            let dp_gpu = download_f32(&dp_dev)?;
            let dw_gpu = download_f32(sh_gpu.halting_weight.grad_f32.as_ref().unwrap())?;
            let db_gpu = download_f32(sh_gpu.halting_bias.grad_f32.as_ref().unwrap())?;

            let mut max_d = (loss_gpu - loss_cpu).abs();
            let mut fin = loss_gpu.is_finite() && loss_cpu.is_finite();
            for (g, c) in [
                (lg_gpu.as_slice(), lg_cpu.as_slice()),
                (dp_gpu.as_slice(), dp_cpu.as_slice()),
                (dw_gpu.as_slice(), sh_cpu.halting_weight.grad.as_slice()),
                (db_gpu.as_slice(), sh_cpu.halting_bias.grad.as_slice()),
            ] {
                let (d, f) = max_abs_diff_slice(g, c);
                fin &= f;
                max_d = max_d.max(d);
            }
            rows.push(SelfTestRow::from_finite_diff(
                "cuda_step_jepa_bce_halt",
                "step",
                max_d,
                fin,
                TOL_FP32,
            ));
        }

        // 11b. cuda_step_jepa_inv_dyn: mixed valid/0xFFFF vs CPU + explicit all-0xFFFF zero check.
        {
            let mut sh_cpu = StepHeads::new(&v4_cfg_model, &mut rng)?.expect("step_heads");
            let mut sh_gpu = CudaStepHeads::from_cpu(&v4_gpu, &sh_cpu, true)?;

            let b_inv = 4usize;
            let t_max = 4usize;
            let max_s = 3usize;
            let d_inv = v4_cfg_model.d_model;
            let t0s = vec![2i32, 4, 1, 3];
            let raw_prefix = fill_uniform(&mut rng, b_inv * t_max * d_inv, 0.7);
            let raw_rollout = fill_uniform(&mut rng, b_inv * max_s * d_inv, 0.7);
            // Round-trip inputs through the active half precision so CPU and CUDA compare pure FP32 head math.
            let pref_q: Vec<f32> = raw_prefix
                .iter()
                .map(|&v| v4_hp.bits_to_f32(v4_hp.f32_to_bits(v)))
                .collect();
            let roll_q: Vec<f32> = raw_rollout
                .iter()
                .map(|&v| v4_hp.bits_to_f32(v4_hp.f32_to_bits(v)))
                .collect();
            let mut z_q_cpu = Vec::with_capacity(b_inv * d_inv);
            let mut p0_cpu = Vec::with_capacity(b_inv * d_inv);
            for (bi, &t0) in t0s.iter().enumerate() {
                let z_off = (bi * t_max + (t0 as usize - 1)) * d_inv;
                z_q_cpu.extend_from_slice(&pref_q[z_off..z_off + d_inv]);
                let p_off = (bi * max_s) * d_inv;
                p0_cpu.extend_from_slice(&roll_q[p_off..p_off + d_inv]);
            }

            let pref_bits: Vec<u16> = raw_prefix.iter().map(|&v| v4_hp.f32_to_bits(v)).collect();
            let roll_bits: Vec<u16> = raw_rollout.iter().map(|&v| v4_hp.f32_to_bits(v)).collect();
            let mut pref_dev = DeviceBuf::<u16>::alloc(Rc::clone(&v4_stream), pref_bits.len())?;
            pref_dev.upload(&pref_bits)?;
            let mut roll_dev = DeviceBuf::<u16>::alloc(Rc::clone(&v4_stream), roll_bits.len())?;
            roll_dev.upload(&roll_bits)?;
            let t0s_dev = upload_i32(&v4_stream, &t0s)?;

            let dom_lbl = [0u16, STEP_QA_IGNORE_LABEL, 2, 1];
            let con_lbl = [STEP_QA_IGNORE_LABEL, 3, 1, STEP_QA_IGNORE_LABEL];
            let act_lbl = [4u16, 0, STEP_QA_IGNORE_LABEL, 2];
            let lam_inv = 0.25f32;
            let grad_scale = 0.5f32;
            let norm_eps = v4_cfg_model.norm_eps as f32;

            sh_cpu.zero_grad();
            let (loss_cpu, d_zq_cpu, d_p0_cpu, ic_cpu) = sh_cpu.inv_dyn_fwd_bwd(
                &z_q_cpu,
                &p0_cpu,
                InvDynLabels {
                    domain: &dom_lbl,
                    constraint: &con_lbl,
                    action: &act_lbl,
                },
                b_inv,
                lam_inv,
                grad_scale,
                norm_eps,
            );
            let mut dp_pref_exp = vec![0.0f32; b_inv * t_max * d_inv];
            let mut dp_roll_exp = vec![0.0f32; b_inv * max_s * d_inv];
            for (bi, &t0) in t0s.iter().enumerate() {
                let z_off = (bi * t_max + (t0 as usize - 1)) * d_inv;
                dp_pref_exp[z_off..z_off + d_inv]
                    .copy_from_slice(&d_zq_cpu[bi * d_inv..(bi + 1) * d_inv]);
                let p_off = (bi * max_s) * d_inv;
                dp_roll_exp[p_off..p_off + d_inv]
                    .copy_from_slice(&d_p0_cpu[bi * d_inv..(bi + 1) * d_inv]);
            }

            for p in sh_gpu.params() {
                p.zero_grad_async()?;
            }
            let dp_pref_dev =
                DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&v4_stream), dp_pref_exp.len())?;
            let dp_roll_dev =
                DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&v4_stream), dp_roll_exp.len())?;
            v4_gpu.metrics.zero_async()?;
            let ic_gpu = sh_gpu
                .inv_dyn_fwd_bwd(
                    &v4_gpu,
                    &pref_dev,
                    &t0s_dev,
                    &roll_dev,
                    InvDynLabels {
                        domain: &dom_lbl,
                        constraint: &con_lbl,
                        action: &act_lbl,
                    },
                    b_inv,
                    t_max,
                    max_s,
                    lam_inv,
                    grad_scale,
                    norm_eps,
                    &dp_pref_dev,
                    &dp_roll_dev,
                    true,
                    true,
                )?
                .expect("inv_dyn trace");
            let mh = v4_gpu.metrics.read_host()?;
            let loss_gpu = mh[MetricSlot::InvLoss as usize];
            let mut max_d = (loss_gpu - loss_cpu).abs();
            let mut fin = loss_gpu.is_finite() && loss_cpu.is_finite();
            let (dn, fn_) = max_abs_diff_slice(&ic_gpu.norm_h, &ic_cpu.norm_h);
            fin &= fn_;
            max_d = max_d.max(dn);
            for (g_opt, c_opt) in [
                (&ic_gpu.domain_logits, &ic_cpu.domain_logits),
                (&ic_gpu.constraint_logits, &ic_cpu.constraint_logits),
                (&ic_gpu.action_logits, &ic_cpu.action_logits),
            ] {
                if let (Some(g), Some(c)) = (g_opt, c_opt) {
                    let (d, f) = max_abs_diff_slice(g, c);
                    fin &= f;
                    max_d = max_d.max(d);
                }
            }
            for (g, c) in [
                (download_f32(&dp_pref_dev)?, dp_pref_exp),
                (download_f32(&dp_roll_dev)?, dp_roll_exp),
            ] {
                let (d, f) = max_abs_diff_slice(&g, &c);
                fin &= f;
                max_d = max_d.max(d);
            }
            for (cp, hp_cpu) in sh_gpu.params().into_iter().zip(sh_cpu.params()) {
                if cp.name.starts_with("inv_dynamics.") {
                    let gg = download_f32(cp.grad_f32.as_ref().unwrap())?;
                    let (d, f) = max_abs_diff_slice(&gg, &hp_cpu.grad);
                    fin &= f;
                    max_d = max_d.max(d);
                }
            }

            // Explicit all-0xFFFF batch: must yield exact 0.0 loss and exact 0.0 finite grads.
            for p in sh_gpu.params() {
                p.zero_grad_async()?;
            }
            dp_pref_dev.zero_async()?;
            dp_roll_dev.zero_async()?;
            v4_gpu.metrics.zero_async()?;
            let all_ign = [STEP_QA_IGNORE_LABEL; 4];
            let ic_ign = sh_gpu
                .inv_dyn_fwd_bwd(
                    &v4_gpu,
                    &pref_dev,
                    &t0s_dev,
                    &roll_dev,
                    InvDynLabels {
                        domain: &all_ign,
                        constraint: &all_ign,
                        action: &all_ign,
                    },
                    b_inv,
                    t_max,
                    max_s,
                    lam_inv,
                    grad_scale,
                    norm_eps,
                    &dp_pref_dev,
                    &dp_roll_dev,
                    true,
                    true,
                )?
                .expect("inv_dyn all-ignore trace");
            let mh_ign = v4_gpu.metrics.read_host()?;
            let mut all_ign_zero = mh_ign[MetricSlot::InvLoss as usize] == 0.0
                && mh_ign[MetricSlot::InvLoss as usize].is_finite();
            all_ign_zero &= ic_ign.norm_h.iter().all(|v| v.is_finite());
            for logits in [
                ic_ign.domain_logits.as_deref(),
                ic_ign.constraint_logits.as_deref(),
                ic_ign.action_logits.as_deref(),
            ]
            .into_iter()
            .flatten()
            {
                all_ign_zero &= logits.iter().all(|v| v.is_finite());
            }
            all_ign_zero &= download_f32(&dp_pref_dev)?
                .iter()
                .all(|&v| v == 0.0 && v.is_finite());
            all_ign_zero &= download_f32(&dp_roll_dev)?
                .iter()
                .all(|&v| v == 0.0 && v.is_finite());
            for cp in sh_gpu.params() {
                if cp.name.starts_with("inv_dynamics.") {
                    all_ign_zero &= download_f32(cp.grad_f32.as_ref().unwrap())?
                        .iter()
                        .all(|&v| v == 0.0 && v.is_finite());
                }
            }

            rows.push(SelfTestRow::from_finite_diff(
                "cuda_step_jepa_inv_dyn",
                "step",
                max_d,
                fin && all_ign_zero,
                TOL_FP32,
            ));
        }

        // 11c. cuda_step_jepa_phase2_2step: 2-step V4 Phase 2 with AfMuon + WeakSigreg.
        {
            let v4_cfg = ExperimentConfig {
                name: "self_test_v4_phase2".to_string(),
                tier: "test".to_string(),
                model: v4_cfg_model.clone(),
                train: TrainConfig {
                    optimizer: OptimizerKind::AfMuon,
                    reg_mode: RegMode::WeakSigreg,
                    use_vicreg_reg: false,
                    use_sigreg: true,
                    lambda_sigreg: 0.1,
                    sigreg_num_slices: 8,
                    lambda_halt: 0.2,
                    lambda_inv: 0.3,
                    step_qa_frac: 1.0,
                    endpoint_loss_weight: 0.25,
                    cosine_k: 4.0,
                    batch_size: 2,
                    grad_accum_steps: 1,
                    lr: 1e-3,
                    weight_decay: 0.01,
                    grad_clip: 1.0,
                    ..TrainConfig::default()
                },
                data: None,
            };
            let mut init_rng = ChaCha20Rng::new(20_261_230);
            let mut on_cpu = JEPAReasoner::new_phase2_sst(&v4_cfg_model, &mut init_rng)?;
            let mut tgt_cpu = on_cpu.clone();
            tgt_cpu.step_heads = None;
            let mut on_gpu = CudaReasoner::from_cpu(&v4_gpu, &on_cpu, true)?;
            let mut tgt_gpu = CudaReasoner::from_cpu(&v4_gpu, &tgt_cpu, false)?;

            let shapes_owned: Vec<(String, Vec<usize>)> = on_cpu
                .named_shapes()
                .into_iter()
                .map(|(n, s)| (n.to_string(), s.to_vec()))
                .collect();
            let shapes_refs: Vec<(&str, &[usize])> = shapes_owned
                .iter()
                .map(|(n, s)| (n.as_str(), s.as_slice()))
                .collect();
            let meta =
                build_param_group_meta(&shapes_refs, v4_cfg.train.weight_decay, 1.0, 1.0, 1.0);
            let muon_hp = MuonHyperparams::from_train_config(&v4_cfg.train);
            let init_data: Vec<Vec<f32>> = on_cpu
                .named_params()
                .into_iter()
                .map(|(_, d)| d.to_vec())
                .collect();
            let init_refs: Vec<&[f32]> = init_data.iter().map(Vec::as_slice).collect();
            let mut opt_cpu = HybridOptimizerState::new(
                &shapes_refs,
                &init_refs,
                meta.clone(),
                OptimizerKind::AfMuon,
                muon_hp,
            );
            let mut opt_gpu = CudaHybridOptimizer::new(
                &v4_stream,
                &shapes_refs,
                meta,
                OptimizerKind::AfMuon,
                muon_hp,
            )?;

            let batches = [
                vec![
                    StepQaRecord {
                        q_ids: vec![1, 5, 9, 13],
                        domain_id: 0,
                        constraint_id: STEP_QA_IGNORE_LABEL,
                        action_id: 2,
                        step_spans: vec![(0, 2), (2, 3), (5, 2)],
                        step_tok_ids: vec![2, 4, 6, 8, 10, 12, 14],
                        ans_ids: vec![3, 7],
                    },
                    StepQaRecord {
                        q_ids: vec![2, 6, 10],
                        domain_id: STEP_QA_IGNORE_LABEL,
                        constraint_id: 3,
                        action_id: STEP_QA_IGNORE_LABEL,
                        step_spans: vec![(0, 2), (2, 2)],
                        step_tok_ids: vec![1, 3, 5, 7],
                        ans_ids: vec![9, 11],
                    },
                ],
                vec![
                    StepQaRecord {
                        q_ids: vec![4, 8, 12, 16, 20],
                        domain_id: 2,
                        constraint_id: 1,
                        action_id: 4,
                        step_spans: vec![(0, 3)],
                        step_tok_ids: vec![15, 17, 19],
                        ans_ids: vec![21, 23],
                    },
                    StepQaRecord {
                        q_ids: vec![3, 6],
                        domain_id: 1,
                        constraint_id: STEP_QA_IGNORE_LABEL,
                        action_id: 0,
                        step_spans: vec![(0, 2), (2, 1), (3, 2)],
                        step_tok_ids: vec![22, 24, 26, 28, 30],
                        ans_ids: vec![25, 27],
                    },
                ],
            ];
            let mut dir_rng = ChaCha20Rng::new(20_261_231);
            let dirs = sample_sigreg_dirs(
                v4_cfg_model.d_model,
                v4_cfg.train.sigreg_num_slices,
                &mut dir_rng,
            );
            let fixed = Some((dirs.as_slice(), SIGREG_NUM_KNOTS, SIGREG_T_MAX));
            let mut dummy_rng = ChaCha20Rng::new(77);
            let mut max_loss_diff = 0.0f32;
            let mut fin = true;

            for batch in &batches {
                let chosen: Vec<&StepQaRecord> = batch.iter().collect();
                on_cpu.zero_grad();
                let (m_cpu, _) = step_qa_step_traced(
                    &v4_cfg,
                    &mut on_cpu,
                    &tgt_cpu,
                    &cpu,
                    &chosen,
                    1.0,
                    &mut dummy_rng,
                    fixed,
                    false,
                )?;
                on_gpu.zero_grad_async()?;
                v4_gpu.metrics.zero_async()?;
                let _ = phase2_step_qa_cuda_traced(
                    &v4_cfg,
                    &mut on_gpu,
                    &mut tgt_gpu,
                    &mut v4_gpu,
                    &chosen,
                    1.0,
                    &mut dummy_rng,
                    fixed,
                    false,
                    true,
                    false,
                )?;
                let mh = v4_gpu.metrics.read_host()?;
                let l_gpu = mh[MetricSlot::StepJepaLoss as usize]
                    + mh[MetricSlot::InvLoss as usize]
                    + mh[MetricSlot::HaltLoss as usize]
                    + mh[MetricSlot::RegLoss as usize];
                fin &= l_gpu.is_finite()
                    && m_cpu.total.is_finite()
                    && l_gpu > 0.0
                    && m_cpu.total > 0.0;
                max_loss_diff = max_loss_diff.max((l_gpu - m_cpu.total as f32).abs());

                {
                    let mut pg = on_cpu.named_params_grads_mut();
                    let mut ps: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
                    let mut gs: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
                    for (_, _, p, g) in &mut pg {
                        ps.push(&mut **p);
                        gs.push(&mut **g);
                    }
                    opt_cpu.step_all(
                        &mut ps,
                        &mut gs,
                        1.0,
                        v4_cfg.train.lr as f32,
                        v4_cfg.train.grad_clip as f32,
                    )?;
                    let on_n = on_cpu.named_params();
                    let mut tg_n = tgt_cpu.named_params_mut();
                    ema_update_backbone(&on_n, &mut tg_n, 0.99);
                }
                {
                    let mut pm = on_gpu.params_mut();
                    opt_gpu.step_all(
                        &mut v4_gpu,
                        &mut pm,
                        1.0,
                        v4_cfg.train.lr as f32,
                        v4_cfg.train.grad_clip as f32,
                    )?;
                }
                ema_update_backbone_cuda(&v4_gpu, &on_gpu, &mut tgt_gpu, 0.99)?;
            }

            let mut on_sync = on_cpu.clone();
            let mut tgt_sync = tgt_cpu.clone();
            on_gpu.sync_to_cpu(&mut on_sync)?;
            tgt_gpu.sync_to_cpu(&mut tgt_sync)?;
            let mut max_w_diff = 0.0f32;
            for ((_, a), (_, b)) in on_sync
                .named_params()
                .into_iter()
                .zip(on_cpu.named_params())
            {
                let (d, f) = max_abs_diff_slice(a, b);
                fin &= f;
                max_w_diff = max_w_diff.max(d);
            }
            for ((_, a), (_, b)) in tgt_sync
                .named_params()
                .into_iter()
                .zip(tgt_cpu.named_params())
            {
                let (d, f) = max_abs_diff_slice(a, b);
                fin &= f;
                max_w_diff = max_w_diff.max(d);
            }
            fin &= tgt_sync.step_heads.is_none() && max_w_diff.is_finite();

            rows.push(SelfTestRow::from_finite_diff(
                "cuda_step_jepa_phase2_2step",
                "e2e",
                max_loss_diff.max(max_w_diff),
                fin,
                TOL_BF16_BWD,
            ));
        }
    }

    #[cfg(feature = "weave-profile")]
    {
        use crate::train::weave_profile::{WeaveProfileConfig, WeaveReport};
        let cfg = match weave_out {
            Some(p) => WeaveProfileConfig::from_cli(p.to_path_buf(), 1)?,
            None => WeaveProfileConfig {
                out_path: std::path::PathBuf::new(),
                steps: 1,
                max_slices: 64,
                slice_cap: 128,
            },
        };
        gpu.enable_weave_profile(cfg.max_slices, cfg.slice_cap)?;
        gpu.set_weave_active(true)?;
        let (b, h, t, hd) = (1usize, 2usize, 16usize, 16usize);
        let q = upload_bf16(&stream, &fill_uniform(&mut rng, b * h * t * hd, 0.5))?;
        let k = upload_bf16(&stream, &fill_uniform(&mut rng, b * h * t * hd, 0.5))?;
        let v = upload_bf16(&stream, &fill_uniform(&mut rng, b * h * t * hd, 0.5))?;
        let out = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&stream), b * h * t * hd)?;
        let lse = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&stream), b * h * t)?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        // SAFETY: Buffers match BHSD `[1, 2, 16, 16]`.
        unsafe {
            gpu.launch_flash_attn_prefill_fwd(
                q.ptr(),
                k.ptr(),
                v.ptr(),
                b,
                t,
                h,
                hd,
                true,
                None,
                t,
                None,
                None,
                scale,
                out.ptr(),
                lse.ptr(),
            )?;
        }
        gpu.synchronize()?;
        let (raw, ms, sc) = gpu.download_weave_raw()?;
        gpu.set_weave_active(false)?;
        let report = WeaveReport::from_raw_slices(&raw, ms, sc);
        if let Some(out_path) = weave_out {
            print!("{}", report.format_table());
            report.write_chrome_trace_json(out_path, &raw)?;
        }
        rows.push(SelfTestRow {
            name: "cuda_weave_profile_capture".to_string(),
            category: "profile",
            max_abs_diff: report.captured_events as f32,
            tolerance: 1.0,
            finite: true,
            passed: report.captured_events > 0,
        });
    }
    #[cfg(not(feature = "weave-profile"))]
    let _ = weave_out;

    Ok(rows)
}
