//! `NumericBridge`-style per-layer cross-backend parity verifier (`arXiv:2612.41334`).
//!
//! Traces forward layers, rollout steps, loss, and per-parameter gradients on `CpuBackend`
//! (`FP32` oracle) vs candidate (`CudaBackend` `BF16` or a second independent `CpuBackend`
//! pass for GPU-free CI checks), pinpointing `first_divergent_stage` and classifying root causes.
//! Strictly pure `std` with **0 `unsafe`** blocks and `f64` internal accumulation.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use crate::backend::{CpuBackend, DeviceSpec};
use crate::config::ExperimentConfig;
use crate::error::{AppError, Result};
use crate::io::checkpoint::load_model_safetensors;
use crate::io::json::{JsonValue, to_json_string};
use crate::io::qa_pack::{STEP_QA_IGNORE_LABEL, StepQaRecord};
use crate::model::{DualTalker, JEPAReasoner, MonoTalker, ReasonerPhase1};
use crate::rng::ChaCha20Rng;
use crate::train::phase2::{
    SIGREG_NUM_KNOTS, SIGREG_T_MAX, rollout_sst_step_traced, sample_sigreg_dirs,
    step_qa_step_traced,
};

/// Training stage traced by `jepa-rs parity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityMode {
    Phase1,
    Phase2,
    Mono,
    Dual,
}

impl ParityMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Phase1 => "phase1",
            Self::Phase2 => "phase2",
            Self::Mono => "mono",
            Self::Dual => "dual",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "phase1" => Ok(Self::Phase1),
            "phase2" => Ok(Self::Phase2),
            "mono" => Ok(Self::Mono),
            "dual" => Ok(Self::Dual),
            other => Err(AppError::InvalidInput(format!(
                "invalid parity mode '{other}' (expected phase1, phase2, mono, or dual)"
            ))),
        }
    }
}

/// Root-cause classification for a compared stage following `NumericBridge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DivergenceCategory {
    Ok,
    NanOrInf,
    LayoutOrIndexing,
    NormOrScaleMismatch,
    Bf16RoundingDrift,
}

impl DivergenceCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::NanOrInf => "nan_or_inf",
            Self::LayoutOrIndexing => "layout_or_indexing",
            Self::NormOrScaleMismatch => "norm_or_scale_mismatch",
            Self::Bf16RoundingDrift => "bf16_rounding_drift",
        }
    }
}

/// Numeric error metrics between reference (`a`) and candidate (`b`) tensors.
#[derive(Debug, Clone, Copy)]
pub struct StageMetrics {
    pub max_abs_err: f32,
    pub mean_abs_err: f32,
    pub rmse: f32,
    pub rel_l2_err: f32,
    pub cosine_sim: f64,
    pub nan_inf_count: usize,
}

/// Comparison result for one named trace stage.
#[derive(Debug, Clone)]
pub struct StageDiff {
    pub stage: String,
    pub metrics: StageMetrics,
    pub passed: bool,
    pub category: DivergenceCategory,
}

/// Comparison report for a single parity phase.
#[derive(Debug, Clone)]
pub struct ParityPhaseReport {
    pub phase: String,
    pub passed: bool,
    pub first_divergent_stage: Option<String>,
    pub first_divergent_category: DivergenceCategory,
    pub stages: Vec<StageDiff>,
}

/// Configuration for `run_parity`.
#[derive(Debug, Clone)]
pub struct ParityArgs {
    pub mode: ParityMode,
    pub device: String,
    pub ckpt_path: Option<PathBuf>,
    pub target_ckpt_path: Option<PathBuf>,
    pub seed: u64,
    pub cos_tol: f64,
    pub abs_tol: f32,
    pub json_out: Option<PathBuf>,
}

/// Aggregate parity report returned by `run_parity`.
#[derive(Debug, Clone)]
pub struct ParityReport {
    pub mode: String,
    pub ref_backend: String,
    pub cand_backend: String,
    pub cos_tol: f64,
    pub abs_tol: f32,
    pub passed: bool,
    pub phases: Vec<ParityPhaseReport>,
}

/// Compute error metrics between two slices using `f64` internal accumulation.
pub fn compute_stage_metrics(a: &[f32], b: &[f32]) -> StageMetrics {
    let n = a.len().min(b.len());
    if n == 0 {
        return StageMetrics {
            max_abs_err: 0.0,
            mean_abs_err: 0.0,
            rmse: 0.0,
            rel_l2_err: 0.0,
            cosine_sim: 1.0,
            nan_inf_count: 0,
        };
    }

    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_a = 0.0f64;
    let mut sum_sq_b = 0.0f64;
    let mut dot = 0.0f64;
    let mut nan_inf = 0usize;

    for i in 0..n {
        let va = a[i];
        let vb = b[i];
        if !va.is_finite() || !vb.is_finite() {
            nan_inf += 1;
            continue;
        }
        let diff = (va - vb).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        let fa = va as f64;
        let fb = vb as f64;
        let df = fa - fb;
        sum_abs += diff as f64;
        sum_sq_err += df * df;
        sum_sq_a += fa * fa;
        sum_sq_b += fb * fb;
        dot += fa * fb;
    }

    let denom_n = (n - nan_inf).max(1) as f64;
    let mean_abs = (sum_abs / denom_n) as f32;
    let rmse = (sum_sq_err / denom_n).sqrt() as f32;
    let norm_a = sum_sq_a.sqrt();
    let norm_b = sum_sq_b.sqrt();
    let rel_l2 = if norm_a > 1e-12 {
        (sum_sq_err.sqrt() / norm_a) as f32
    } else {
        sum_sq_err.sqrt() as f32
    };
    let cosine = if nan_inf > 0 && n == nan_inf {
        0.0
    } else if norm_a <= 1e-12 && norm_b <= 1e-12 {
        1.0
    } else if norm_a <= 1e-12 || norm_b <= 1e-12 {
        0.0
    } else {
        (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
    };

    StageMetrics {
        max_abs_err: max_abs,
        mean_abs_err: mean_abs,
        rmse,
        rel_l2_err: rel_l2,
        cosine_sim: cosine,
        nan_inf_count: nan_inf,
    }
}

/// Classify a stage's pass/fail status and root-cause category.
pub fn classify_stage(m: &StageMetrics, cos_tol: f64, abs_tol: f32) -> (bool, DivergenceCategory) {
    if m.nan_inf_count > 0 {
        return (false, DivergenceCategory::NanOrInf);
    }
    let passed = (1.0 - m.cosine_sim) <= cos_tol && m.max_abs_err <= abs_tol;
    if passed {
        return (true, DivergenceCategory::Ok);
    }
    let cat = if m.cosine_sim < 0.90 {
        DivergenceCategory::LayoutOrIndexing
    } else if m.cosine_sim >= 0.999 && m.rel_l2_err > 0.02 {
        DivergenceCategory::NormOrScaleMismatch
    } else {
        DivergenceCategory::Bf16RoundingDrift
    };
    (false, cat)
}

/// Compare an ordered list of named `(stage, ref, cand)` tensor pairs.
pub fn compare_stages(
    phase: &str,
    pairs: &[(&str, &[f32], &[f32])],
    cos_tol: f64,
    abs_tol: f32,
) -> ParityPhaseReport {
    let mut stages = Vec::with_capacity(pairs.len());
    for &(name, a, b) in pairs {
        let metrics = compute_stage_metrics(a, b);
        let (passed, category) = classify_stage(&metrics, cos_tol, abs_tol);
        stages.push(StageDiff {
            stage: name.to_string(),
            metrics,
            passed,
            category,
        });
    }
    let first_bad = stages.iter().find(|s| !s.passed);
    let passed = first_bad.is_none();
    let (first_divergent_stage, first_divergent_category) = match first_bad {
        Some(s) => (Some(s.stage.clone()), s.category),
        None => (None, DivergenceCategory::Ok),
    };
    ParityPhaseReport {
        phase: phase.to_string(),
        passed,
        first_divergent_stage,
        first_divergent_category,
        stages,
    }
}

fn compare_owned_traces(
    phase: &str,
    ref_stages: &[(String, Vec<f32>)],
    cand_stages: &[(String, Vec<f32>)],
    cos_tol: f64,
    abs_tol: f32,
) -> Result<ParityPhaseReport> {
    if ref_stages.len() != cand_stages.len() {
        return Err(AppError::Format(format!(
            "parity trace stage count mismatch: ref={} vs cand={}",
            ref_stages.len(),
            cand_stages.len()
        )));
    }
    let mut pairs: Vec<(&str, &[f32], &[f32])> = Vec::with_capacity(ref_stages.len());
    for ((rn, rv), (cn, cv)) in ref_stages.iter().zip(cand_stages.iter()) {
        if rn != cn {
            return Err(AppError::Format(format!(
                "parity trace stage name mismatch: ref='{rn}' vs cand='{cn}'"
            )));
        }
        if rv.len() != cv.len() {
            return Err(AppError::ShapeMismatch {
                name: format!("parity.{rn}"),
                expected: vec![rv.len()],
                got: vec![cv.len()],
            });
        }
        pairs.push((rn.as_str(), rv.as_slice(), cv.as_slice()));
    }
    Ok(compare_stages(phase, &pairs, cos_tol, abs_tol))
}

fn append_named_grads(stages: &mut Vec<(String, Vec<f32>)>, grads: &[(&str, &[f32])]) {
    let total_elems: usize = grads.iter().map(|(_, g)| g.len()).sum();
    let mut all = Vec::with_capacity(total_elems);
    for &(name, g) in grads {
        stages.push((format!("grad.{name}"), g.to_vec()));
        all.extend_from_slice(g);
    }
    stages.push(("param_grads.all".to_string(), all));
}

#[cfg(feature = "cuda")]
fn append_cuda_grads(
    stages: &mut Vec<(String, Vec<f32>)>,
    params: &[&crate::model::cuda_model::CudaParam],
) -> Result<()> {
    let total_elems: usize = params.iter().map(|p| p.numel).sum();
    let mut all = Vec::with_capacity(total_elems);
    for p in params {
        let g_buf = p.grad_f32.as_ref().ok_or_else(|| {
            AppError::InvalidInput(format!("CudaParam '{}' has no grad_f32 buffer", p.name))
        })?;
        let mut host = vec![0.0f32; p.numel];
        g_buf.download(&mut host)?;
        stages.push((format!("grad.{}", p.name), host.clone()));
        all.extend_from_slice(&host);
    }
    stages.push(("param_grads.all".to_string(), all));
    Ok(())
}

fn synthetic_tokens(rng: &mut ChaCha20Rng, n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|_| rng.next_u32() % (vocab as u32)).collect()
}

fn synthetic_targets(rng: &mut ChaCha20Rng, n: usize, vocab: usize) -> Vec<i32> {
    (0..n)
        .map(|i| {
            if i % 7 == 6 {
                -100
            } else {
                (rng.next_u32() % (vocab as u32)) as i32
            }
        })
        .collect()
}

fn synthetic_latents(rng: &mut ChaCha20Rng, rows: usize, d_model: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * d_model);
    for _ in 0..rows {
        let row: Vec<f32> = (0..d_model).map(|_| rng.next_normal_f32()).collect();
        let norm_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = if norm_sq > 1e-12 {
            (1.0 / norm_sq.sqrt()) as f32
        } else {
            0.0
        };
        for v in row {
            out.push(v * inv);
        }
    }
    out
}

fn run_parity_phase1(
    cfg: &ExperimentConfig,
    args: &ParityArgs,
    device_spec: DeviceSpec,
) -> Result<(String, ParityPhaseReport)> {
    let b = cfg.train.batch_size.clamp(1, 2);
    let t = cfg.model.ctx_len.clamp(4, 32);
    let rows = b * t;

    let mut init_rng = ChaCha20Rng::new(args.seed);
    let mut model_ref = ReasonerPhase1::new(&cfg.model, &mut init_rng)?;
    if let Some(ref ckpt) = args.ckpt_path {
        let state = load_model_safetensors(ckpt)?;
        model_ref.load_safetensors(&state)?;
    }

    let mut data_rng = ChaCha20Rng::new(args.seed.wrapping_add(101));
    let input_ids = synthetic_tokens(&mut data_rng, rows, cfg.model.vocab_size);
    let targets = synthetic_targets(&mut data_rng, rows, cfg.model.vocab_size);

    let mut model_cand_cpu = model_ref.clone();
    let cpu = CpuBackend;
    model_ref.zero_grad();
    let (mut ref_stages, _, _) =
        model_ref.trace_forward_bwd(&cpu, &input_ids, &targets, b, t, 1.0)?;
    append_named_grads(&mut ref_stages, &model_ref.named_grads());

    let (cand_label, cand_stages) = match device_spec {
        DeviceSpec::Cpu => {
            model_cand_cpu.zero_grad();
            let (mut cs, _, _) =
                model_cand_cpu.trace_forward_bwd(&cpu, &input_ids, &targets, b, t, 1.0)?;
            append_named_grads(&mut cs, &model_cand_cpu.named_grads());
            ("cpu(fp32)".to_string(), cs)
        }
        DeviceSpec::Cuda(ordinal) => {
            #[cfg(feature = "cuda")]
            {
                use crate::backend::cuda::{CudaBackend, GradCheckpointMode};
                use crate::model::cuda_model::CudaReasonerPhase1;
                let mut gpu = CudaBackend::new(ordinal, &cfg.model, b, GradCheckpointMode::Off)?;
                let mut gpu_model = CudaReasonerPhase1::from_cpu(&gpu, &model_cand_cpu)?;
                gpu_model.zero_grad_async()?;
                let (mut cs, _) =
                    gpu_model.trace_forward_bwd(&mut gpu, &input_ids, &targets, b, t, 1.0)?;
                append_cuda_grads(&mut cs, &gpu_model.params())?;
                (
                    format!("cuda:{ordinal}({})", gpu.half_precision().name()),
                    cs,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ordinal;
                return Err(AppError::Cuda(
                    "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
                ));
            }
        }
    };

    let report = compare_owned_traces(
        "phase1",
        &ref_stages,
        &cand_stages,
        args.cos_tol,
        args.abs_tol,
    )?;
    Ok((cand_label, report))
}

fn synthetic_step_qa_batch(
    cfg: &ExperimentConfig,
    batch_size: usize,
    seed: u64,
) -> Result<Vec<StepQaRecord>> {
    if cfg.model.ctx_len < 2 {
        return Err(AppError::InvalidInput(format!(
            "synthetic_step_qa_batch: ctx_len ({}) must be >= 2",
            cfg.model.ctx_len
        )));
    }
    let mut data_rng = ChaCha20Rng::new(seed);
    let vocab = cfg.model.vocab_size as u32;
    let max_k = cfg.model.step_max_k.clamp(1, cfg.model.ctx_len - 1);
    let q_len = cfg.model.ctx_len.saturating_sub(max_k).clamp(1, 16);
    let step_len = cfg.model.ctx_len.clamp(1, 6);
    let mut records = Vec::with_capacity(batch_size);
    for bi in 0..batch_size {
        let step_k = if bi == 0 { max_k } else { (max_k - 1).max(1) };
        let q_ids: Vec<u16> = (0..q_len)
            .map(|_| (data_rng.next_u32() % vocab) as u16)
            .collect();
        let mut step_spans = Vec::with_capacity(step_k);
        let mut step_tok_ids = Vec::with_capacity(step_k * step_len);
        for _ in 0..step_k {
            let off = step_tok_ids.len() as u16;
            for _ in 0..step_len {
                step_tok_ids.push((data_rng.next_u32() % vocab) as u16);
            }
            step_spans.push((off, step_len as u16));
        }
        let ans_ids: Vec<u16> = (0..2)
            .map(|_| (data_rng.next_u32() % vocab) as u16)
            .collect();
        let domain_id = if cfg.model.domain_classes > 0 && bi % 2 == 0 {
            (data_rng.next_u32() as usize % cfg.model.domain_classes) as u16
        } else {
            STEP_QA_IGNORE_LABEL
        };
        let constraint_id = if cfg.model.constraint_classes > 0 && (batch_size == 1 || bi % 2 == 1)
        {
            (data_rng.next_u32() as usize % cfg.model.constraint_classes) as u16
        } else {
            STEP_QA_IGNORE_LABEL
        };
        let action_id = if cfg.model.action_classes > 0 && bi % 2 == 0 {
            (data_rng.next_u32() as usize % cfg.model.action_classes) as u16
        } else {
            STEP_QA_IGNORE_LABEL
        };
        records.push(StepQaRecord {
            q_ids,
            domain_id,
            constraint_id,
            action_id,
            step_spans,
            step_tok_ids,
            ans_ids,
        });
    }
    Ok(records)
}

fn run_parity_phase2_v4(
    cfg: &ExperimentConfig,
    args: &ParityArgs,
    device_spec: DeviceSpec,
) -> Result<(String, ParityPhaseReport)> {
    let b = cfg.train.batch_size.clamp(1, 2);

    let mut online_rng = ChaCha20Rng::new(args.seed);
    let mut online_ref = JEPAReasoner::new_phase2_sst(&cfg.model, &mut online_rng)?;
    if let Some(ref ckpt) = args.ckpt_path {
        let state = load_model_safetensors(ckpt)?;
        online_ref.load_safetensors(&state)?;
    }

    let target_ref = if let Some(ref tgt_ckpt) = args.target_ckpt_path {
        let mut t_rng = ChaCha20Rng::new(args.seed.wrapping_add(1));
        let mut tgt = JEPAReasoner::new_phase2_target(&cfg.model, &mut t_rng)?;
        let state = load_model_safetensors(tgt_ckpt)?;
        tgt.load_safetensors(&state)?;
        tgt
    } else if args.ckpt_path.is_some() {
        println!(
            "note: --ckpt provided without --target-ckpt; cloning online backbone into target (ignoring V4 step heads; pass --target-ckpt for full non-identical target coverage)"
        );
        let mut tgt = online_ref.clone();
        tgt.step_heads = None;
        tgt
    } else {
        let mut t_rng = ChaCha20Rng::new(args.seed.wrapping_add(1));
        JEPAReasoner::new_phase2_target(&cfg.model, &mut t_rng)?
    };

    let records = synthetic_step_qa_batch(cfg, b, args.seed.wrapping_add(202))?;
    let chosen: Vec<&StepQaRecord> = records.iter().collect();
    let mut dir_rng = ChaCha20Rng::new(args.seed.wrapping_add(303));
    let dirs = sample_sigreg_dirs(cfg.model.d_model, cfg.train.sigreg_num_slices, &mut dir_rng);
    let fixed_dirs = Some((dirs.as_slice(), SIGREG_NUM_KNOTS, SIGREG_T_MAX));

    let mut online_cand_cpu = online_ref.clone();
    let target_cand_cpu = target_ref.clone();
    let cpu = CpuBackend;
    online_ref.zero_grad();
    let mut ref_reg_rng = ChaCha20Rng::new(args.seed.wrapping_add(404));
    let (metrics_ref, ref_trace) = step_qa_step_traced(
        cfg,
        &mut online_ref,
        &target_ref,
        &cpu,
        &chosen,
        1.0,
        &mut ref_reg_rng,
        fixed_dirs,
        true,
    )?;
    let _ = metrics_ref.total;
    let mut ref_stages = ref_trace.ok_or_else(|| {
        AppError::Format("step_qa_step_traced returned None with trace=true".to_string())
    })?;
    append_named_grads(&mut ref_stages, &online_ref.named_grads());

    let (cand_label, cand_stages) = match device_spec {
        DeviceSpec::Cpu => {
            online_cand_cpu.zero_grad();
            let mut cand_reg_rng = ChaCha20Rng::new(args.seed.wrapping_add(404));
            let (metrics_cand, cand_trace) = step_qa_step_traced(
                cfg,
                &mut online_cand_cpu,
                &target_cand_cpu,
                &cpu,
                &chosen,
                1.0,
                &mut cand_reg_rng,
                fixed_dirs,
                true,
            )?;
            let _ = metrics_cand.total;
            let mut cs = cand_trace.ok_or_else(|| {
                AppError::Format("step_qa_step_traced returned None with trace=true".to_string())
            })?;
            append_named_grads(&mut cs, &online_cand_cpu.named_grads());
            ("cpu(fp32)".to_string(), cs)
        }
        DeviceSpec::Cuda(ordinal) => {
            #[cfg(feature = "cuda")]
            {
                use crate::backend::cuda::{CudaBackend, GradCheckpointMode};
                use crate::model::cuda_model::CudaReasoner;
                use crate::train::cuda_trainer::phase2_step_qa_cuda_traced;
                let mut gpu = CudaBackend::new(ordinal, &cfg.model, b, GradCheckpointMode::Off)?;
                let mut gpu_online = CudaReasoner::from_cpu(&gpu, &online_cand_cpu, true)?;
                let mut gpu_target = CudaReasoner::from_cpu(&gpu, &target_cand_cpu, false)?;
                gpu_online.zero_grad_async()?;
                let mut cand_reg_rng = ChaCha20Rng::new(args.seed.wrapping_add(404));
                let cand_trace = phase2_step_qa_cuda_traced(
                    cfg,
                    &mut gpu_online,
                    &mut gpu_target,
                    &mut gpu,
                    &chosen,
                    1.0,
                    &mut cand_reg_rng,
                    fixed_dirs,
                    false,
                    true,
                    true,
                )?;
                let mut cs = cand_trace.ok_or_else(|| {
                    AppError::Format(
                        "phase2_step_qa_cuda_traced returned None with trace=true".to_string(),
                    )
                })?;
                append_cuda_grads(&mut cs, &gpu_online.params())?;
                (
                    format!("cuda:{ordinal}({})", gpu.half_precision().name()),
                    cs,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ordinal;
                return Err(AppError::Cuda(
                    "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
                ));
            }
        }
    };

    let report = compare_owned_traces(
        "phase2",
        &ref_stages,
        &cand_stages,
        args.cos_tol,
        args.abs_tol,
    )?;
    Ok((cand_label, report))
}

fn run_parity_phase2(
    cfg: &ExperimentConfig,
    args: &ParityArgs,
    device_spec: DeviceSpec,
) -> Result<(String, ParityPhaseReport)> {
    if cfg.model.has_step_jepa() || cfg.model.has_inv_dynamics() {
        return run_parity_phase2_v4(cfg, args, device_spec);
    }
    let b = cfg.train.batch_size.clamp(1, 2);
    let t = cfg.model.ctx_len.clamp(4, 32);
    let rollout_steps = cfg
        .model
        .latent_steps
        .min(4)
        .min(t.saturating_sub(2))
        .max(1);
    let t0 = (t - rollout_steps - 1).max(1);
    let valid_lens = vec![t; b];
    let t0s = vec![t0; b];
    let rollout_ks = vec![rollout_steps; b];

    let mut online_rng = ChaCha20Rng::new(args.seed);
    let mut online_ref = JEPAReasoner::new_phase2_sst(&cfg.model, &mut online_rng)?;
    if let Some(ref ckpt) = args.ckpt_path {
        let state = load_model_safetensors(ckpt)?;
        online_ref.load_safetensors(&state)?;
    }

    let target_ref = if let Some(ref tgt_ckpt) = args.target_ckpt_path {
        let mut t_rng = ChaCha20Rng::new(args.seed.wrapping_add(1));
        let mut tgt = JEPAReasoner::new_phase2_sst(&cfg.model, &mut t_rng)?;
        let state = load_model_safetensors(tgt_ckpt)?;
        tgt.load_safetensors(&state)?;
        tgt
    } else if args.ckpt_path.is_some() {
        println!(
            "note: --ckpt provided without --target-ckpt; cloning online into target (pass --target-ckpt for full non-identical target coverage)"
        );
        online_ref.clone()
    } else {
        let mut t_rng = ChaCha20Rng::new(args.seed.wrapping_add(1));
        JEPAReasoner::new_phase2_sst(&cfg.model, &mut t_rng)?
    };

    let mut data_rng = ChaCha20Rng::new(args.seed.wrapping_add(202));
    let padded_ids = synthetic_tokens(&mut data_rng, b * t, cfg.model.vocab_size);
    let mut dir_rng = ChaCha20Rng::new(args.seed.wrapping_add(303));
    let dirs_e = sample_sigreg_dirs(cfg.model.d_model, cfg.train.sigreg_num_slices, &mut dir_rng);
    let dirs_p = sample_sigreg_dirs(cfg.model.d_model, cfg.train.sigreg_num_slices, &mut dir_rng);
    let fixed_dirs = Some((
        dirs_e.as_slice(),
        dirs_p.as_slice(),
        SIGREG_NUM_KNOTS,
        SIGREG_T_MAX,
    ));

    let mut online_cand_cpu = online_ref.clone();
    let target_cand_cpu = target_ref.clone();
    let cpu = CpuBackend;
    online_ref.zero_grad();
    let mut ref_reg_rng = ChaCha20Rng::new(args.seed.wrapping_add(404));
    let (metrics_ref, ref_trace) = rollout_sst_step_traced(
        cfg,
        &mut online_ref,
        &target_ref,
        &cpu,
        &padded_ids,
        b,
        t,
        &valid_lens,
        &t0s,
        &rollout_ks,
        1.0,
        &mut ref_reg_rng,
        fixed_dirs,
    )?;
    let mut ref_stages = ref_trace.stages;
    ref_stages.push(("loss".to_string(), vec![metrics_ref.total as f32]));
    append_named_grads(&mut ref_stages, &online_ref.named_grads());

    let (cand_label, cand_stages) = match device_spec {
        DeviceSpec::Cpu => {
            online_cand_cpu.zero_grad();
            let mut cand_reg_rng = ChaCha20Rng::new(args.seed.wrapping_add(404));
            let (metrics_cand, cand_trace) = rollout_sst_step_traced(
                cfg,
                &mut online_cand_cpu,
                &target_cand_cpu,
                &cpu,
                &padded_ids,
                b,
                t,
                &valid_lens,
                &t0s,
                &rollout_ks,
                1.0,
                &mut cand_reg_rng,
                fixed_dirs,
            )?;
            let mut cs = cand_trace.stages;
            cs.push(("loss".to_string(), vec![metrics_cand.total as f32]));
            append_named_grads(&mut cs, &online_cand_cpu.named_grads());
            ("cpu(fp32)".to_string(), cs)
        }
        DeviceSpec::Cuda(ordinal) => {
            #[cfg(feature = "cuda")]
            {
                use crate::backend::cuda::{CudaBackend, GradCheckpointMode};
                use crate::model::cuda_model::CudaReasoner;
                use crate::train::cuda_trainer::phase2_rollout_sst_cuda_traced;
                let mut gpu = CudaBackend::new(ordinal, &cfg.model, b, GradCheckpointMode::Off)?;
                let mut gpu_online = CudaReasoner::from_cpu(&gpu, &online_cand_cpu, true)?;
                let mut gpu_target = CudaReasoner::from_cpu(&gpu, &target_cand_cpu, false)?;
                gpu_online.zero_grad_async()?;
                let mut cand_reg_rng = ChaCha20Rng::new(args.seed.wrapping_add(404));
                let cand_trace = phase2_rollout_sst_cuda_traced(
                    cfg,
                    &mut gpu_online,
                    &mut gpu_target,
                    &mut gpu,
                    &padded_ids,
                    b,
                    t,
                    &valid_lens,
                    &t0s,
                    &rollout_ks,
                    1.0,
                    &mut cand_reg_rng,
                    fixed_dirs,
                )?;
                let mut cs = cand_trace.stages;
                append_cuda_grads(&mut cs, &gpu_online.params())?;
                (
                    format!("cuda:{ordinal}({})", gpu.half_precision().name()),
                    cs,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ordinal;
                return Err(AppError::Cuda(
                    "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
                ));
            }
        }
    };

    let report = compare_owned_traces(
        "phase2",
        &ref_stages,
        &cand_stages,
        args.cos_tol,
        args.abs_tol,
    )?;
    Ok((cand_label, report))
}

fn run_parity_mono(
    cfg: &ExperimentConfig,
    args: &ParityArgs,
    device_spec: DeviceSpec,
) -> Result<(String, ParityPhaseReport)> {
    let b = cfg.train.batch_size.clamp(1, 2);
    let m = cfg.model.latent_steps.clamp(2, 8);
    let rows = b * m;

    let mut init_rng = ChaCha20Rng::new(args.seed);
    let mut model_ref = MonoTalker::new(&cfg.model, &mut init_rng)?;
    if let Some(ref ckpt) = args.ckpt_path {
        let state = load_model_safetensors(ckpt)?;
        model_ref.load_safetensors(&state)?;
    }

    let mut data_rng = ChaCha20Rng::new(args.seed.wrapping_add(505));
    let latents = synthetic_latents(&mut data_rng, rows, cfg.model.d_model);
    let targets = synthetic_targets(&mut data_rng, rows, cfg.model.vocab_size);

    let mut model_cand_cpu = model_ref.clone();
    let cpu = CpuBackend;
    model_ref.zero_grad();
    let (mut ref_stages, _) =
        model_ref.trace_forward_bwd(&cpu, &latents, b, m, &targets, m, None)?;
    append_named_grads(&mut ref_stages, &model_ref.named_grads());

    let (cand_label, cand_stages) = match device_spec {
        DeviceSpec::Cpu => {
            model_cand_cpu.zero_grad();
            let (mut cs, _) =
                model_cand_cpu.trace_forward_bwd(&cpu, &latents, b, m, &targets, m, None)?;
            append_named_grads(&mut cs, &model_cand_cpu.named_grads());
            ("cpu(fp32)".to_string(), cs)
        }
        DeviceSpec::Cuda(ordinal) => {
            #[cfg(feature = "cuda")]
            {
                use std::rc::Rc;

                use crate::backend::cuda::{CudaBackend, DeviceBuf, GradCheckpointMode};
                use crate::model::cuda_model::CudaMonoTalker;
                let mut gpu = CudaBackend::new(ordinal, &cfg.model, b, GradCheckpointMode::Off)?;
                let mut gpu_model = CudaMonoTalker::from_cpu(&gpu, &model_cand_cpu)?;
                gpu_model.zero_grad_async()?;
                let hp = gpu.half_precision();
                let bits: Vec<u16> = latents.iter().map(|&v| hp.f32_to_bits(v)).collect();
                let mut lat_dev = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), bits.len())?;
                lat_dev.upload(&bits)?;
                let (mut cs, _) =
                    gpu_model.trace_forward_bwd(&mut gpu, &lat_dev, b, m, &targets, m, 1.0)?;
                append_cuda_grads(&mut cs, &gpu_model.params())?;
                (format!("cuda:{ordinal}({})", hp.name()), cs)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ordinal;
                return Err(AppError::Cuda(
                    "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
                ));
            }
        }
    };

    let report = compare_owned_traces(
        "mono",
        &ref_stages,
        &cand_stages,
        args.cos_tol,
        args.abs_tol,
    )?;
    Ok((cand_label, report))
}

fn run_parity_dual(
    cfg: &ExperimentConfig,
    args: &ParityArgs,
    device_spec: DeviceSpec,
) -> Result<(String, ParityPhaseReport)> {
    println!(
        "note: parity mode forces context_dropout_p=0.0, lora_dropout=0.0 to align CPU ChaCha20Rng and CUDA Philox RNG"
    );
    let b = cfg.train.batch_size.clamp(1, 2);
    let t = cfg.model.ctx_len.clamp(4, 32);
    let m = cfg.model.latent_steps.clamp(2, 8);
    let q_rows = b * t;
    let kv_rows = b * m;

    let mut init_rng = ChaCha20Rng::new(args.seed);
    let mut model_ref = DualTalker::new(&cfg.model, &mut init_rng)?;
    if let Some(ref ckpt) = args.ckpt_path {
        let state = load_model_safetensors(ckpt)?;
        model_ref.load_safetensors(&state)?;
    }

    let mut data_rng = ChaCha20Rng::new(args.seed.wrapping_add(606));
    let ctx_ids = synthetic_tokens(&mut data_rng, q_rows, cfg.model.vocab_size);
    let latents = synthetic_latents(&mut data_rng, kv_rows, cfg.model.d_model);
    let targets = synthetic_targets(&mut data_rng, q_rows, cfg.model.vocab_size);

    let mut model_cand_cpu = model_ref.clone();
    let cpu = CpuBackend;
    model_ref.zero_grad();
    let (mut ref_stages, _) = model_ref
        .trace_forward_bwd(&cpu, &ctx_ids, b, t, &latents, m, &targets, 0.0, true, None)?;
    append_named_grads(&mut ref_stages, &model_ref.named_grads());

    let (cand_label, cand_stages) = match device_spec {
        DeviceSpec::Cpu => {
            model_cand_cpu.zero_grad();
            let (mut cs, _) = model_cand_cpu
                .trace_forward_bwd(&cpu, &ctx_ids, b, t, &latents, m, &targets, 0.0, true, None)?;
            append_named_grads(&mut cs, &model_cand_cpu.named_grads());
            ("cpu(fp32)".to_string(), cs)
        }
        DeviceSpec::Cuda(ordinal) => {
            #[cfg(feature = "cuda")]
            {
                use std::rc::Rc;

                use crate::backend::cuda::{CudaBackend, DeviceBuf, GradCheckpointMode};
                use crate::model::cuda_model::CudaDualTalker;
                let mut gpu = CudaBackend::new(ordinal, &cfg.model, b, GradCheckpointMode::Off)?;
                let mut gpu_model = CudaDualTalker::from_cpu(&gpu, &model_cand_cpu)?;
                gpu_model.zero_grad_async()?;
                let hp = gpu.half_precision();
                let bits: Vec<u16> = latents.iter().map(|&v| hp.f32_to_bits(v)).collect();
                let mut lat_dev = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), bits.len())?;
                lat_dev.upload(&bits)?;
                let (mut cs, _) = gpu_model.trace_forward_bwd(
                    &mut gpu, &ctx_ids, b, t, &lat_dev, m, &targets, 0.0, true, 1.0,
                )?;
                append_cuda_grads(&mut cs, &gpu_model.params())?;
                (format!("cuda:{ordinal}({})", hp.name()), cs)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ordinal;
                return Err(AppError::Cuda(
                    "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
                ));
            }
        }
    };

    let report = compare_owned_traces(
        "dual",
        &ref_stages,
        &cand_stages,
        args.cos_tol,
        args.abs_tol,
    )?;
    Ok((cand_label, report))
}

/// Run end-to-end `NumericBridge` parity verification for the requested mode and backend.
pub fn run_parity(cfg: &ExperimentConfig, args: &ParityArgs) -> Result<ParityReport> {
    cfg.validate()?;
    let device_spec = DeviceSpec::parse(&args.device)?;
    if !args.cos_tol.is_finite() || args.cos_tol < 0.0 {
        return Err(AppError::InvalidInput(format!(
            "cos_tol must be finite and >= 0, got {}",
            args.cos_tol
        )));
    }
    if !args.abs_tol.is_finite() || args.abs_tol < 0.0 {
        return Err(AppError::InvalidInput(format!(
            "abs_tol must be finite and >= 0, got {}",
            args.abs_tol
        )));
    }

    let (cand_backend, phase_report) = match args.mode {
        ParityMode::Phase1 => run_parity_phase1(cfg, args, device_spec)?,
        ParityMode::Phase2 => run_parity_phase2(cfg, args, device_spec)?,
        ParityMode::Mono => run_parity_mono(cfg, args, device_spec)?,
        ParityMode::Dual => run_parity_dual(cfg, args, device_spec)?,
    };

    let report = ParityReport {
        mode: args.mode.as_str().to_string(),
        ref_backend: "cpu(fp32)".to_string(),
        cand_backend,
        cos_tol: args.cos_tol,
        abs_tol: args.abs_tol,
        passed: phase_report.passed,
        phases: vec![phase_report],
    };

    if let Some(ref json_path) = args.json_out {
        if let Some(parent) = json_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(json_path, report.to_json_string())?;
    }

    Ok(report)
}

impl ParityReport {
    /// Format a compact tabular parity report with `first_divergent_stage`.
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "parity: mode={} | ref={} vs cand={} | cos_tol={:.1e} abs_tol={:.1e} | verdict={}\n",
            self.mode,
            self.ref_backend,
            self.cand_backend,
            self.cos_tol,
            self.abs_tol,
            if self.passed { "PASS" } else { "FAIL" }
        ));
        for ph in &self.phases {
            let first = match &ph.first_divergent_stage {
                Some(s) => format!("{s} ({})", ph.first_divergent_category.as_str()),
                None => "none".to_string(),
            };
            out.push_str(&format!(
                "[{}] {} | first_div={}\n",
                ph.phase,
                if ph.passed { "PASS" } else { "FAIL" },
                first
            ));
            out.push_str(
                "  stage                                  1-cos      max_abs    rmse       rel_l2     nan  cat\n",
            );
            for sd in &ph.stages {
                let m = &sd.metrics;
                out.push_str(&format!(
                    "  {:<38} {:<10.2e} {:<10.2e} {:<10.2e} {:<10.2e} {:<4} {}\n",
                    sd.stage,
                    (1.0 - m.cosine_sim).max(0.0),
                    m.max_abs_err,
                    m.rmse,
                    m.rel_l2_err,
                    m.nan_inf_count,
                    sd.category.as_str(),
                ));
            }
        }
        out
    }

    /// Serialize this report to a `JsonValue`.
    pub fn to_json_value(&self) -> JsonValue {
        let phases: Vec<JsonValue> = self
            .phases
            .iter()
            .map(|ph| {
                let stages: Vec<JsonValue> = ph
                    .stages
                    .iter()
                    .map(|sd| {
                        let m = &sd.metrics;
                        let mut s = BTreeMap::new();
                        s.insert("stage".to_string(), JsonValue::String(sd.stage.clone()));
                        s.insert("passed".to_string(), JsonValue::Bool(sd.passed));
                        s.insert(
                            "category".to_string(),
                            JsonValue::String(sd.category.as_str().to_string()),
                        );
                        s.insert("cosine_sim".to_string(), JsonValue::Number(m.cosine_sim));
                        s.insert(
                            "one_minus_cos".to_string(),
                            JsonValue::Number((1.0 - m.cosine_sim).max(0.0)),
                        );
                        s.insert(
                            "max_abs_err".to_string(),
                            JsonValue::Number(m.max_abs_err as f64),
                        );
                        s.insert(
                            "mean_abs_err".to_string(),
                            JsonValue::Number(m.mean_abs_err as f64),
                        );
                        s.insert("rmse".to_string(), JsonValue::Number(m.rmse as f64));
                        s.insert(
                            "rel_l2_err".to_string(),
                            JsonValue::Number(m.rel_l2_err as f64),
                        );
                        s.insert(
                            "nan_inf_count".to_string(),
                            JsonValue::Number(m.nan_inf_count as f64),
                        );
                        JsonValue::Object(s)
                    })
                    .collect();

                let mut p = BTreeMap::new();
                p.insert("phase".to_string(), JsonValue::String(ph.phase.clone()));
                p.insert("passed".to_string(), JsonValue::Bool(ph.passed));
                p.insert(
                    "first_divergent_stage".to_string(),
                    match &ph.first_divergent_stage {
                        Some(s) => JsonValue::String(s.clone()),
                        None => JsonValue::Null,
                    },
                );
                p.insert(
                    "first_divergent_category".to_string(),
                    JsonValue::String(ph.first_divergent_category.as_str().to_string()),
                );
                p.insert("stages".to_string(), JsonValue::Array(stages));
                JsonValue::Object(p)
            })
            .collect();

        let mut root = BTreeMap::new();
        root.insert("mode".to_string(), JsonValue::String(self.mode.clone()));
        root.insert(
            "ref_backend".to_string(),
            JsonValue::String(self.ref_backend.clone()),
        );
        root.insert(
            "cand_backend".to_string(),
            JsonValue::String(self.cand_backend.clone()),
        );
        root.insert("cos_tol".to_string(), JsonValue::Number(self.cos_tol));
        root.insert(
            "abs_tol".to_string(),
            JsonValue::Number(self.abs_tol as f64),
        );
        root.insert("passed".to_string(), JsonValue::Bool(self.passed));
        root.insert("phases".to_string(), JsonValue::Array(phases));
        JsonValue::Object(root)
    }

    pub fn to_json_string(&self) -> String {
        to_json_string(&self.to_json_value())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_v4_parity_cfg(
        ctx_len: usize,
        latent_steps: usize,
        step_max_k: usize,
    ) -> ExperimentConfig {
        let mut cfg = ExperimentConfig::default();
        cfg.model.vocab_size = 64;
        cfg.model.d_model = 16;
        cfg.model.n_layers = 1;
        cfg.model.n_heads = 2;
        cfg.model.d_ff = 32;
        cfg.model.ctx_len = ctx_len;
        cfg.model.latent_steps = latent_steps;
        cfg.model.step_max_k = step_max_k;
        cfg.model.domain_classes = 3;
        cfg.model.constraint_classes = 2;
        cfg.model.action_classes = 4;
        cfg.train.batch_size = 2;
        cfg.train.lambda_inv = 0.5;
        cfg.train.lambda_halt = 0.2;
        cfg.train.step_qa_frac = 1.0;
        cfg.train.use_vicreg_reg = false;
        cfg.train.use_sigreg = false;
        cfg
    }

    #[test]
    fn synthetic_step_qa_batch_rejects_ctx_len_lt_2() {
        let cfg = tiny_v4_parity_cfg(1, 2, 4);
        let err = synthetic_step_qa_batch(&cfg, 2, 7).expect_err("expected ctx_len < 2 error");
        assert!(
            matches!(err, AppError::InvalidInput(_)),
            "expected AppError::InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn v4_parity_small_ctx_len_respects_seq_cap() {
        let cfg = tiny_v4_parity_cfg(8, 2, 4);
        let batch = synthetic_step_qa_batch(&cfg, 2, 123).expect("synthetic batch");
        assert_eq!(batch.len(), 2);
        for rec in &batch {
            assert!(
                rec.q_ids.len() + rec.step_spans.len() <= cfg.model.ctx_len,
                "q_len={} + step_k={} exceeds ctx_len={}",
                rec.q_ids.len(),
                rec.step_spans.len(),
                cfg.model.ctx_len
            );
        }
        let args = ParityArgs {
            mode: ParityMode::Phase2,
            device: "cpu".to_string(),
            ckpt_path: None,
            target_ckpt_path: None,
            seed: 42,
            cos_tol: 1e-6,
            abs_tol: 1e-5,
            json_out: None,
        };
        let (_, report) = run_parity_phase2_v4(&cfg, &args, DeviceSpec::Cpu)
            .expect("v4 parity should pass for ctx_len=8, latent_steps=2, step_max_k=4");
        assert!(
            report.passed,
            "expected v4 parity to pass, first divergence: {:?}",
            report.first_divergent_stage
        );
    }
}
