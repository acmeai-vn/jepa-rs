//! GPU-resident Phase 2 (SST + Answer-Align), Mono-Talker, and Dual-Talker training loops.
//!
//! All forward, backward, loss, grad-clip, AdamW, and EMA steps stay on GPU with
//! zero inner-loop D2H syncs. Step metrics accumulate inside `CudaBackend::metrics`
//! (`MetricsDevBuf`) and are read back ONLY on `log_every` or checkpoint intervals.
//! FP32 master weights are downloaded to CPU structs ONLY on checkpoint save or final export.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;

use crate::backend::cuda::{
    CudaBackend, DeviceBuf, DynamicGradScaler, GradCheckpointMode, MetricSlot,
};
use crate::backend::{DeviceSpec, FP16_MAX_CONSECUTIVE_SKIPS, estimate_dual_checkpointing};
use crate::config::{ExperimentConfig, RegMode};
use crate::error::{AppError, Result};
use crate::io::checkpoint::{
    append_metrics_jsonl, copy_file_atomic, load_checkpoint, load_model_safetensors,
    load_warm_resume_weights, save_checkpoint_atomic,
};
use crate::io::json::JsonValue;
use crate::io::memmap::{MemmapShardDataset, discover_train_shards, discover_val_shards};
use crate::io::qa_pack::{QaAlignRecord, QaDualRecord, QaSstRecord, StepQaRecord};
use crate::io::safetensors::write_safetensors_atomic;
use crate::losses::cross_entropy::IGNORE_INDEX;
use crate::losses::polarreg::{
    POLAR_MAX_SAMPLES, chi_norm_quantiles, even_indices_capped, sphere_dot_quantiles,
};
use crate::model::cuda_model::{
    CudaDualTalker, CudaHybridOptimizer, CudaLoRAAdapter, CudaMonoTalker, CudaParam, CudaReasoner,
    CudaReasonerPhase1, download_bf16_to_f32, ema_update_backbone_cuda,
};
use crate::model::{
    DualTalker, InvDynLabels, JEPAReasoner, LoRAAdapter, MonoTalker, NamedTraceStages,
    ReasonerPhase1,
};
use crate::optim::adamw::ParamGroupMeta;
use crate::optim::muon::{HybridOptimizerState, MuonHyperparams};
use crate::optim::schedule::{
    cosine_ema_momentum, cosine_lr_multiplier, warm_resume_lr_multiplier,
};
use crate::rng::ChaCha20Rng;
use crate::train::collapse::{
    CollapseMetrics, RolloutDriftMetrics, compute_collapse_metrics,
    compute_rollout_drift_from_tensors,
};
use crate::train::dual::{
    CROSS_LR_SCALE, DualArgs, LORA_DROPOUT, MAX_VAL_SAMPLES, MIN_LR_RATIO as DUAL_MIN_LR_RATIO,
    STAGE3B_LR_MULT, load_filtered_qa_dual, pad_qa_dual_batch, resolve_dual_steps,
};
use crate::train::mono::{MIN_LR_RATIO as MONO_MIN_LR_RATIO, MonoArgs, load_filtered_mono_pairs};
use crate::train::phase1::{MIN_LR_RATIO as P1_MIN_LR_RATIO, Phase1Args};
use crate::train::phase2::{
    INFONCE_TEMP, INFONCE_WEIGHT, MIN_LR_RATIO as P2_MIN_LR_RATIO, Phase2Args, SIGREG_NUM_KNOTS,
    SIGREG_T_MAX, load_filtered_qa_align, load_filtered_qa_sst, load_filtered_step_qa,
    pad_u16_rows, resolve_phase2_steps, sample_sigreg_dirs, validate_phase2_step_qa_args,
};
use crate::train::{
    CheckpointTimer, ShardCursor, build_param_group_meta, build_param_group_meta_with_base,
    insert_f64, insert_str, insert_usize, is_latent_bridge_param, parse_state_f64,
    parse_state_usize, resolve_stage3a_freeze_steps, should_log_step, validate_ema_key_sets,
};

const COSINE_EPS: f32 = 1e-8;
const POOL_EPS: f32 = 1e-6;
const INFONCE_EPS: f32 = 1e-12;

fn parse_cuda_ordinal(device: &str, runner: &str) -> Result<i32> {
    match DeviceSpec::parse(device)? {
        DeviceSpec::Cuda(ord) => Ok(ord),
        DeviceSpec::Cpu => Err(AppError::InvalidInput(format!(
            "{runner} requires a CUDA device, got '{device}'"
        ))),
    }
}

#[cfg(feature = "weave-profile")]
fn setup_weave_profile(
    gpu: &mut CudaBackend,
    out_path: Option<&std::path::Path>,
    steps: usize,
) -> Result<Option<crate::train::weave_profile::WeaveProfileConfig>> {
    let Some(path) = out_path else {
        return Ok(None);
    };
    let wcfg =
        crate::train::weave_profile::WeaveProfileConfig::from_cli(path.to_path_buf(), steps)?;
    gpu.enable_weave_profile(wcfg.max_slices, wcfg.slice_cap)?;
    Ok(Some(wcfg))
}

#[cfg(not(feature = "weave-profile"))]
fn setup_weave_profile(
    _gpu: &mut CudaBackend,
    _out_path: Option<&std::path::Path>,
    _steps: usize,
) -> Result<Option<()>> {
    Ok(None)
}

#[cfg(feature = "weave-profile")]
fn maybe_activate_weave(
    gpu: &mut CudaBackend,
    wcfg: Option<&crate::train::weave_profile::WeaveProfileConfig>,
    step: usize,
    total_steps: usize,
) -> Result<()> {
    if let Some(c) = wcfg {
        let capture_start = total_steps.saturating_sub(c.steps).saturating_add(1);
        if step == capture_start && !gpu.weave_active {
            gpu.set_weave_active(true)?;
        }
    }
    Ok(())
}

#[cfg(not(feature = "weave-profile"))]
fn maybe_activate_weave(
    _gpu: &mut CudaBackend,
    _wcfg: Option<&()>,
    _step: usize,
    _total_steps: usize,
) -> Result<()> {
    Ok(())
}

#[cfg(feature = "weave-profile")]
fn finish_weave_profile(
    gpu: &mut CudaBackend,
    wcfg: Option<&crate::train::weave_profile::WeaveProfileConfig>,
) -> Result<()> {
    let Some(c) = wcfg else {
        return Ok(());
    };
    gpu.synchronize()?;
    let (raw, ms, sc) = gpu.download_weave_raw()?;
    gpu.set_weave_active(false)?;
    let report = crate::train::weave_profile::WeaveReport::from_raw_slices(&raw, ms, sc);
    print!("{}", report.format_table());
    report.write_chrome_trace_json(&c.out_path, &raw)?;
    Ok(())
}

#[cfg(not(feature = "weave-profile"))]
fn finish_weave_profile(_gpu: &mut CudaBackend, _wcfg: Option<&()>) -> Result<()> {
    Ok(())
}

fn upload_f32(gpu: &CudaBackend, data: &[f32]) -> Result<DeviceBuf<f32>> {
    let mut buf = DeviceBuf::alloc(Rc::clone(&gpu.stream), data.len())?;
    buf.upload(data)?;
    Ok(buf)
}

fn upload_i32(gpu: &CudaBackend, data: &[i32]) -> Result<DeviceBuf<i32>> {
    let mut buf = DeviceBuf::alloc(Rc::clone(&gpu.stream), data.len())?;
    buf.upload(data)?;
    Ok(buf)
}

fn upload_u8(gpu: &CudaBackend, data: &[u8]) -> Result<DeviceBuf<u8>> {
    let mut buf = DeviceBuf::alloc(Rc::clone(&gpu.stream), data.len())?;
    buf.upload(data)?;
    Ok(buf)
}

fn bf16_to_new_f32(gpu: &CudaBackend, src: &DeviceBuf<u16>) -> Result<DeviceBuf<f32>> {
    let dst = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), src.len())?;
    // SAFETY: Both buffers hold `src.len()` elements in `gpu.ctx`.
    unsafe { gpu.launch_bf16_to_f32(src.ptr(), src.len(), dst.ptr())? };
    Ok(dst)
}

fn polarreg_subsample_from_mask(valid_mask: Option<&[u8]>, n_samples: usize) -> Vec<i32> {
    let valid_indices: Vec<usize> = match valid_mask {
        Some(mask) => mask
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v != 0 { Some(i) } else { None })
            .collect(),
        None => (0..n_samples).collect(),
    };
    even_indices_capped(valid_indices.len(), POLAR_MAX_SAMPLES)
        .into_iter()
        .map(|vr| valid_indices[vr] as i32)
        .collect()
}

/// GPU-resident parallel SST + optional VICReg/SIGReg step (zero D2H sync).
#[allow(clippy::too_many_arguments)]
pub(crate) fn phase2_parallel_sst_cuda(
    cfg: &ExperimentConfig,
    online: &mut CudaReasoner,
    target: &mut CudaReasoner,
    gpu: &mut CudaBackend,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], &[f32], usize, f32)>,
    prefill_ckpt: bool,
    with_metrics: bool,
) -> Result<()> {
    let d_model = cfg.model.d_model;
    let rows = batch_size * t_max;
    let n = rows * d_model;

    let (z_target_bf16, _) = target.forward_encode_latents_with_cache(
        gpu,
        padded_ids,
        batch_size,
        t_max,
        Some(valid_lens),
        false,
    )?;
    let (z_enc_bf16, enc_cache) = online.forward_encode_latents_with_cache(
        gpu,
        padded_ids,
        batch_size,
        t_max,
        Some(valid_lens),
        prefill_ckpt,
    )?;
    let (pred_bf16, pred_cache) = online.predict_next_latent_with_cache(gpu, &z_enc_bf16, rows)?;

    let z_enc_f32 = bf16_to_new_f32(gpu, &z_enc_bf16)?;
    let pred_f32 = bf16_to_new_f32(gpu, &pred_bf16)?;

    let offsets_i32 = vec![1i32; batch_size];
    let lens_i32: Vec<i32> = valid_lens
        .iter()
        .map(|&vl| vl.saturating_sub(1) as i32)
        .collect();
    let offsets_dev = upload_i32(gpu, &offsets_i32)?;
    let lens_dev = upload_i32(gpu, &lens_i32)?;
    let tgt_shifted_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), n)?;
    // SAFETY: `z_target_bf16` is `[b, t_max, d]`; `tgt_shifted_f32` is `[b, t_max, d]`.
    unsafe {
        gpu.launch_build_shifted_targets_f32(
            z_target_bf16.ptr(),
            offsets_dev.ptr(),
            lens_dev.ptr(),
            batch_size,
            t_max,
            t_max,
            d_model,
            tgt_shifted_f32.ptr(),
        )?;
    }

    let mut valid_mask_u8 = vec![0u8; rows];
    for (bi, &vl) in valid_lens.iter().enumerate() {
        let valid_preds = vl.saturating_sub(1);
        for ti in 0..valid_preds {
            valid_mask_u8[bi * t_max + ti] = 1;
        }
    }
    let mask_dev = upload_u8(gpu, &valid_mask_u8)?;

    let d_pred_total = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), n)?;
    let d_enc_total = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), n)?;
    let k_scaled = (cfg.train.cosine_k as f32) * loss_scale;
    // SAFETY: `pred_f32`, `tgt_shifted_f32`, `d_pred_total` are FP32 `[rows, d]`.
    unsafe {
        gpu.launch_cosine_sst_fwd_bwd(
            pred_f32.ptr(),
            tgt_shifted_f32.ptr(),
            Some(mask_dev.ptr()),
            rows,
            d_model,
            k_scaled,
            COSINE_EPS,
            d_pred_total.ptr(),
            None,
            None,
            with_metrics.then_some(&gpu.metrics),
            Some(MetricSlot::PrefixLoss),
        )?;
    }

    if cfg.train.use_vicreg_reg {
        let s = 0.5 * loss_scale;
        let lv = (cfg.train.lambda_var as f32) * s;
        let lc = (cfg.train.lambda_cov as f32) * s;
        let lu = (cfg.train.lambda_unif as f32) * s;
        // SAFETY: `d_enc_total` and `d_pred_total` accumulate (`+=`) in FP32.
        unsafe {
            gpu.launch_vicreg_unif_fwd_bwd(
                z_enc_f32.ptr(),
                Some(mask_dev.ptr()),
                rows,
                d_model,
                lv,
                lc,
                lu,
                d_enc_total.ptr(),
                None,
                with_metrics.then_some(&gpu.metrics),
                Some(MetricSlot::RegLoss),
            )?;
            gpu.launch_vicreg_unif_fwd_bwd(
                pred_f32.ptr(),
                Some(mask_dev.ptr()),
                rows,
                d_model,
                lv,
                lc,
                lu,
                d_pred_total.ptr(),
                None,
                with_metrics.then_some(&gpu.metrics),
                Some(MetricSlot::RegLoss),
            )?;
        }
    }

    let mut d_pred_l2_norm: Option<DeviceBuf<f32>> = None;
    if let Some(reg_mode) = cfg.train.active_reg_mode() {
        let lam = cfg.train.lambda_sigreg as f32;
        let ns = cfg.train.sigreg_num_slices;
        let s = 0.5 * lam * loss_scale;
        match reg_mode {
            RegMode::Sigreg => {
                let sampled_e;
                let sampled_p;
                let (dirs_e, dirs_p, num_knots, t_max_s) = match fixed_dirs {
                    Some((de, dp, nk, tm)) => (de, dp, nk, tm),
                    None => {
                        sampled_e = sample_sigreg_dirs(d_model, ns, rng);
                        sampled_p = sample_sigreg_dirs(d_model, ns, rng);
                        (
                            sampled_e.as_slice(),
                            sampled_p.as_slice(),
                            SIGREG_NUM_KNOTS,
                            SIGREG_T_MAX,
                        )
                    }
                };
                let dirs_e_dev = upload_f32(gpu, dirs_e)?;
                let dirs_p_dev = upload_f32(gpu, dirs_p)?;
                // SAFETY: `d_enc_total` and `d_pred_total` accumulate (`+=`) in FP32.
                unsafe {
                    gpu.launch_sigreg_epps_pulley_fwd_bwd(
                        z_enc_f32.ptr(),
                        Some(mask_dev.ptr()),
                        dirs_e_dev.ptr(),
                        rows,
                        d_model,
                        ns,
                        num_knots,
                        t_max_s,
                        s,
                        d_enc_total.ptr(),
                        None,
                        with_metrics.then_some(&gpu.metrics),
                        Some(MetricSlot::RegLoss),
                    )?;
                    gpu.launch_sigreg_epps_pulley_fwd_bwd(
                        pred_f32.ptr(),
                        Some(mask_dev.ptr()),
                        dirs_p_dev.ptr(),
                        rows,
                        d_model,
                        ns,
                        num_knots,
                        t_max_s,
                        s,
                        d_pred_total.ptr(),
                        None,
                        with_metrics.then_some(&gpu.metrics),
                        Some(MetricSlot::RegLoss),
                    )?;
                }
            }
            RegMode::WeakSigreg => {
                let sampled_e;
                let sampled_p;
                let (dirs_e, dirs_p) = match fixed_dirs {
                    Some((de, dp, _, _)) => (de, dp),
                    None => {
                        sampled_e = sample_sigreg_dirs(d_model, ns, rng);
                        sampled_p = sample_sigreg_dirs(d_model, ns, rng);
                        (sampled_e.as_slice(), sampled_p.as_slice())
                    }
                };
                let dirs_e_dev = upload_f32(gpu, dirs_e)?;
                let dirs_p_dev = upload_f32(gpu, dirs_p)?;
                // SAFETY: `d_enc_total` and `d_pred_total` accumulate (`+=`) in FP32.
                unsafe {
                    gpu.launch_weak_sigreg_fwd_bwd(
                        z_enc_f32.ptr(),
                        Some(mask_dev.ptr()),
                        dirs_e_dev.ptr(),
                        rows,
                        d_model,
                        ns,
                        s,
                        d_enc_total.ptr(),
                        None,
                        with_metrics.then_some(&gpu.metrics),
                        Some(MetricSlot::RegLoss),
                    )?;
                    gpu.launch_weak_sigreg_fwd_bwd(
                        pred_f32.ptr(),
                        Some(mask_dev.ptr()),
                        dirs_p_dev.ptr(),
                        rows,
                        d_model,
                        ns,
                        s,
                        d_pred_total.ptr(),
                        None,
                        with_metrics.then_some(&gpu.metrics),
                        Some(MetricSlot::RegLoss),
                    )?;
                }
            }
            RegMode::PolarReg => {
                let sub_orig = polarreg_subsample_from_mask(Some(&valid_mask_u8), rows);
                let m = sub_orig.len();
                if m >= 2 {
                    let sub_dev = upload_i32(gpu, &sub_orig)?;
                    let q_rad = chi_norm_quantiles(m, d_model);
                    let q_rad_dev = upload_f32(gpu, &q_rad)?;
                    let d_rad = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), rows)?;
                    if d_model >= 2 {
                        let q_dir = sphere_dot_quantiles(m * (m - 1) / 2, d_model);
                        let q_dir_dev = upload_f32(gpu, &q_dir)?;
                        // SAFETY: Buffers match `[rows, d_model]`, `sub_orig [m]`, `q_dir [k_pairs]`.
                        unsafe {
                            gpu.launch_polarreg_dir_fwd_bwd(
                                z_enc_f32.ptr(),
                                sub_dev.ptr(),
                                q_dir_dev.ptr(),
                                m,
                                d_model,
                                s,
                                d_enc_total.ptr(),
                                None,
                                with_metrics.then_some(&gpu.metrics),
                                Some(MetricSlot::RegLoss),
                            )?;
                            gpu.launch_polarreg_dir_fwd_bwd(
                                pred_f32.ptr(),
                                sub_dev.ptr(),
                                q_dir_dev.ptr(),
                                m,
                                d_model,
                                s,
                                d_pred_total.ptr(),
                                None,
                                with_metrics.then_some(&gpu.metrics),
                                Some(MetricSlot::RegLoss),
                            )?;
                        }
                    }
                    // SAFETY: `pred_cache.l2_norm()` and `d_rad` hold `rows` FP32 elements.
                    unsafe {
                        gpu.launch_polarreg_radial_fwd_bwd(
                            pred_cache.l2_norm().ptr(),
                            sub_dev.ptr(),
                            q_rad_dev.ptr(),
                            m,
                            s,
                            d_rad.ptr(),
                            None,
                            with_metrics.then_some(&gpu.metrics),
                            Some(MetricSlot::RegLoss),
                        )?;
                    }
                    d_pred_l2_norm = Some(d_rad);
                }
            }
        }
    }

    let d_enc_from_pred = online.predict_next_latent_bwd_with_radial(
        gpu,
        &d_pred_total,
        &pred_cache,
        d_pred_l2_norm.as_ref(),
    )?;
    // SAFETY: Add predictor input gradient into encoder gradient in FP32.
    unsafe {
        gpu.launch_add_scaled_f32(d_enc_total.ptr(), d_enc_from_pred.ptr(), 1.0, n)?;
    }
    online.encode_latents_bwd(gpu, &d_enc_total, &enc_cache)?;
    Ok(())
}

/// GPU-resident batched varlen BPTT rollout SST + pooled VICReg/SIGReg step (zero D2H sync).
#[allow(clippy::too_many_arguments)]
pub(crate) fn phase2_rollout_sst_cuda(
    cfg: &ExperimentConfig,
    online: &mut CudaReasoner,
    target: &mut CudaReasoner,
    gpu: &mut CudaBackend,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    t0s: &[usize],
    rollout_ks: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], &[f32], usize, f32)>,
    prefill_ckpt: bool,
    with_metrics: bool,
) -> Result<()> {
    phase2_rollout_sst_cuda_inner(
        cfg,
        online,
        target,
        gpu,
        padded_ids,
        batch_size,
        t_max,
        valid_lens,
        t0s,
        rollout_ks,
        loss_scale,
        rng,
        fixed_dirs,
        prefill_ckpt,
        with_metrics,
        None,
    )
}

/// Parity-traced GPU rollout SST step returning `embed`, `blocks.{i}.post_attn`,
/// `blocks.{i}.post_mlp`, `norm_f`, `predictor`, `rollout_step_{s}`, `loss`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn phase2_rollout_sst_cuda_traced(
    cfg: &ExperimentConfig,
    online: &mut CudaReasoner,
    target: &mut CudaReasoner,
    gpu: &mut CudaBackend,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    t0s: &[usize],
    rollout_ks: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], &[f32], usize, f32)>,
) -> Result<crate::train::phase2::Phase2LayerTrace> {
    gpu.metrics.zero_async()?;
    let mut trace = crate::train::phase2::Phase2LayerTrace { stages: Vec::new() };
    phase2_rollout_sst_cuda_inner(
        cfg,
        online,
        target,
        gpu,
        padded_ids,
        batch_size,
        t_max,
        valid_lens,
        t0s,
        rollout_ks,
        loss_scale,
        rng,
        fixed_dirs,
        false,
        true,
        Some(&mut trace),
    )?;
    let m_host = gpu.metrics.read_host()?;
    let total_loss = m_host[MetricSlot::PrefixLoss as usize]
        + m_host[MetricSlot::RolloutLoss as usize]
        + m_host[MetricSlot::RegLoss as usize];
    trace.stages.push(("loss".to_string(), vec![total_loss]));
    Ok(trace)
}

#[allow(clippy::too_many_arguments)]
fn phase2_rollout_sst_cuda_inner(
    cfg: &ExperimentConfig,
    online: &mut CudaReasoner,
    target: &mut CudaReasoner,
    gpu: &mut CudaBackend,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    t0s: &[usize],
    rollout_ks: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], &[f32], usize, f32)>,
    prefill_ckpt: bool,
    with_metrics: bool,
    trace_out: Option<&mut crate::train::phase2::Phase2LayerTrace>,
) -> Result<()> {
    let d_model = cfg.model.d_model;
    let r_w = cfg.train.rollout_loss_weight as f32;
    let p_w = 1.0 - r_w;

    let (z_target_bf16, _) = target.forward_encode_latents_with_cache(
        gpu,
        padded_ids,
        batch_size,
        t_max,
        Some(valid_lens),
        false,
    )?;
    let (out, cache) = online.prefill_and_rollout_fwd_cached(
        gpu,
        padded_ids,
        batch_size,
        t_max,
        valid_lens,
        t0s,
        rollout_ks,
        false,
        None,
        true,
        0,
        0,
        prefill_ckpt,
    )?;
    if let Some(tr) = trace_out {
        let (embed, blocks) = cache.extract_prefix_trace()?;
        tr.stages.push(("embed".to_string(), embed));
        for (i, (pa, pm)) in blocks.into_iter().enumerate() {
            tr.stages.push((format!("blocks.{i}.post_attn"), pa));
            tr.stages.push((format!("blocks.{i}.post_mlp"), pm));
        }
        let z_enc_host = crate::model::cuda_model::download_bf16_to_f32(&out.z_enc_prefix)?;
        let p_pref_host = crate::model::cuda_model::download_bf16_to_f32(&out.p_prefix)?;
        let p_roll_host = crate::model::cuda_model::download_bf16_to_f32(&out.p_rollout)?;
        tr.stages.push(("norm_f".to_string(), z_enc_host));
        tr.stages.push(("predictor".to_string(), p_pref_host));
        for s in 0..out.max_steps {
            let mut step_vec = Vec::with_capacity(batch_size * d_model);
            for bi in 0..batch_size {
                let off = (bi * out.max_steps + s) * d_model;
                step_vec.extend_from_slice(&p_roll_host[off..off + d_model]);
            }
            tr.stages.push((format!("rollout_step_{s}"), step_vec));
        }
    }

    let max_steps = out.max_steps;
    let pref_rows = batch_size * t_max;
    let roll_rows = batch_size * max_steps;
    let pref_n = pref_rows * d_model;
    let roll_n = roll_rows * d_model;

    let pref_offsets_dev = upload_i32(gpu, &vec![1i32; batch_size])?;
    let pref_lens_dev = upload_i32(gpu, &t0s.iter().map(|&v| v as i32).collect::<Vec<_>>())?;
    let tgt_prefix_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), pref_n)?;
    // SAFETY: Builds prefix shifted targets `z_target[bi, 1 + ti]`.
    unsafe {
        gpu.launch_build_shifted_targets_f32(
            z_target_bf16.ptr(),
            pref_offsets_dev.ptr(),
            pref_lens_dev.ptr(),
            batch_size,
            t_max,
            t_max,
            d_model,
            tgt_prefix_f32.ptr(),
        )?;
    }

    let roll_offsets_dev = upload_i32(
        gpu,
        &t0s.iter().map(|&v| (v + 1) as i32).collect::<Vec<_>>(),
    )?;
    let roll_lens_dev = upload_i32(
        gpu,
        &rollout_ks.iter().map(|&v| v as i32).collect::<Vec<_>>(),
    )?;
    let tgt_rollout_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), roll_n)?;
    if max_steps > 0 {
        // SAFETY: Builds rollout shifted targets `z_target[bi, t0s[bi] + 1 + s]`.
        unsafe {
            gpu.launch_build_shifted_targets_f32(
                z_target_bf16.ptr(),
                roll_offsets_dev.ptr(),
                roll_lens_dev.ptr(),
                batch_size,
                t_max,
                max_steps,
                d_model,
                tgt_rollout_f32.ptr(),
            )?;
        }
    }

    let mut prefix_mask_u8 = vec![0u8; pref_rows];
    for bi in 0..batch_size {
        for ti in 0..t0s[bi] {
            prefix_mask_u8[bi * t_max + ti] = 1;
        }
    }
    let mut rollout_mask_u8 = vec![0u8; roll_rows];
    for bi in 0..batch_size {
        for s in 0..rollout_ks[bi] {
            rollout_mask_u8[bi * max_steps + s] = 1;
        }
    }
    let pref_mask_dev = upload_u8(gpu, &prefix_mask_u8)?;
    let roll_mask_dev = upload_u8(gpu, &rollout_mask_u8)?;

    let p_prefix_f32 = bf16_to_new_f32(gpu, &out.p_prefix)?;
    let p_rollout_f32 = bf16_to_new_f32(gpu, &out.p_rollout)?;
    let z_enc_prefix_f32 = bf16_to_new_f32(gpu, &out.z_enc_prefix)?;
    let z_enc_rollout_f32 = bf16_to_new_f32(gpu, &out.z_enc_rollout)?;

    let d_z_enc_pref = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), pref_n)?;
    let d_z_enc_roll = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), roll_n)?;
    let d_p_pref = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), pref_n)?;
    let d_p_roll = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), roll_n)?;

    let k_cos = cfg.train.cosine_k as f32;
    let w_end = cfg.train.endpoint_loss_weight as f32;
    // SAFETY: Prefix and rollout cosine SST losses scaled by `p_w * loss_scale` / `r_w * loss_scale`.
    // Note: `cosine_sst_fwd_bwd_kernel` OVERWRITES `d_pred`, so endpoint anchor uses a separate
    // `d_p_end` buffer accumulated into `d_p_roll` via `launch_add_scaled_f32`.
    unsafe {
        gpu.launch_cosine_sst_fwd_bwd(
            p_prefix_f32.ptr(),
            tgt_prefix_f32.ptr(),
            Some(pref_mask_dev.ptr()),
            pref_rows,
            d_model,
            k_cos * p_w * loss_scale,
            COSINE_EPS,
            d_p_pref.ptr(),
            None,
            None,
            with_metrics.then_some(&gpu.metrics),
            Some(MetricSlot::PrefixLoss),
        )?;
        if roll_rows > 0 {
            if w_end > 0.0 {
                let mut endpoint_mask_u8 = vec![0u8; roll_rows];
                for (bi, &rk) in rollout_ks.iter().enumerate() {
                    if rk >= 1 {
                        endpoint_mask_u8[bi * max_steps + (rk - 1)] = 1;
                    }
                }
                let ep_mask_dev = upload_u8(gpu, &endpoint_mask_u8)?;
                let d_p_end = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), roll_n)?;
                gpu.launch_cosine_sst_fwd_bwd(
                    p_rollout_f32.ptr(),
                    tgt_rollout_f32.ptr(),
                    Some(roll_mask_dev.ptr()),
                    roll_rows,
                    d_model,
                    k_cos * r_w * (1.0 - w_end) * loss_scale,
                    COSINE_EPS,
                    d_p_roll.ptr(),
                    None,
                    None,
                    with_metrics.then_some(&gpu.metrics),
                    Some(MetricSlot::RolloutLoss),
                )?;
                gpu.launch_cosine_sst_fwd_bwd(
                    p_rollout_f32.ptr(),
                    tgt_rollout_f32.ptr(),
                    Some(ep_mask_dev.ptr()),
                    roll_rows,
                    d_model,
                    k_cos * r_w * w_end * loss_scale,
                    COSINE_EPS,
                    d_p_end.ptr(),
                    None,
                    None,
                    with_metrics.then_some(&gpu.metrics),
                    Some(MetricSlot::RolloutLoss),
                )?;
                gpu.launch_add_scaled_f32(d_p_roll.ptr(), d_p_end.ptr(), 1.0, roll_n)?;
            } else {
                gpu.launch_cosine_sst_fwd_bwd(
                    p_rollout_f32.ptr(),
                    tgt_rollout_f32.ptr(),
                    Some(roll_mask_dev.ptr()),
                    roll_rows,
                    d_model,
                    k_cos * r_w * loss_scale,
                    COSINE_EPS,
                    d_p_roll.ptr(),
                    None,
                    None,
                    with_metrics.then_some(&gpu.metrics),
                    Some(MetricSlot::RolloutLoss),
                )?;
            }
        }
    }

    // Pool prefix + rollout tokens on GPU for SIGReg / Weak-SIGReg / PolarReg / VICReg / Uniformity.
    let active_reg = cfg.train.active_reg_mode();
    let need_reg = cfg.train.use_vicreg_reg || active_reg.is_some();
    let mut d_prefix_l2_norm: Option<DeviceBuf<f32>> = None;
    let mut d_rollout_l2_norm: Option<DeviceBuf<f32>> = None;
    if need_reg {
        let comb_rows = pref_rows + roll_rows;
        let comb_n = comb_rows * d_model;
        let enc_comb = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), comb_n)?;
        let pred_comb = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), comb_n)?;
        let mut comb_mask_u8 = Vec::with_capacity(comb_rows);
        comb_mask_u8.extend_from_slice(&prefix_mask_u8);
        comb_mask_u8.extend_from_slice(&rollout_mask_u8);
        let comb_mask_dev = upload_u8(gpu, &comb_mask_u8)?;
        let d_enc_comb = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), comb_n)?;
        let d_pred_comb = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), comb_n)?;

        // SAFETY: Concatenate `[prefix, rollout]` along rows on device.
        unsafe {
            gpu.stream
                .memcpy_d2d_async(enc_comb.ptr(), z_enc_prefix_f32.ptr(), pref_n * 4)?;
            gpu.stream
                .memcpy_d2d_async(pred_comb.ptr(), p_prefix_f32.ptr(), pref_n * 4)?;
            if roll_n > 0 {
                gpu.stream.memcpy_d2d_async(
                    enc_comb.ptr() + (pref_n * 4) as u64,
                    z_enc_rollout_f32.ptr(),
                    roll_n * 4,
                )?;
                gpu.stream.memcpy_d2d_async(
                    pred_comb.ptr() + (pref_n * 4) as u64,
                    p_rollout_f32.ptr(),
                    roll_n * 4,
                )?;
            }
        }

        if cfg.train.use_vicreg_reg {
            let s = 0.5 * loss_scale;
            let lv = (cfg.train.lambda_var as f32) * s;
            let lc = (cfg.train.lambda_cov as f32) * s;
            let lu = (cfg.train.lambda_unif as f32) * s;
            // SAFETY: Accumulates (`+=`) pooled VICReg/Uniformity grads into `d_enc_comb`/`d_pred_comb`.
            unsafe {
                gpu.launch_vicreg_unif_fwd_bwd(
                    enc_comb.ptr(),
                    Some(comb_mask_dev.ptr()),
                    comb_rows,
                    d_model,
                    lv,
                    lc,
                    lu,
                    d_enc_comb.ptr(),
                    None,
                    with_metrics.then_some(&gpu.metrics),
                    Some(MetricSlot::RegLoss),
                )?;
                gpu.launch_vicreg_unif_fwd_bwd(
                    pred_comb.ptr(),
                    Some(comb_mask_dev.ptr()),
                    comb_rows,
                    d_model,
                    lv,
                    lc,
                    lu,
                    d_pred_comb.ptr(),
                    None,
                    with_metrics.then_some(&gpu.metrics),
                    Some(MetricSlot::RegLoss),
                )?;
            }
        }

        if let Some(reg_mode) = active_reg {
            let lam = cfg.train.lambda_sigreg as f32;
            let ns = cfg.train.sigreg_num_slices;
            let s = 0.5 * lam * loss_scale;
            match reg_mode {
                RegMode::Sigreg => {
                    let sampled_e;
                    let sampled_p;
                    let (dirs_e, dirs_p, num_knots, t_max_s) = match fixed_dirs {
                        Some((de, dp, nk, tm)) => (de, dp, nk, tm),
                        None => {
                            sampled_e = sample_sigreg_dirs(d_model, ns, rng);
                            sampled_p = sample_sigreg_dirs(d_model, ns, rng);
                            (
                                sampled_e.as_slice(),
                                sampled_p.as_slice(),
                                SIGREG_NUM_KNOTS,
                                SIGREG_T_MAX,
                            )
                        }
                    };
                    let dirs_e_dev = upload_f32(gpu, dirs_e)?;
                    let dirs_p_dev = upload_f32(gpu, dirs_p)?;
                    // SAFETY: Accumulates (`+=`) pooled SIGReg grads into `d_enc_comb`/`d_pred_comb`.
                    unsafe {
                        gpu.launch_sigreg_epps_pulley_fwd_bwd(
                            enc_comb.ptr(),
                            Some(comb_mask_dev.ptr()),
                            dirs_e_dev.ptr(),
                            comb_rows,
                            d_model,
                            ns,
                            num_knots,
                            t_max_s,
                            s,
                            d_enc_comb.ptr(),
                            None,
                            with_metrics.then_some(&gpu.metrics),
                            Some(MetricSlot::RegLoss),
                        )?;
                        gpu.launch_sigreg_epps_pulley_fwd_bwd(
                            pred_comb.ptr(),
                            Some(comb_mask_dev.ptr()),
                            dirs_p_dev.ptr(),
                            comb_rows,
                            d_model,
                            ns,
                            num_knots,
                            t_max_s,
                            s,
                            d_pred_comb.ptr(),
                            None,
                            with_metrics.then_some(&gpu.metrics),
                            Some(MetricSlot::RegLoss),
                        )?;
                    }
                }
                RegMode::WeakSigreg => {
                    let sampled_e;
                    let sampled_p;
                    let (dirs_e, dirs_p) = match fixed_dirs {
                        Some((de, dp, _, _)) => (de, dp),
                        None => {
                            sampled_e = sample_sigreg_dirs(d_model, ns, rng);
                            sampled_p = sample_sigreg_dirs(d_model, ns, rng);
                            (sampled_e.as_slice(), sampled_p.as_slice())
                        }
                    };
                    let dirs_e_dev = upload_f32(gpu, dirs_e)?;
                    let dirs_p_dev = upload_f32(gpu, dirs_p)?;
                    // SAFETY: Accumulates (`+=`) pooled Weak-SIGReg grads into `d_enc_comb`/`d_pred_comb`.
                    unsafe {
                        gpu.launch_weak_sigreg_fwd_bwd(
                            enc_comb.ptr(),
                            Some(comb_mask_dev.ptr()),
                            dirs_e_dev.ptr(),
                            comb_rows,
                            d_model,
                            ns,
                            s,
                            d_enc_comb.ptr(),
                            None,
                            with_metrics.then_some(&gpu.metrics),
                            Some(MetricSlot::RegLoss),
                        )?;
                        gpu.launch_weak_sigreg_fwd_bwd(
                            pred_comb.ptr(),
                            Some(comb_mask_dev.ptr()),
                            dirs_p_dev.ptr(),
                            comb_rows,
                            d_model,
                            ns,
                            s,
                            d_pred_comb.ptr(),
                            None,
                            with_metrics.then_some(&gpu.metrics),
                            Some(MetricSlot::RegLoss),
                        )?;
                    }
                }
                RegMode::PolarReg => {
                    let sub_orig = polarreg_subsample_from_mask(Some(&comb_mask_u8), comb_rows);
                    let m = sub_orig.len();
                    if m >= 2 {
                        let sub_dev = upload_i32(gpu, &sub_orig)?;
                        let q_rad = chi_norm_quantiles(m, d_model);
                        let q_rad_dev = upload_f32(gpu, &q_rad)?;
                        let l2_comb = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), comb_rows)?;
                        let d_l2_comb =
                            DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), comb_rows)?;
                        let roll_l2_packed = if roll_rows > 0 {
                            Some(cache.pack_rollout_l2_norm_f32(gpu)?)
                        } else {
                            None
                        };
                        // SAFETY: Concatenate prefix + rollout pre-L2 norms into `l2_comb`.
                        unsafe {
                            gpu.stream.memcpy_d2d_async(
                                l2_comb.ptr(),
                                cache.prefix_l2_norm().ptr(),
                                pref_rows * 4,
                            )?;
                            if let Some(ref rl2) = roll_l2_packed {
                                gpu.stream.memcpy_d2d_async(
                                    l2_comb.ptr() + (pref_rows * 4) as u64,
                                    rl2.ptr(),
                                    roll_rows * 4,
                                )?;
                            }
                        }
                        if d_model >= 2 {
                            let q_dir = sphere_dot_quantiles(m * (m - 1) / 2, d_model);
                            let q_dir_dev = upload_f32(gpu, &q_dir)?;
                            // SAFETY: Buffers match `[comb_rows, d_model]`, `sub_orig [m]`, `q_dir`.
                            unsafe {
                                gpu.launch_polarreg_dir_fwd_bwd(
                                    enc_comb.ptr(),
                                    sub_dev.ptr(),
                                    q_dir_dev.ptr(),
                                    m,
                                    d_model,
                                    s,
                                    d_enc_comb.ptr(),
                                    None,
                                    with_metrics.then_some(&gpu.metrics),
                                    Some(MetricSlot::RegLoss),
                                )?;
                                gpu.launch_polarreg_dir_fwd_bwd(
                                    pred_comb.ptr(),
                                    sub_dev.ptr(),
                                    q_dir_dev.ptr(),
                                    m,
                                    d_model,
                                    s,
                                    d_pred_comb.ptr(),
                                    None,
                                    with_metrics.then_some(&gpu.metrics),
                                    Some(MetricSlot::RegLoss),
                                )?;
                            }
                        }
                        // SAFETY: `l2_comb` and `d_l2_comb` hold `comb_rows` FP32 elements.
                        unsafe {
                            gpu.launch_polarreg_radial_fwd_bwd(
                                l2_comb.ptr(),
                                sub_dev.ptr(),
                                q_rad_dev.ptr(),
                                m,
                                s,
                                d_l2_comb.ptr(),
                                None,
                                with_metrics.then_some(&gpu.metrics),
                                Some(MetricSlot::RegLoss),
                            )?;
                        }
                        let d_pref_l2 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), pref_rows)?;
                        // SAFETY: Copy prefix slice of `d_l2_comb`.
                        unsafe {
                            gpu.stream.memcpy_d2d_async(
                                d_pref_l2.ptr(),
                                d_l2_comb.ptr(),
                                pref_rows * 4,
                            )?;
                        }
                        d_prefix_l2_norm = Some(d_pref_l2);
                        if roll_rows > 0 {
                            let d_roll_l2 =
                                DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), roll_rows)?;
                            // SAFETY: Copy rollout slice of `d_l2_comb`.
                            unsafe {
                                gpu.stream.memcpy_d2d_async(
                                    d_roll_l2.ptr(),
                                    d_l2_comb.ptr() + (pref_rows * 4) as u64,
                                    roll_rows * 4,
                                )?;
                            }
                            d_rollout_l2_norm = Some(d_roll_l2);
                        }
                    }
                }
            }
        }

        // SAFETY: Split combined regularizer gradients back into prefix & rollout halves.
        unsafe {
            gpu.launch_add_scaled_f32(d_z_enc_pref.ptr(), d_enc_comb.ptr(), 1.0, pref_n)?;
            gpu.launch_add_scaled_f32(d_p_pref.ptr(), d_pred_comb.ptr(), 1.0, pref_n)?;
            if roll_n > 0 {
                gpu.launch_add_scaled_f32(
                    d_z_enc_roll.ptr(),
                    d_enc_comb.ptr() + (pref_n * 4) as u64,
                    1.0,
                    roll_n,
                )?;
                gpu.launch_add_scaled_f32(
                    d_p_roll.ptr(),
                    d_pred_comb.ptr() + (pref_n * 4) as u64,
                    1.0,
                    roll_n,
                )?;
            }
        }
    }

    online.prefill_and_rollout_bwd_with_radial(
        gpu,
        &cache,
        Some(&d_z_enc_pref),
        Some(&d_p_pref),
        (roll_n > 0).then_some(&d_z_enc_roll),
        (roll_n > 0).then_some(&d_p_roll),
        None,
        None,
        d_prefix_l2_norm.as_ref(),
        d_rollout_l2_norm.as_ref(),
    )?;
    Ok(())
}

/// GPU-resident batched varlen Answer-Align + InfoNCE step (Phase 2b, zero D2H sync).
#[allow(clippy::too_many_arguments)]
pub(crate) fn phase2_answer_align_cuda(
    cfg: &ExperimentConfig,
    online: &mut CudaReasoner,
    target: &mut CudaReasoner,
    gpu: &mut CudaBackend,
    p_padded: &[u32],
    batch_size: usize,
    p_max: usize,
    p_lens: &[usize],
    a_padded: &[u32],
    a_max: usize,
    a_lens: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], usize, f32)>,
    prefill_ckpt: bool,
    with_metrics: bool,
) -> Result<()> {
    if batch_size == 0 || p_max == 0 || a_max == 0 {
        return Ok(());
    }
    let d_model = cfg.model.d_model;
    let m_steps = cfg.model.latent_steps;
    let rollout_ks = vec![m_steps; batch_size];

    let (z_ans_bf16, _) = target.forward_encode_latents_with_cache(
        gpu,
        a_padded,
        batch_size,
        a_max,
        Some(a_lens),
        false,
    )?;
    let z_ans_f32 = bf16_to_new_f32(gpu, &z_ans_bf16)?;
    let a_lens_dev = upload_i32(gpu, &a_lens.iter().map(|&v| v as i32).collect::<Vec<_>>())?;
    let rows = batch_size * m_steps;
    let n = rows * d_model;
    let z_chunks_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), n)?;
    // SAFETY: Variable-length adaptive avg pool + L2 norm (`eps = 1e-6`).
    unsafe {
        gpu.launch_adaptive_avg_pool1d_varlen_fwd(
            z_ans_f32.ptr(),
            a_lens_dev.ptr(),
            batch_size,
            a_max,
            m_steps,
            d_model,
            POOL_EPS,
            z_chunks_f32.ptr(),
        )?;
    }

    let (out, cache) = online.prefill_and_rollout_fwd_cached(
        gpu,
        p_padded,
        batch_size,
        p_max,
        p_lens,
        p_lens,
        &rollout_ks,
        false,
        None,
        true,
        0,
        0,
        prefill_ckpt,
    )?;
    let p_rollout_f32 = bf16_to_new_f32(gpu, &out.p_rollout)?;
    let d_p_rollout = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), n)?;

    let k_scaled = (cfg.train.cosine_k as f32) * loss_scale;
    // SAFETY: Cosine chunk alignment loss.
    unsafe {
        gpu.launch_cosine_sst_fwd_bwd(
            p_rollout_f32.ptr(),
            z_chunks_f32.ptr(),
            None,
            rows,
            d_model,
            k_scaled,
            COSINE_EPS,
            d_p_rollout.ptr(),
            None,
            None,
            with_metrics.then_some(&gpu.metrics),
            Some(MetricSlot::AlignLoss),
        )?;
    }

    if batch_size >= 2 && INFONCE_WEIGHT > 0.0 {
        let d_infonce = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Single-direction InfoNCE `q -> a`.
        unsafe {
            gpu.launch_infonce_fwd_bwd(
                p_rollout_f32.ptr(),
                z_chunks_f32.ptr(),
                batch_size,
                m_steps,
                d_model,
                INFONCE_TEMP,
                INFONCE_EPS,
                INFONCE_WEIGHT * loss_scale,
                d_infonce.ptr(),
                None,
                with_metrics.then_some(&gpu.metrics),
                Some(MetricSlot::InfoNceLoss),
            )?;
            gpu.launch_add_scaled_f32(d_p_rollout.ptr(), d_infonce.ptr(), 1.0, n)?;
        }
    }

    if cfg.train.use_vicreg_reg {
        // SAFETY: Accumulates (`+=`) VICReg/Uniformity grads into `d_p_rollout`.
        unsafe {
            gpu.launch_vicreg_unif_fwd_bwd(
                p_rollout_f32.ptr(),
                None,
                rows,
                d_model,
                (cfg.train.lambda_var as f32) * loss_scale,
                (cfg.train.lambda_cov as f32) * loss_scale,
                (cfg.train.lambda_unif as f32) * loss_scale,
                d_p_rollout.ptr(),
                None,
                with_metrics.then_some(&gpu.metrics),
                Some(MetricSlot::RegLoss),
            )?;
        }
    }

    let mut d_rollout_l2_norm: Option<DeviceBuf<f32>> = None;
    if let Some(reg_mode) = cfg.train.active_reg_mode() {
        let lam = cfg.train.lambda_sigreg as f32;
        let ns = cfg.train.sigreg_num_slices;
        let s = lam * loss_scale;
        match reg_mode {
            RegMode::Sigreg => {
                let sampled;
                let (dirs, num_knots, t_max_s) = match fixed_dirs {
                    Some((d, nk, tm)) => (d, nk, tm),
                    None => {
                        sampled = sample_sigreg_dirs(d_model, ns, rng);
                        (sampled.as_slice(), SIGREG_NUM_KNOTS, SIGREG_T_MAX)
                    }
                };
                let dirs_dev = upload_f32(gpu, dirs)?;
                // SAFETY: Accumulates (`+=`) SIGReg grads into `d_p_rollout`.
                unsafe {
                    gpu.launch_sigreg_epps_pulley_fwd_bwd(
                        p_rollout_f32.ptr(),
                        None,
                        dirs_dev.ptr(),
                        rows,
                        d_model,
                        ns,
                        num_knots,
                        t_max_s,
                        s,
                        d_p_rollout.ptr(),
                        None,
                        with_metrics.then_some(&gpu.metrics),
                        Some(MetricSlot::RegLoss),
                    )?;
                }
            }
            RegMode::WeakSigreg => {
                let sampled;
                let dirs = match fixed_dirs {
                    Some((d, _, _)) => d,
                    None => {
                        sampled = sample_sigreg_dirs(d_model, ns, rng);
                        sampled.as_slice()
                    }
                };
                let dirs_dev = upload_f32(gpu, dirs)?;
                // SAFETY: Accumulates (`+=`) Weak-SIGReg grads into `d_p_rollout`.
                unsafe {
                    gpu.launch_weak_sigreg_fwd_bwd(
                        p_rollout_f32.ptr(),
                        None,
                        dirs_dev.ptr(),
                        rows,
                        d_model,
                        ns,
                        s,
                        d_p_rollout.ptr(),
                        None,
                        with_metrics.then_some(&gpu.metrics),
                        Some(MetricSlot::RegLoss),
                    )?;
                }
            }
            RegMode::PolarReg => {
                let sub_orig = polarreg_subsample_from_mask(None, rows);
                let m = sub_orig.len();
                if m >= 2 {
                    let sub_dev = upload_i32(gpu, &sub_orig)?;
                    let q_rad = chi_norm_quantiles(m, d_model);
                    let q_rad_dev = upload_f32(gpu, &q_rad)?;
                    let roll_l2 = cache.pack_rollout_l2_norm_f32(gpu)?;
                    let d_roll_l2 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), rows)?;
                    if d_model >= 2 {
                        let q_dir = sphere_dot_quantiles(m * (m - 1) / 2, d_model);
                        let q_dir_dev = upload_f32(gpu, &q_dir)?;
                        // SAFETY: Buffers match `[rows, d_model]`, `sub_orig [m]`, `q_dir`.
                        unsafe {
                            gpu.launch_polarreg_dir_fwd_bwd(
                                p_rollout_f32.ptr(),
                                sub_dev.ptr(),
                                q_dir_dev.ptr(),
                                m,
                                d_model,
                                s,
                                d_p_rollout.ptr(),
                                None,
                                with_metrics.then_some(&gpu.metrics),
                                Some(MetricSlot::RegLoss),
                            )?;
                        }
                    }
                    // SAFETY: `roll_l2` and `d_roll_l2` hold `rows` FP32 elements.
                    unsafe {
                        gpu.launch_polarreg_radial_fwd_bwd(
                            roll_l2.ptr(),
                            sub_dev.ptr(),
                            q_rad_dev.ptr(),
                            m,
                            s,
                            d_roll_l2.ptr(),
                            None,
                            with_metrics.then_some(&gpu.metrics),
                            Some(MetricSlot::RegLoss),
                        )?;
                    }
                    d_rollout_l2_norm = Some(d_roll_l2);
                }
            }
        }
    }

    online.prefill_and_rollout_bwd_with_radial(
        gpu,
        &cache,
        None,
        None,
        None,
        Some(&d_p_rollout),
        None,
        None,
        None,
        d_rollout_l2_norm.as_ref(),
    )
}

/// GPU-resident Step-QA forward/backward step (zero inner-loop D2H sync when `trace == false`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn phase2_step_qa_cuda(
    cfg: &ExperimentConfig,
    online: &mut CudaReasoner,
    target: &mut CudaReasoner,
    gpu: &mut CudaBackend,
    chosen: &[&StepQaRecord],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], usize, f32)>,
    prefill_ckpt: bool,
    with_metrics: bool,
) -> Result<()> {
    let _ = phase2_step_qa_cuda_traced(
        cfg,
        online,
        target,
        gpu,
        chosen,
        loss_scale,
        rng,
        fixed_dirs,
        prefill_ckpt,
        with_metrics,
        false,
    )?;
    Ok(())
}

/// GPU-resident Step-QA forward/backward step with optional stage trace extraction for parity tests.
///
/// Accumulates **unscaled** per-micro-step `StepJepaLoss`, `InvLoss`, `HaltLoss` and `+1.0`
/// `StepQaCount` into `gpu.metrics` when `with_metrics == true`; gradients and `RegLoss` are
/// scaled by `loss_scale`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn phase2_step_qa_cuda_traced(
    cfg: &ExperimentConfig,
    online: &mut CudaReasoner,
    target: &mut CudaReasoner,
    gpu: &mut CudaBackend,
    chosen: &[&StepQaRecord],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], usize, f32)>,
    prefill_ckpt: bool,
    with_metrics: bool,
    trace: bool,
) -> Result<Option<NamedTraceStages>> {
    let b = chosen.len();
    if b == 0 {
        return Ok(trace.then(Vec::new));
    }
    if trace {
        gpu.metrics.zero_async()?;
    }

    let d_model = cfg.model.d_model;
    let q_max = chosen.iter().map(|r| r.q_ids.len()).max().unwrap_or(0);
    let rollout_ks: Vec<usize> = chosen.iter().map(|r| r.step_spans.len()).collect();
    let max_steps = rollout_ks.iter().copied().max().unwrap_or(0);
    let roll_rows = b * max_steps;
    let roll_n = roll_rows * d_model;

    // 1. Target step latents (no-grad EMA target): flatten active (bi, s) spans, encode, pool m=1.
    let mut step_coords: Vec<(usize, usize)> = Vec::new();
    let mut step_lens: Vec<usize> = Vec::new();
    let mut s_max = 0usize;
    for (bi, rec) in chosen.iter().enumerate() {
        for (s, &(_off, len)) in rec.step_spans.iter().enumerate() {
            let l = len as usize;
            step_coords.push((bi, s));
            step_lens.push(l);
            s_max = s_max.max(l);
        }
    }
    let n_active = step_coords.len();
    let mut step_padded = vec![0u32; n_active * s_max];
    for (row_i, &(bi, s)) in step_coords.iter().enumerate() {
        let (off, len) = chosen[bi].step_spans[s];
        let start = off as usize;
        let end = start + (len as usize);
        let tok_slice = &chosen[bi].step_tok_ids[start..end];
        let dst_off = row_i * s_max;
        for (ti, &tok) in tok_slice.iter().enumerate() {
            step_padded[dst_off + ti] = tok as u32;
        }
    }
    let (z_step_enc_bf16, _) = target.forward_encode_latents_with_cache(
        gpu,
        &step_padded,
        n_active,
        s_max,
        Some(&step_lens),
        false,
    )?;
    let z_step_enc_f32 = bf16_to_new_f32(gpu, &z_step_enc_bf16)?;
    let step_lens_dev = upload_i32(
        gpu,
        &step_lens.iter().map(|&v| v as i32).collect::<Vec<_>>(),
    )?;
    let z_step_pooled = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), n_active * d_model)?;
    // SAFETY: Variable-length adaptive avg pool (m=1) + L2 norm (`eps = 1e-6`).
    unsafe {
        gpu.launch_adaptive_avg_pool1d_varlen_fwd(
            z_step_enc_f32.ptr(),
            step_lens_dev.ptr(),
            n_active,
            s_max,
            1,
            d_model,
            POOL_EPS,
            z_step_pooled.ptr(),
        )?;
    }

    let tgt_rollout = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), roll_n)?;
    let mut rollout_mask_u8 = vec![0u8; roll_rows];
    for (row_i, &(bi, s)) in step_coords.iter().enumerate() {
        let src_off = (row_i * d_model * 4) as u64;
        let dst_off = ((bi * max_steps + s) * d_model * 4) as u64;
        // SAFETY: Copy `d_model` FP32 values into slot `(bi, s)` of `tgt_rollout`.
        unsafe {
            gpu.stream.memcpy_d2d_async(
                tgt_rollout.ptr() + dst_off,
                z_step_pooled.ptr() + src_off,
                d_model * 4,
            )?;
        }
        rollout_mask_u8[bi * max_steps + s] = 1;
    }
    let rollout_mask_dev = upload_u8(gpu, &rollout_mask_u8)?;

    // 2. Student question prefill & rollout with step_boundary_emb.
    let mut q_padded = vec![0u32; b * q_max];
    let mut t0s = Vec::with_capacity(b);
    for (bi, rec) in chosen.iter().enumerate() {
        t0s.push(rec.q_ids.len());
        let dst_off = bi * q_max;
        for (ti, &tok) in rec.q_ids.iter().enumerate() {
            q_padded[dst_off + ti] = tok as u32;
        }
    }
    let (out, cache) = online.prefill_and_rollout_fwd_cached_step(
        gpu,
        &q_padded,
        b,
        q_max,
        &t0s,
        &t0s,
        &rollout_ks,
        false,
        None,
        true,
        0,
        0,
        prefill_ckpt,
        true,
    )?;
    let p_rollout_f32 = bf16_to_new_f32(gpu, &out.p_rollout)?;
    let d_p_rollout = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), roll_n)?;

    // 3. L_step-jepa: record UNSCALED loss into MetricSlot::StepJepaLoss, apply loss_scale to grads.
    let k_cos = cfg.train.cosine_k as f32;
    let w_end = cfg.train.endpoint_loss_weight as f32;
    let d_p_sst = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), roll_n)?;
    let k_roll = if w_end > 0.0 {
        k_cos * (1.0 - w_end)
    } else {
        k_cos
    };
    // SAFETY: Buffers hold `[roll_rows, d_model]` FP32 and `[roll_rows]` u8 mask.
    unsafe {
        gpu.launch_cosine_sst_fwd_bwd(
            p_rollout_f32.ptr(),
            tgt_rollout.ptr(),
            Some(rollout_mask_dev.ptr()),
            roll_rows,
            d_model,
            k_roll,
            COSINE_EPS,
            d_p_sst.ptr(),
            None,
            None,
            with_metrics.then_some(&gpu.metrics),
            Some(MetricSlot::StepJepaLoss),
        )?;
        gpu.launch_add_scaled_f32(d_p_rollout.ptr(), d_p_sst.ptr(), loss_scale, roll_n)?;
    }
    if w_end > 0.0 {
        let mut endpoint_mask_u8 = vec![0u8; roll_rows];
        for (bi, &rk) in rollout_ks.iter().enumerate() {
            if rk >= 1 {
                endpoint_mask_u8[bi * max_steps + (rk - 1)] = 1;
            }
        }
        let endpoint_mask_dev = upload_u8(gpu, &endpoint_mask_u8)?;
        let d_p_ep = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), roll_n)?;
        // SAFETY: Endpoint cosine SST loss + gradient scaled by `loss_scale`.
        unsafe {
            gpu.launch_cosine_sst_fwd_bwd(
                p_rollout_f32.ptr(),
                tgt_rollout.ptr(),
                Some(endpoint_mask_dev.ptr()),
                roll_rows,
                d_model,
                k_cos * w_end,
                COSINE_EPS,
                d_p_ep.ptr(),
                None,
                None,
                with_metrics.then_some(&gpu.metrics),
                Some(MetricSlot::StepJepaLoss),
            )?;
            gpu.launch_add_scaled_f32(d_p_rollout.ptr(), d_p_ep.ptr(), loss_scale, roll_n)?;
        }
    }

    if cfg.train.use_vicreg_reg {
        // SAFETY: Accumulates (`+=`) VICReg/Uniformity grads into `d_p_rollout`.
        unsafe {
            gpu.launch_vicreg_unif_fwd_bwd(
                p_rollout_f32.ptr(),
                Some(rollout_mask_dev.ptr()),
                roll_rows,
                d_model,
                (cfg.train.lambda_var as f32) * loss_scale,
                (cfg.train.lambda_cov as f32) * loss_scale,
                (cfg.train.lambda_unif as f32) * loss_scale,
                d_p_rollout.ptr(),
                None,
                with_metrics.then_some(&gpu.metrics),
                Some(MetricSlot::RegLoss),
            )?;
        }
    }

    let mut d_rollout_l2_norm: Option<DeviceBuf<f32>> = None;
    if let Some(reg_mode) = cfg.train.active_reg_mode() {
        let lam = cfg.train.lambda_sigreg as f32;
        let ns = cfg.train.sigreg_num_slices;
        let s = lam * loss_scale;
        match reg_mode {
            RegMode::Sigreg => {
                let sampled;
                let (dirs, num_knots, t_max_s) = match fixed_dirs {
                    Some((d, nk, tm)) => (d, nk, tm),
                    None => {
                        sampled = sample_sigreg_dirs(d_model, ns, rng);
                        (sampled.as_slice(), SIGREG_NUM_KNOTS, SIGREG_T_MAX)
                    }
                };
                let dirs_dev = upload_f32(gpu, dirs)?;
                // SAFETY: Accumulates (`+=`) SIGReg grads into `d_p_rollout`.
                unsafe {
                    gpu.launch_sigreg_epps_pulley_fwd_bwd(
                        p_rollout_f32.ptr(),
                        Some(rollout_mask_dev.ptr()),
                        dirs_dev.ptr(),
                        roll_rows,
                        d_model,
                        ns,
                        num_knots,
                        t_max_s,
                        s,
                        d_p_rollout.ptr(),
                        None,
                        with_metrics.then_some(&gpu.metrics),
                        Some(MetricSlot::RegLoss),
                    )?;
                }
            }
            RegMode::WeakSigreg => {
                let sampled;
                let dirs = match fixed_dirs {
                    Some((d, _, _)) => d,
                    None => {
                        sampled = sample_sigreg_dirs(d_model, ns, rng);
                        sampled.as_slice()
                    }
                };
                let dirs_dev = upload_f32(gpu, dirs)?;
                // SAFETY: Accumulates (`+=`) Weak-SIGReg grads into `d_p_rollout`.
                unsafe {
                    gpu.launch_weak_sigreg_fwd_bwd(
                        p_rollout_f32.ptr(),
                        Some(rollout_mask_dev.ptr()),
                        dirs_dev.ptr(),
                        roll_rows,
                        d_model,
                        ns,
                        s,
                        d_p_rollout.ptr(),
                        None,
                        with_metrics.then_some(&gpu.metrics),
                        Some(MetricSlot::RegLoss),
                    )?;
                }
            }
            RegMode::PolarReg => {
                let sub_orig = polarreg_subsample_from_mask(Some(&rollout_mask_u8), roll_rows);
                let m = sub_orig.len();
                if m >= 2 {
                    let sub_dev = upload_i32(gpu, &sub_orig)?;
                    let q_rad = chi_norm_quantiles(m, d_model);
                    let q_rad_dev = upload_f32(gpu, &q_rad)?;
                    let roll_l2 = cache.pack_rollout_l2_norm_f32(gpu)?;
                    let d_roll_l2 =
                        DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), roll_rows)?;
                    if d_model >= 2 {
                        let q_dir = sphere_dot_quantiles(m * (m - 1) / 2, d_model);
                        let q_dir_dev = upload_f32(gpu, &q_dir)?;
                        // SAFETY: Buffers match `[roll_rows, d_model]`, `sub_orig [m]`, `q_dir`.
                        unsafe {
                            gpu.launch_polarreg_dir_fwd_bwd(
                                p_rollout_f32.ptr(),
                                sub_dev.ptr(),
                                q_dir_dev.ptr(),
                                m,
                                d_model,
                                s,
                                d_p_rollout.ptr(),
                                None,
                                with_metrics.then_some(&gpu.metrics),
                                Some(MetricSlot::RegLoss),
                            )?;
                        }
                    }
                    // SAFETY: `roll_l2` and `d_roll_l2` hold `roll_rows` FP32 elements.
                    unsafe {
                        gpu.launch_polarreg_radial_fwd_bwd(
                            roll_l2.ptr(),
                            sub_dev.ptr(),
                            q_rad_dev.ptr(),
                            m,
                            s,
                            d_roll_l2.ptr(),
                            None,
                            with_metrics.then_some(&gpu.metrics),
                            Some(MetricSlot::RegLoss),
                        )?;
                    }
                    d_rollout_l2_norm = Some(d_roll_l2);
                }
            }
        }
    }

    // 4. HaltingHead (masked BCE; unscaled loss into MetricSlot::HaltLoss).
    let mut halt_logits_trace: Option<Vec<f32>> = None;
    if cfg.train.lambda_halt > 0.0 {
        let mut halt_targets = vec![0.0f32; roll_rows];
        let mut halt_mask = vec![0u8; roll_rows];
        for (bi, &rk) in rollout_ks.iter().enumerate() {
            for s in 0..rk {
                let idx = bi * max_steps + s;
                halt_mask[idx] = 1;
                if s + 1 == rk {
                    halt_targets[idx] = 1.0;
                }
            }
        }
        let targets_dev = upload_f32(gpu, &halt_targets)?;
        let mask_dev = upload_u8(gpu, &halt_mask)?;
        let sh = online.step_heads.as_mut().ok_or_else(|| {
            AppError::Config(
                "lambda_halt > 0 requires step_heads (model.step_max_k > 0)".to_string(),
            )
        })?;
        halt_logits_trace = sh.halting_fwd_bwd(
            gpu,
            &p_rollout_f32,
            &targets_dev,
            Some(&mask_dev),
            roll_rows,
            n_active,
            cfg.train.lambda_halt as f32,
            loss_scale,
            &d_p_rollout,
            with_metrics,
            trace,
        )?;
    }

    // 5. InverseDynamicsHead (masked CE; unscaled loss into MetricSlot::InvLoss).
    let mut d_p_prefix: Option<DeviceBuf<f32>> = None;
    let mut inv_trace = None;
    if cfg.train.lambda_inv > 0.0 && cfg.model.has_inv_dynamics() {
        let mut dom_labels = Vec::with_capacity(b);
        let mut con_labels = Vec::with_capacity(b);
        let mut act_labels = Vec::with_capacity(b);
        for rec in chosen {
            dom_labels.push(rec.domain_id);
            con_labels.push(rec.constraint_id);
            act_labels.push(rec.action_id);
        }
        let dp = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), b * q_max * d_model)?;
        let sh = online.step_heads.as_mut().ok_or_else(|| {
            AppError::Config(
                "lambda_inv > 0 requires step_heads (model.step_max_k > 0)".to_string(),
            )
        })?;
        inv_trace = sh.inv_dyn_fwd_bwd(
            gpu,
            &out.p_prefix,
            cache.t0s_dev(),
            &out.p_rollout,
            InvDynLabels {
                domain: &dom_labels,
                constraint: &con_labels,
                action: &act_labels,
            },
            b,
            q_max,
            max_steps,
            cfg.train.lambda_inv as f32,
            loss_scale,
            cfg.model.norm_eps as f32,
            &dp,
            &d_p_rollout,
            with_metrics,
            trace,
        )?;
        d_p_prefix = Some(dp);
    }

    if with_metrics {
        // SAFETY: `MetricSlot::StepQaCount` is in bounds of `gpu.metrics`.
        unsafe {
            gpu.launch_metrics_add_scalar(&gpu.metrics, MetricSlot::StepQaCount, 1.0)?;
        }
    }

    // 6. Backward through prefill + rollout + step_boundary_emb.
    online.prefill_and_rollout_bwd_with_radial(
        gpu,
        &cache,
        None,
        d_p_prefix.as_ref(),
        None,
        Some(&d_p_rollout),
        None,
        None,
        None,
        d_rollout_l2_norm.as_ref(),
    )?;

    if trace {
        let mut stages: NamedTraceStages = Vec::new();
        let (embed, blocks) = cache.extract_prefix_trace()?;
        stages.push(("embed".to_string(), embed));
        for (i, (pa, pm)) in blocks.into_iter().enumerate() {
            stages.push((format!("blocks.{i}.post_attn"), pa));
            stages.push((format!("blocks.{i}.post_mlp"), pm));
        }
        stages.push((
            "norm_f".to_string(),
            download_bf16_to_f32(&out.z_enc_prefix)?,
        ));
        stages.push((
            "predictor".to_string(),
            download_bf16_to_f32(&out.p_prefix)?,
        ));
        let p_roll_host = download_bf16_to_f32(&out.p_rollout)?;
        for s in 0..out.max_steps {
            let mut step_vec = Vec::with_capacity(b * d_model);
            for bi in 0..b {
                let off = (bi * out.max_steps + s) * d_model;
                step_vec.extend_from_slice(&p_roll_host[off..off + d_model]);
            }
            stages.push((format!("rollout_step_{s}"), step_vec));
        }
        if let Some(hl) = halt_logits_trace {
            stages.push(("halting_logits".to_string(), hl));
        }
        if let Some(ic) = inv_trace {
            stages.push(("inv_dynamics.norm".to_string(), ic.norm_h));
            if let Some(lg) = ic.domain_logits {
                stages.push(("inv_dynamics.domain_logits".to_string(), lg));
            }
            if let Some(lg) = ic.constraint_logits {
                stages.push(("inv_dynamics.constraint_logits".to_string(), lg));
            }
            if let Some(lg) = ic.action_logits {
                stages.push(("inv_dynamics.action_logits".to_string(), lg));
            }
        }
        let m_host = gpu.metrics.read_host()?;
        let reg_unscaled = if loss_scale != 0.0 {
            m_host[MetricSlot::RegLoss as usize] / loss_scale
        } else {
            0.0
        };
        let total = m_host[MetricSlot::StepJepaLoss as usize]
            + m_host[MetricSlot::InvLoss as usize]
            + m_host[MetricSlot::HaltLoss as usize]
            + reg_unscaled;
        stages.push(("loss".to_string(), vec![total]));
        Ok(Some(stages))
    } else {
        Ok(None)
    }
}

/// GPU collapse-metrics and multi-horizon drift probe matching `phase2::run_collapse_probe`.
///
/// Runs the 4-sample rollout strictly on GPU in eval mode (`training = false`, `lora = None`,
/// `return_mid = false`) and downloads only the compact probe slices at checkpoint intervals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_collapse_probe_cuda(
    online: &mut CudaReasoner,
    target: &mut CudaReasoner,
    gpu: &mut CudaBackend,
    ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    cosine_k: f32,
) -> Result<Option<(CollapseMetrics, Option<RolloutDriftMetrics>)>> {
    let probe_rows: Vec<usize> = (0..batch_size)
        .filter(|&bi| valid_lens[bi] >= 2)
        .take(4)
        .collect();
    if probe_rows.is_empty() {
        return Ok(None);
    }
    let pb = probe_rows.len();
    let d_model = online.cfg.d_model;
    let m_steps = online.cfg.latent_steps;
    let mut p_ids = vec![0u32; pb * t_max];
    let mut p_vlens = Vec::with_capacity(pb);
    let mut p_t0s = Vec::with_capacity(pb);
    let mut p_ks = Vec::with_capacity(pb);
    for (out_i, &src_i) in probe_rows.iter().enumerate() {
        let vl = valid_lens[src_i];
        let k = m_steps.min(vl - 1).max(1);
        let t0 = (vl - k).max(1);
        p_ids[out_i * t_max..out_i * t_max + vl]
            .copy_from_slice(&ids[src_i * t_max..src_i * t_max + vl]);
        p_vlens.push(vl);
        p_t0s.push(t0);
        p_ks.push(k);
    }
    let (out, _) = online.prefill_and_rollout_fwd_cached(
        gpu, &p_ids, pb, t_max, &p_vlens, &p_t0s, &p_ks, false, None, false, 0, 0, false,
    )?;
    let p_f32_dev = bf16_to_new_f32(gpu, &out.p_rollout)?;
    let mut p_host = vec![0.0f32; p_f32_dev.len()];
    p_f32_dev.download(&mut p_host)?;

    let mut latents = Vec::new();
    let mut n_samples = 0usize;
    for (bi, &k) in p_ks.iter().enumerate() {
        for s in 0..k {
            let off = (bi * out.max_steps + s) * d_model;
            latents.extend_from_slice(&p_host[off..off + d_model]);
            n_samples += 1;
        }
    }
    if n_samples == 0 {
        return Ok(None);
    }
    let collapse = compute_collapse_metrics(&latents, n_samples, d_model)?;

    let drift_rows: Vec<usize> = probe_rows
        .iter()
        .copied()
        .filter(|&bi| valid_lens[bi] >= 3)
        .collect();
    let drift = if drift_rows.is_empty() || m_steps == 0 {
        None
    } else {
        let min_vl = drift_rows.iter().map(|&bi| valid_lens[bi]).min().unwrap();
        let k_max = 16usize.min(m_steps).min(min_vl.saturating_sub(2));
        if k_max == 0 {
            None
        } else {
            let db = drift_rows.len();
            let mut d_ids = vec![0u32; db * t_max];
            let mut d_vlens = Vec::with_capacity(db);
            let mut d_t0s = Vec::with_capacity(db);
            let d_ks = vec![k_max; db];
            for (out_i, &src_i) in drift_rows.iter().enumerate() {
                let vl = valid_lens[src_i];
                let t0 = (vl - k_max - 1).max(1);
                d_ids[out_i * t_max..out_i * t_max + vl]
                    .copy_from_slice(&ids[src_i * t_max..src_i * t_max + vl]);
                d_vlens.push(vl);
                d_t0s.push(t0);
            }
            let (z_target_bf16, _) = target.forward_encode_latents_with_cache(
                gpu,
                &d_ids,
                db,
                t_max,
                Some(&d_vlens),
                false,
            )?;
            let z_tgt_f32_dev = bf16_to_new_f32(gpu, &z_target_bf16)?;
            let mut z_tgt_host = vec![0.0f32; z_tgt_f32_dev.len()];
            z_tgt_f32_dev.download(&mut z_tgt_host)?;

            let (d_out, _) = online.prefill_and_rollout_fwd_cached(
                gpu, &d_ids, db, t_max, &d_vlens, &d_t0s, &d_ks, false, None, false, 0, 0, false,
            )?;
            let dp_f32_dev = bf16_to_new_f32(gpu, &d_out.p_rollout)?;
            let mut dp_host = vec![0.0f32; dp_f32_dev.len()];
            dp_f32_dev.download(&mut dp_host)?;

            compute_rollout_drift_from_tensors(
                &dp_host,
                &z_tgt_host,
                db,
                t_max,
                d_out.max_steps,
                d_model,
                &d_t0s,
                &d_ks,
                cosine_k,
            )?
        }
    };

    Ok(Some((collapse, drift)))
}

/// GPU Dual-Talker validation NLL matching `dual::evaluate_dual_qa_val_loss`.
///
/// Runs strictly in eval forward mode (`forward_loss_only`) without touching model weights,
/// gradients, optimizer state, or `gpu.metrics`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_dual_qa_val_loss_cuda(
    dual: &mut CudaDualTalker,
    adapted: &mut CudaReasoner,
    lora: Option<&CudaLoRAAdapter>,
    val_rows: &[QaDualRecord],
    cfg: &ExperimentConfig,
    gpu: &mut CudaBackend,
    use_multilayer: bool,
) -> Result<f64> {
    let sample_n = val_rows.len().min(MAX_VAL_SAMPLES);
    if sample_n == 0 {
        return Ok(0.0);
    }
    let bs = cfg.train.batch_size.max(1);
    let m_steps = cfg.model.latent_steps;
    let d_model = cfg.model.d_model;
    let m_lat = if use_multilayer { 2 * m_steps } else { m_steps };

    let mut total_nll = 0.0f64;
    let mut total_tokens = 0usize;
    let mut start = 0usize;
    while start < sample_n {
        let end = (start + bs).min(sample_n);
        let chunk: Vec<&QaDualRecord> = val_rows[start..end].iter().collect();
        let cb = chunk.len();
        let (rp_padded, rp_max, rp_lens, ctx_padded, tgt_padded, _, seq_max) =
            pad_qa_dual_batch(&chunk);
        let rollout_ks = vec![m_steps; cb];

        let (r_out, _) = adapted.prefill_and_rollout_fwd_cached(
            gpu,
            &rp_padded,
            cb,
            rp_max,
            &rp_lens,
            &rp_lens,
            &rollout_ks,
            use_multilayer,
            lora,
            false,
            0,
            0,
            false,
        )?;
        let latents_bf16 = if use_multilayer {
            let zm = r_out.z_mid_rollout.as_ref().ok_or_else(|| {
                AppError::InvalidInput("missing z_mid_rollout during dual val eval".to_string())
            })?;
            let packed = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), cb * m_lat * d_model)?;
            // SAFETY: Packs `[z_mid, p_rollout]` -> `[cb, 2*M, D]` BF16.
            unsafe {
                gpu.launch_pack_multilayer_bf16(
                    zm.ptr(),
                    r_out.p_rollout.ptr(),
                    cb,
                    m_steps,
                    d_model,
                    packed.ptr(),
                )?;
            }
            packed
        } else {
            r_out.p_rollout
        };

        let (batch_nll, valid) = dual.forward_loss_only(
            gpu,
            &ctx_padded,
            cb,
            seq_max,
            &latents_bf16,
            m_lat,
            &tgt_padded,
        )?;
        total_nll += batch_nll;
        total_tokens += valid;
        start = end;
    }

    Ok(total_nll / (total_tokens.max(1) as f64))
}

// ---------------------------------------------------------------------------
// Phase 1 CUDA validation helper
// ---------------------------------------------------------------------------

fn evaluate_phase1_val_loss_cuda(
    model: &mut CudaReasonerPhase1,
    gpu: &mut CudaBackend,
    val_ds: &MemmapShardDataset,
    batch_size: usize,
    val_batches: usize,
    prefill_ckpt: bool,
) -> Result<f64> {
    let ctx_len = val_ds.ctx_len();
    let end = val_ds.len().min(val_batches.saturating_mul(batch_size));
    let mut total_nll = 0.0f64;
    let mut total_valid = 0usize;
    let mut y_scratch = vec![0u32; ctx_len];
    let mut start = 0usize;
    while start < end {
        let cb = (end - start).min(batch_size);
        let mut x_batch = vec![0u32; cb * ctx_len];
        let mut y_batch = vec![0i32; cb * ctx_len];
        for bi in 0..cb {
            let off = bi * ctx_len;
            val_ds.get_window(start + bi, &mut x_batch[off..off + ctx_len], &mut y_scratch)?;
            for (dst, &src) in y_batch[off..off + ctx_len].iter_mut().zip(y_scratch.iter()) {
                *dst = src as i32;
            }
        }
        let (nll, valid) =
            model.forward_loss_only(gpu, &x_batch, &y_batch, cb, ctx_len, prefill_ckpt)?;
        total_nll += nll;
        total_valid += valid;
        start += cb;
    }
    Ok(total_nll / (total_valid.max(1) as f64))
}

// ---------------------------------------------------------------------------
// Top-level GPU-resident Phase 1 pretraining runner
// ---------------------------------------------------------------------------

pub fn run_phase1_cuda(cfg: &ExperimentConfig, args: &Phase1Args) -> Result<PathBuf> {
    cfg.validate()?;
    let ordinal = parse_cuda_ordinal(&args.device, "run_phase1_cuda")?;
    let ckpt_mode = GradCheckpointMode::parse(&args.grad_checkpointing)?;
    let total_steps = args.max_steps.unwrap_or(cfg.train.max_steps);
    if total_steps == 0 {
        return Err(AppError::InvalidInput(
            "Phase 1 total_steps must be > 0".to_string(),
        ));
    }
    std::fs::create_dir_all(&args.ckpt_dir)?;

    let train_shards = discover_train_shards(&args.shards_dir)?;
    let train_ds = MemmapShardDataset::open(&train_shards, cfg.model.ctx_len, None)?;
    let val_shards = discover_val_shards(&args.shards_dir, args.val_shards_dir.as_deref())?;
    let val_ds = if val_shards.is_empty() {
        None
    } else {
        Some(MemmapShardDataset::open(
            &val_shards,
            cfg.model.ctx_len,
            None,
        )?)
    };

    let mut init_rng = ChaCha20Rng::new(cfg.train.seed);
    let mut model_cpu = ReasonerPhase1::new(&cfg.model, &mut init_rng)?;

    let param_names: Vec<String> = model_cpu
        .named_shapes()
        .into_iter()
        .map(|(n, _)| n.to_string())
        .collect();
    let param_name_refs: Vec<&str> = param_names.iter().map(String::as_str).collect();
    let shapes_owned: Vec<(String, Vec<usize>)> = model_cpu
        .named_shapes()
        .into_iter()
        .map(|(n, s)| (n.to_string(), s.to_vec()))
        .collect();
    let shapes_refs: Vec<(&str, &[usize])> = shapes_owned
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();
    let param_lens: Vec<usize> = model_cpu
        .named_params()
        .into_iter()
        .map(|(_, p)| p.len())
        .collect();
    let group_meta = build_param_group_meta(&shapes_refs, cfg.train.weight_decay, 1.0, 1.0, 1.0);

    let mut start_step = 0usize;
    let mut best_val_loss = f64::INFINITY;
    let mut loaded_opt = None;
    let latest_dir = args.ckpt_dir.join("latest");
    let has_rust_latest = args.resume
        && latest_dir.join("train_state.json").is_file()
        && latest_dir.join("optimizer.safetensors").is_file();

    if args.resume && !has_rust_latest && latest_dir.join("train_state.json").is_file() {
        return Err(AppError::InvalidInput(format!(
            "found '{}' without optimizer.safetensors; refusing to restart at step 0 and overwrite it",
            latest_dir.display(),
        )));
    }

    let muon_hp = MuonHyperparams::from_train_config(&cfg.train);
    let shape_slices: Vec<&[usize]> = shapes_refs.iter().map(|&(_, s)| s).collect();
    if has_rust_latest {
        let ckpt = load_checkpoint(&args.ckpt_dir, "latest")?;
        model_cpu.load_safetensors(&ckpt.model)?;
        if let Some(ref opt_t) = ckpt.optimizer {
            loaded_opt = Some(HybridOptimizerState::load_from_safetensors(
                opt_t,
                &param_name_refs,
                group_meta.clone(),
                &param_lens,
                &shape_slices,
                cfg.train.optimizer,
                muon_hp,
            )?);
        }
        start_step = parse_state_usize(&ckpt.state, "step", 0);
        best_val_loss = parse_state_f64(&ckpt.state, "best_val_loss", f64::INFINITY);
    }

    let mut gpu = CudaBackend::new(ordinal, &cfg.model, cfg.train.batch_size, ckpt_mode)?;
    let weave_cfg = setup_weave_profile(
        &mut gpu,
        args.weave_profile_out.as_deref(),
        args.weave_profile_steps,
    )?;
    let prefill_ckpt = gpu.checkpoint_decision.prefill_checkpoint;
    let mut model = CudaReasonerPhase1::from_cpu(&gpu, &model_cpu)?;
    let mut opt = CudaHybridOptimizer::new(
        &gpu.stream,
        &shapes_refs,
        group_meta,
        cfg.train.optimizer,
        muon_hp,
    )?;
    if let Some(ref st) = loaded_opt {
        opt.load_from_cpu_state(st)?;
    }

    let mut shard_cursor = ShardCursor::new(
        train_ds.len(),
        cfg.train.seed.wrapping_add(start_step as u64),
    )?;
    let mut timer = CheckpointTimer::new(
        cfg.train.checkpoint_every_steps,
        cfg.train.checkpoint_every_minutes,
    );
    let batch_size = cfg.train.batch_size;
    let seq_len = cfg.model.ctx_len;
    let grad_accum = cfg.train.grad_accum_steps;
    let grad_scale = 1.0 / (grad_accum as f32);
    let run_val = val_ds.is_some() && args.val_batches > 0;

    gpu.metrics.zero_async()?;
    let mut scaler = DynamicGradScaler::for_precision(gpu.half_precision());
    let mut ce_acc = 0.0f64;
    let mut steps_since_flush = 0usize;

    for step in (start_step + 1)..=total_steps {
        maybe_activate_weave(&mut gpu, weave_cfg.as_ref(), step, total_steps)?;
        let lr_mult =
            cosine_lr_multiplier(step, total_steps, cfg.train.warmup_steps, P1_MIN_LR_RATIO);
        let cur_lr = cfg.train.lr * (lr_mult as f64);
        let cur_scale = scaler.scale();
        let scaled_gs = grad_scale * cur_scale;

        model.zero_grad_async()?;
        for _ in 0..grad_accum {
            let (x_batch, y_batch) = shard_cursor.next_xy_batch(&train_ds, batch_size)?;
            let _ = model.forward_bwd(
                &mut gpu,
                &x_batch,
                &y_batch,
                batch_size,
                seq_len,
                scaled_gs,
                prefill_ckpt,
                true,
            )?;
        }

        let stepped = {
            let mut params_mut = model.params_mut();
            opt.step_all_scaled(
                &mut gpu,
                &mut params_mut,
                lr_mult,
                cfg.train.lr as f32,
                cfg.train.grad_clip as f32,
                cur_scale,
                scaler.is_enabled(),
            )?
        };
        if scaler.is_enabled() {
            let m_host = gpu.metrics.read_host()?;
            gpu.metrics.zero_async()?;
            if stepped {
                ce_acc += (m_host[MetricSlot::CeLoss as usize] as f64) / (cur_scale as f64);
                steps_since_flush += 1;
            }
            scaler.update(stepped);
            if scaler.consecutive_skips() >= FP16_MAX_CONSECUTIVE_SKIPS {
                return Err(AppError::Cuda(format!(
                    "[phase1] FP16 DynamicGradScaler hit {} consecutive overflow skips at step {step}/{total_steps} (fp16_scale={:.0}); aborting to prevent wasted compute — lower train.lr or train.muon_theta_peak",
                    scaler.consecutive_skips(),
                    scaler.scale()
                )));
            }
        } else {
            steps_since_flush += 1;
        }

        let save_now = timer.should_save(step, total_steps);
        let log_now = should_log_step(step, total_steps, args.log_every);
        if save_now || log_now {
            let denom = steps_since_flush.max(1) as f64;
            let avg_loss = if scaler.is_enabled() {
                let l = ce_acc / denom;
                ce_acc = 0.0;
                l
            } else {
                let m_host = gpu.metrics.read_host()?;
                gpu.metrics.zero_async()?;
                (m_host[MetricSlot::CeLoss as usize] as f64) / denom
            };
            let had_valid_steps = steps_since_flush > 0;
            steps_since_flush = 0;

            if log_now {
                if scaler.is_enabled() {
                    println!(
                        "[phase1] step {step}/{total_steps} loss={avg_loss:.5} lr={cur_lr:.6e} fp16_scale={:.0} skip={}",
                        scaler.scale(),
                        scaler.skipped_steps()
                    );
                } else {
                    println!(
                        "[phase1] step {step}/{total_steps} loss={avg_loss:.5} lr={cur_lr:.6e}"
                    );
                }
            }
            if save_now {
                let mut state_map = BTreeMap::new();
                insert_str(&mut state_map, "phase", "phase1");
                insert_usize(&mut state_map, "step", step);
                insert_f64(&mut state_map, "train_loss", avg_loss);
                insert_f64(&mut state_map, "lr", cur_lr);
                insert_f64(&mut state_map, "lr_mult", lr_mult as f64);

                let is_best = if run_val {
                    let vds = val_ds.as_ref().ok_or_else(|| {
                        AppError::InvalidInput("missing validation dataset".to_string())
                    })?;
                    let val_loss = evaluate_phase1_val_loss_cuda(
                        &mut model,
                        &mut gpu,
                        vds,
                        batch_size,
                        args.val_batches,
                        prefill_ckpt,
                    )?;
                    let better = val_loss.is_finite() && val_loss < best_val_loss;
                    if better {
                        best_val_loss = val_loss;
                    }
                    insert_f64(&mut state_map, "val_loss", val_loss);
                    insert_f64(&mut state_map, "best_val_loss", best_val_loss);
                    better
                } else {
                    let better =
                        had_valid_steps && avg_loss.is_finite() && avg_loss < best_val_loss;
                    if better {
                        best_val_loss = avg_loss;
                    }
                    insert_f64(&mut state_map, "best_val_loss", best_val_loss);
                    better
                };

                model.sync_to_cpu(&mut model_cpu)?;
                let opt_cpu = opt.download_to_cpu_state()?;
                let state_json = JsonValue::Object(state_map);
                let model_tensors = model_cpu.to_safetensors()?;
                let opt_tensors = opt_cpu.to_safetensors(&param_name_refs)?;
                if is_best {
                    save_checkpoint_atomic(
                        &args.ckpt_dir,
                        "best_val",
                        &model_tensors,
                        Some(&opt_tensors),
                        None,
                        &state_json,
                        true,
                    )?;
                }
                save_checkpoint_atomic(
                    &args.ckpt_dir,
                    "latest",
                    &model_tensors,
                    Some(&opt_tensors),
                    None,
                    &state_json,
                    true,
                )?;
                append_metrics_jsonl(&args.ckpt_dir, &state_json)?;
                timer.mark_saved();
            }
        }
    }

    let out_path = args.ckpt_dir.join("reasoner_phase1.safetensors");
    let best_src = args.ckpt_dir.join("best_val").join("model.safetensors");
    let latest_src = args.ckpt_dir.join("latest").join("model.safetensors");
    if best_src.is_file() {
        copy_file_atomic(&best_src, &out_path)?;
    } else if latest_src.is_file() {
        copy_file_atomic(&latest_src, &out_path)?;
    } else {
        model.sync_to_cpu(&mut model_cpu)?;
        write_safetensors_atomic(&out_path, &model_cpu.to_safetensors()?)?;
    }
    finish_weave_profile(&mut gpu, weave_cfg.as_ref())?;
    Ok(out_path)
}

// ---------------------------------------------------------------------------
// Top-level GPU-resident Phase 2 runner
// ---------------------------------------------------------------------------

pub fn run_phase2_cuda(cfg: &ExperimentConfig, args: &Phase2Args) -> Result<PathBuf> {
    cfg.validate()?;
    validate_phase2_step_qa_args(cfg, args.step_qa_path.as_deref())?;
    let ordinal = parse_cuda_ordinal(&args.device, "run_phase2_cuda")?;
    let ckpt_mode = GradCheckpointMode::parse(&args.grad_checkpointing)?;
    std::fs::create_dir_all(&args.ckpt_dir)?;

    let qa_sst = load_filtered_qa_sst(args.qa_sst_path.as_deref(), cfg.model.ctx_len)?;
    let qa_align = load_filtered_qa_align(args.qa_align_path.as_deref(), cfg.model.ctx_len)?;
    let step_qa = load_filtered_step_qa(args.step_qa_path.as_deref(), &cfg.model)?;
    let has_qa = !qa_sst.is_empty() || !qa_align.is_empty();
    let (p2a_steps, p2b_steps) = resolve_phase2_steps(
        cfg,
        has_qa,
        args.max_steps,
        args.phase2a_steps,
        args.phase2b_steps,
    );
    let total_steps = p2a_steps
        .checked_add(p2b_steps)
        .ok_or_else(|| AppError::InvalidInput("Phase 2 total_steps overflow".to_string()))?;
    if total_steps == 0 {
        return Err(AppError::InvalidInput(
            "Phase 2 total steps must be > 0".to_string(),
        ));
    }

    let mut init_rng = ChaCha20Rng::new(cfg.train.seed);
    let mut online_cpu = JEPAReasoner::new_phase2_sst(&cfg.model, &mut init_rng)?;
    let mut target_cpu = JEPAReasoner::new_phase2_target(&cfg.model, &mut init_rng)?;
    let phase1_state = load_model_safetensors(&args.phase1_ckpt)?;
    online_cpu.load_phase1_state_dict(&phase1_state)?;
    target_cpu.load_phase1_state_dict(&phase1_state)?;

    let param_names: Vec<String> = online_cpu
        .named_shapes()
        .into_iter()
        .map(|(n, _)| n.to_string())
        .collect();
    let param_name_refs: Vec<&str> = param_names.iter().map(String::as_str).collect();
    let shapes_owned: Vec<(String, Vec<usize>)> = online_cpu
        .named_shapes()
        .into_iter()
        .map(|(n, s)| (n.to_string(), s.to_vec()))
        .collect();
    let shapes_refs: Vec<(&str, &[usize])> = shapes_owned
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();
    let param_lens: Vec<usize> = online_cpu
        .named_params()
        .into_iter()
        .map(|(_, p)| p.len())
        .collect();
    let group_meta = build_param_group_meta(&shapes_refs, cfg.train.weight_decay, 0.1, 2.0, 1.0);

    let mut start_step = 0usize;
    let mut best_loss = f64::INFINITY;
    let mut is_warm_resumed = false;
    let mut loaded_opt = None;

    let has_rust_latest = args.resume
        && args
            .ckpt_dir
            .join("latest")
            .join("train_state.json")
            .is_file()
        && args
            .ckpt_dir
            .join("latest")
            .join("optimizer.safetensors")
            .is_file();

    if args.resume && !has_rust_latest && args.warm_resume_weights.is_none() {
        let latest_dir = args.ckpt_dir.join("latest");
        if latest_dir.join("train_state.json").is_file() {
            return Err(AppError::InvalidInput(format!(
                "found '{}' without optimizer.safetensors; refusing to restart at step 0 and overwrite it — pass --warm-resume-weights '{}'",
                latest_dir.display(),
                latest_dir.display(),
            )));
        }
    }

    let muon_hp = MuonHyperparams::from_train_config(&cfg.train);
    let shape_slices: Vec<&[usize]> = shapes_refs.iter().map(|&(_, s)| s).collect();
    if has_rust_latest {
        let ckpt = load_checkpoint(&args.ckpt_dir, "latest")?;
        online_cpu.load_safetensors(&ckpt.model)?;
        if let Some(ref extra) = ckpt.extra {
            target_cpu.load_safetensors_ignore_v4_heads(extra)?;
        } else {
            target_cpu.load_safetensors_ignore_v4_heads(&ckpt.model)?;
        }
        if let Some(ref opt_t) = ckpt.optimizer {
            loaded_opt = Some(HybridOptimizerState::load_from_safetensors(
                opt_t,
                &param_name_refs,
                group_meta.clone(),
                &param_lens,
                &shape_slices,
                cfg.train.optimizer,
                muon_hp,
            )?);
        }
        start_step = parse_state_usize(&ckpt.state, "step", 0);
        best_loss = parse_state_f64(&ckpt.state, "best_val_loss", f64::INFINITY);
    } else if let Some(ref warm_dir) = args.warm_resume_weights {
        let warm = load_warm_resume_weights(warm_dir)?;
        let missing_v4 = online_cpu.load_safetensors_warm_resume(&warm.model)?;
        if !missing_v4.is_empty() {
            eprintln!(
                "[phase2] warm-resume: initialized {} missing V4 head tensor(s) from scratch: {}",
                missing_v4.len(),
                missing_v4.join(", ")
            );
        }
        if let Some(ref extra) = warm.extra {
            target_cpu.load_safetensors_ignore_v4_heads(extra)?;
        } else {
            target_cpu.load_safetensors_ignore_v4_heads(&warm.model)?;
        }
        start_step = warm.step;
        best_loss = warm.best_val_loss;
        is_warm_resumed = true;
    }

    {
        let on_named = online_cpu.named_params();
        let tgt_named = target_cpu.named_params();
        validate_ema_key_sets(&on_named, &tgt_named)?;
    }

    let mut gpu = CudaBackend::new(ordinal, &cfg.model, cfg.train.batch_size, ckpt_mode)?;
    let weave_cfg = setup_weave_profile(
        &mut gpu,
        args.weave_profile_out.as_deref(),
        args.weave_profile_steps,
    )?;
    let prefill_ckpt = gpu.checkpoint_decision.prefill_checkpoint;
    let mut online = CudaReasoner::from_cpu(&gpu, &online_cpu, true)?;
    let mut target = CudaReasoner::from_cpu(&gpu, &target_cpu, false)?;
    let mut opt = CudaHybridOptimizer::new(
        &gpu.stream,
        &shapes_refs,
        group_meta,
        cfg.train.optimizer,
        muon_hp,
    )?;
    if let Some(ref st) = loaded_opt {
        opt.load_from_cpu_state(st)?;
    }

    let shard_paths = discover_train_shards(&args.shards_dir)?;
    let train_ds = MemmapShardDataset::open(&shard_paths, cfg.model.ctx_len, None)?;
    let mut shard_cursor = ShardCursor::new(
        train_ds.len(),
        cfg.train.seed.wrapping_add(start_step as u64),
    )?;
    let mut rng = ChaCha20Rng::new(
        cfg.train
            .seed
            .wrapping_add(17)
            .wrapping_add(start_step as u64),
    );
    let mut timer = CheckpointTimer::new(
        cfg.train.checkpoint_every_steps,
        cfg.train.checkpoint_every_minutes,
    );

    let parallel_steps = if p2a_steps >= 2 && cfg.train.parallel_sst_frac < 1.0 {
        ((p2a_steps as f64) * cfg.train.parallel_sst_frac)
            .round()
            .min((p2a_steps - 1) as f64) as usize
    } else {
        ((p2a_steps as f64) * cfg.train.parallel_sst_frac).round() as usize
    };

    gpu.metrics.zero_async()?;
    let use_step_qa = !step_qa.is_empty() && cfg.train.step_qa_frac > 0.0;
    let mut scaler = DynamicGradScaler::for_precision(gpu.half_precision());
    let mut pref_acc = 0.0f64;
    let mut roll_acc = 0.0f64;
    let mut reg_acc = 0.0f64;
    let mut align_acc = 0.0f64;
    let mut infonce_acc = 0.0f64;
    let mut step_jepa_acc = 0.0f64;
    let mut inv_acc = 0.0f64;
    let mut halt_acc = 0.0f64;
    let mut step_qa_cnt_acc = 0.0f64;
    let mut steps_since_flush = 0usize;
    let mut last_probe: Option<(Vec<u32>, usize, usize, Vec<usize>)> = None;

    for step in (start_step + 1)..=total_steps {
        maybe_activate_weave(&mut gpu, weave_cfg.as_ref(), step, total_steps)?;
        let cur_scale = scaler.scale();
        let lr_mult = if is_warm_resumed && args.rewarmup_steps > 0 {
            warm_resume_lr_multiplier(
                step,
                start_step,
                total_steps,
                cfg.train.warmup_steps,
                args.rewarmup_steps,
                P2_MIN_LR_RATIO,
            )
        } else {
            cosine_lr_multiplier(step, total_steps, cfg.train.warmup_steps, P2_MIN_LR_RATIO)
        };
        let cur_lr = cfg.train.lr * (lr_mult as f64);
        let is_phase2b = step > p2a_steps && (!qa_sst.is_empty() || !qa_align.is_empty());
        let phase_tag = if is_phase2b { "phase2b" } else { "phase2a" };

        online.zero_grad_async()?;
        let grad_accum = cfg.train.grad_accum_steps;
        let grad_scale = 1.0 / (grad_accum as f32);
        let scaled_gs = grad_scale * cur_scale;

        for _ in 0..grad_accum {
            if use_step_qa && (rng.next_f32() as f64) < cfg.train.step_qa_frac {
                let b = cfg.train.batch_size;
                let chosen: Vec<&StepQaRecord> = (0..b)
                    .map(|_| &step_qa[rng.gen_range(step_qa.len())])
                    .collect();
                phase2_step_qa_cuda(
                    cfg,
                    &mut online,
                    &mut target,
                    &mut gpu,
                    &chosen,
                    scaled_gs,
                    &mut rng,
                    None,
                    prefill_ckpt,
                    true,
                )?;
                continue;
            }

            let replay_w = if is_phase2b && cfg.train.phase2b_replay_frac > 0.0 {
                cfg.train.phase2b_replay_frac as f32
            } else {
                0.0
            };
            let qa_budget = 1.0 - replay_w;
            let align_w =
                if is_phase2b && !qa_align.is_empty() && cfg.train.answer_align_weight > 0.0 {
                    if qa_sst.is_empty() {
                        qa_budget
                    } else {
                        qa_budget * (cfg.train.answer_align_weight as f32)
                    }
                } else {
                    0.0
                };
            let sst_w = qa_budget - align_w;

            if !is_phase2b {
                let b = cfg.train.batch_size;
                let seq_len = cfg.model.ctx_len;
                let input_ids = shard_cursor.next_batch(&train_ds, b)?;
                let valid_lens = vec![seq_len; b];
                last_probe = Some((input_ids.clone(), b, seq_len, valid_lens.clone()));

                if step <= parallel_steps || seq_len < 4 {
                    phase2_parallel_sst_cuda(
                        cfg,
                        &mut online,
                        &mut target,
                        &mut gpu,
                        &input_ids,
                        b,
                        seq_len,
                        &valid_lens,
                        scaled_gs,
                        &mut rng,
                        None,
                        prefill_ckpt,
                        true,
                    )?;
                } else {
                    let bptt_idx = step - parallel_steps - 1;
                    let bptt_total = p2a_steps.saturating_sub(parallel_steps).max(1);
                    let sched = &cfg.train.rollout_k_schedule;
                    let sched_idx = ((bptt_idx * sched.len()) / bptt_total).min(sched.len() - 1);
                    let rollout_steps = sched[sched_idx].min(seq_len - 2);
                    let max_t0 = seq_len - 1 - rollout_steps;
                    let min_t0 = 1usize.max(max_t0.min(seq_len / 4));
                    let t0 = if max_t0 > min_t0 {
                        min_t0 + rng.gen_range(max_t0 - min_t0 + 1)
                    } else {
                        max_t0
                    };
                    let t0s = vec![t0; b];
                    let rks = vec![rollout_steps; b];
                    phase2_rollout_sst_cuda(
                        cfg,
                        &mut online,
                        &mut target,
                        &mut gpu,
                        &input_ids,
                        b,
                        seq_len,
                        &valid_lens,
                        &t0s,
                        &rks,
                        scaled_gs,
                        &mut rng,
                        None,
                        prefill_ckpt,
                        true,
                    )?;
                }
            } else {
                if sst_w > 0.0 && !qa_sst.is_empty() {
                    let b = cfg.train.batch_size;
                    let mut parallel_rows: Vec<&QaSstRecord> = Vec::new();
                    let mut rollout_rows: Vec<(&QaSstRecord, usize, usize)> = Vec::new();
                    for _ in 0..b {
                        let rec = &qa_sst[rng.gen_range(qa_sst.len())];
                        if let Some(lp) = rec.lat_pos {
                            if rec.ids.len().saturating_sub(lp + 1) >= 2 {
                                let t0 = lp + 1;
                                let rk = cfg.model.latent_steps.min(rec.ids.len() - 1 - t0);
                                if rk > 0 {
                                    rollout_rows.push((rec, t0, rk));
                                    continue;
                                }
                            }
                        }
                        parallel_rows.push(rec);
                    }
                    if !parallel_rows.is_empty() {
                        let sub_w = sst_w * (parallel_rows.len() as f32 / b as f32);
                        let (padded, t_max, vlens) = pad_u16_rows(&parallel_rows);
                        last_probe =
                            Some((padded.clone(), parallel_rows.len(), t_max, vlens.clone()));
                        phase2_parallel_sst_cuda(
                            cfg,
                            &mut online,
                            &mut target,
                            &mut gpu,
                            &padded,
                            parallel_rows.len(),
                            t_max,
                            &vlens,
                            sub_w * scaled_gs,
                            &mut rng,
                            None,
                            prefill_ckpt,
                            true,
                        )?;
                    }
                    if !rollout_rows.is_empty() {
                        let sub_w = sst_w * (rollout_rows.len() as f32 / b as f32);
                        let recs: Vec<&QaSstRecord> =
                            rollout_rows.iter().map(|&(r, _, _)| r).collect();
                        let t0s: Vec<usize> = rollout_rows.iter().map(|&(_, t0, _)| t0).collect();
                        let rks: Vec<usize> = rollout_rows.iter().map(|&(_, _, rk)| rk).collect();
                        let (padded, t_max, vlens) = pad_u16_rows(&recs);
                        last_probe = Some((padded.clone(), recs.len(), t_max, vlens.clone()));
                        phase2_rollout_sst_cuda(
                            cfg,
                            &mut online,
                            &mut target,
                            &mut gpu,
                            &padded,
                            recs.len(),
                            t_max,
                            &vlens,
                            &t0s,
                            &rks,
                            sub_w * scaled_gs,
                            &mut rng,
                            None,
                            prefill_ckpt,
                            true,
                        )?;
                    }
                }
                if replay_w > 0.0 {
                    let b = cfg.train.batch_size;
                    let seq_len = cfg.model.ctx_len;
                    let input_ids = shard_cursor.next_batch(&train_ds, b)?;
                    if seq_len >= 4 {
                        let valid_lens = vec![seq_len; b];
                        let sched = &cfg.train.rollout_k_schedule;
                        let r_horizon = if step % 2 == 0 {
                            sched[0]
                        } else {
                            sched[sched.len() - 1]
                        };
                        let rollout_steps = r_horizon.min(seq_len - 2);
                        let max_t0 = seq_len - 1 - rollout_steps;
                        let min_t0 = 1usize.max(max_t0.min(seq_len / 4));
                        let t0 = if max_t0 > min_t0 {
                            min_t0 + rng.gen_range(max_t0 - min_t0 + 1)
                        } else {
                            max_t0
                        };
                        let t0s = vec![t0; b];
                        let rks = vec![rollout_steps; b];
                        last_probe = Some((input_ids.clone(), b, seq_len, valid_lens.clone()));
                        phase2_rollout_sst_cuda(
                            cfg,
                            &mut online,
                            &mut target,
                            &mut gpu,
                            &input_ids,
                            b,
                            seq_len,
                            &valid_lens,
                            &t0s,
                            &rks,
                            replay_w * scaled_gs,
                            &mut rng,
                            None,
                            prefill_ckpt,
                            true,
                        )?;
                    }
                }

                if align_w > 0.0 && !qa_align.is_empty() {
                    let b = cfg.train.batch_size;
                    let chosen: Vec<&QaAlignRecord> = (0..b)
                        .map(|_| &qa_align[rng.gen_range(qa_align.len())])
                        .collect();
                    let p_max = chosen.iter().map(|r| r.p_ids.len()).max().unwrap_or(0);
                    let a_max = chosen.iter().map(|r| r.a_ids.len()).max().unwrap_or(0);
                    let mut p_padded = vec![0u32; b * p_max];
                    let mut p_lens = Vec::with_capacity(b);
                    let mut a_padded = vec![0u32; b * a_max];
                    let mut a_lens = Vec::with_capacity(b);
                    for (bi, rec) in chosen.iter().enumerate() {
                        p_lens.push(rec.p_ids.len());
                        for (ti, &tok) in rec.p_ids.iter().enumerate() {
                            p_padded[bi * p_max + ti] = tok as u32;
                        }
                        a_lens.push(rec.a_ids.len());
                        for (ti, &tok) in rec.a_ids.iter().enumerate() {
                            a_padded[bi * a_max + ti] = tok as u32;
                        }
                    }
                    phase2_answer_align_cuda(
                        cfg,
                        &mut online,
                        &mut target,
                        &mut gpu,
                        &p_padded,
                        b,
                        p_max,
                        &p_lens,
                        &a_padded,
                        a_max,
                        &a_lens,
                        align_w * scaled_gs,
                        &mut rng,
                        None,
                        prefill_ckpt,
                        true,
                    )?;
                }
            }
        }

        // Clip & step optimizer + sync BF16/FP16 shadows (0 D2H sync on BF16).
        let stepped = {
            let mut params_mut = online.params_mut();
            opt.step_all_scaled(
                &mut gpu,
                &mut params_mut,
                lr_mult,
                cfg.train.lr as f32,
                cfg.train.grad_clip as f32,
                cur_scale,
                scaler.is_enabled(),
            )?
        };

        // EMA update backbone (skip if FP16 DynamicGradScaler detected non-finite grads).
        let ema_m = cosine_ema_momentum(
            step,
            total_steps,
            cfg.train.ema_m_start as f32,
            cfg.train.ema_m_end as f32,
        );
        if stepped {
            ema_update_backbone_cuda(&gpu, &online, &mut target, ema_m)?;
        }
        if scaler.is_enabled() {
            let m_host = gpu.metrics.read_host()?;
            gpu.metrics.zero_async()?;
            if stepped {
                let inv_s = 1.0 / (cur_scale as f64);
                pref_acc += (m_host[MetricSlot::PrefixLoss as usize] as f64) * inv_s;
                roll_acc += (m_host[MetricSlot::RolloutLoss as usize] as f64) * inv_s;
                reg_acc += (m_host[MetricSlot::RegLoss as usize] as f64) * inv_s;
                align_acc += (m_host[MetricSlot::AlignLoss as usize] as f64) * inv_s;
                infonce_acc += (m_host[MetricSlot::InfoNceLoss as usize] as f64) * inv_s;
                // Step-QA slots are accumulated unscaled (independent of grad_scale / cur_scale).
                step_jepa_acc += m_host[MetricSlot::StepJepaLoss as usize] as f64;
                inv_acc += m_host[MetricSlot::InvLoss as usize] as f64;
                halt_acc += m_host[MetricSlot::HaltLoss as usize] as f64;
                step_qa_cnt_acc += m_host[MetricSlot::StepQaCount as usize] as f64;
                steps_since_flush += 1;
            }
            scaler.update(stepped);
            if scaler.consecutive_skips() >= FP16_MAX_CONSECUTIVE_SKIPS {
                return Err(AppError::Cuda(format!(
                    "[phase2] FP16 DynamicGradScaler hit {} consecutive overflow skips at step {step}/{total_steps} (fp16_scale={:.0}); aborting to prevent wasted compute — lower train.lr or train.muon_theta_peak",
                    scaler.consecutive_skips(),
                    scaler.scale()
                )));
            }
        } else {
            steps_since_flush += 1;
        }

        let save_now = timer.should_save(step, total_steps);
        let log_now = should_log_step(step, total_steps, args.log_every);
        if save_now || log_now {
            let denom = steps_since_flush.max(1) as f64;
            let (pref_l, roll_l, reg_l, align_l, infonce_l, sj_sum, inv_sum, halt_sum, sqa_cnt) =
                if scaler.is_enabled() {
                    let vals = (
                        pref_acc / denom,
                        roll_acc / denom,
                        reg_acc / denom,
                        align_acc / denom,
                        infonce_acc / denom,
                        step_jepa_acc,
                        inv_acc,
                        halt_acc,
                        step_qa_cnt_acc,
                    );
                    pref_acc = 0.0;
                    roll_acc = 0.0;
                    reg_acc = 0.0;
                    align_acc = 0.0;
                    infonce_acc = 0.0;
                    step_jepa_acc = 0.0;
                    inv_acc = 0.0;
                    halt_acc = 0.0;
                    step_qa_cnt_acc = 0.0;
                    vals
                } else {
                    // ONLY D2H metric readback point: log or checkpoint interval.
                    let m_host = gpu.metrics.read_host()?;
                    gpu.metrics.zero_async()?;
                    (
                        (m_host[MetricSlot::PrefixLoss as usize] as f64) / denom,
                        (m_host[MetricSlot::RolloutLoss as usize] as f64) / denom,
                        (m_host[MetricSlot::RegLoss as usize] as f64) / denom,
                        (m_host[MetricSlot::AlignLoss as usize] as f64) / denom,
                        (m_host[MetricSlot::InfoNceLoss as usize] as f64) / denom,
                        m_host[MetricSlot::StepJepaLoss as usize] as f64,
                        m_host[MetricSlot::InvLoss as usize] as f64,
                        m_host[MetricSlot::HaltLoss as usize] as f64,
                        m_host[MetricSlot::StepQaCount as usize] as f64,
                    )
                };
            let had_valid_steps = steps_since_flush > 0;
            steps_since_flush = 0;
            let (step_jepa_l, inv_l, halt_l) = if sqa_cnt > 0.0 {
                (sj_sum / sqa_cnt, inv_sum / sqa_cnt, halt_sum / sqa_cnt)
            } else {
                (0.0, 0.0, 0.0)
            };
            let step_qa_contrib = if cfg.train.step_qa_frac > 0.0 {
                (sj_sum + inv_sum + halt_sum) * (grad_scale as f64) / denom
            } else {
                0.0
            };
            let avg_loss = pref_l + roll_l + reg_l + align_l + infonce_l + step_qa_contrib;

            if log_now {
                let sqa_suffix = if cfg.train.step_qa_frac > 0.0 {
                    format!(" step_jepa={step_jepa_l:.5} inv={inv_l:.5} halt={halt_l:.5}")
                } else {
                    String::new()
                };
                if scaler.is_enabled() {
                    println!(
                        "[phase2/{phase_tag}] step {step}/{total_steps} loss={avg_loss:.5}{sqa_suffix} lr={cur_lr:.6e} fp16_scale={:.0} skip={}",
                        scaler.scale(),
                        scaler.skipped_steps()
                    );
                } else {
                    println!(
                        "[phase2/{phase_tag}] step {step}/{total_steps} loss={avg_loss:.5}{sqa_suffix} lr={cur_lr:.6e}"
                    );
                }
            }
            if save_now {
                online.sync_to_cpu(&mut online_cpu)?;
                target.sync_to_cpu(&mut target_cpu)?;
                let opt_cpu = opt.download_to_cpu_state()?;

                let is_best = had_valid_steps && avg_loss.is_finite() && avg_loss < best_loss;
                if is_best {
                    best_loss = avg_loss;
                }
                let mut state_map = BTreeMap::new();
                insert_str(&mut state_map, "phase", phase_tag);
                insert_usize(&mut state_map, "step", step);
                insert_usize(&mut state_map, "ema_step", step);
                insert_f64(&mut state_map, "ema_momentum", ema_m as f64);
                insert_f64(&mut state_map, "best_val_loss", best_loss);
                insert_f64(&mut state_map, "train_loss", avg_loss);
                insert_f64(&mut state_map, "prefix_loss", pref_l);
                insert_f64(&mut state_map, "rollout_loss", roll_l);
                insert_f64(&mut state_map, "reg_loss", reg_l);
                if align_l > 0.0 || infonce_l > 0.0 {
                    insert_f64(&mut state_map, "chunk_loss", align_l);
                    insert_f64(&mut state_map, "infonce_loss", infonce_l);
                }
                if cfg.train.step_qa_frac > 0.0 {
                    insert_f64(&mut state_map, "step_jepa_loss", step_jepa_l);
                    insert_f64(&mut state_map, "inv_loss", inv_l);
                    insert_f64(&mut state_map, "halt_loss", halt_l);
                }
                insert_f64(&mut state_map, "lr", cur_lr);
                insert_f64(&mut state_map, "lr_mult", lr_mult as f64);

                if let Some((ref p_ids, pb, pt_max, ref p_vlens)) = last_probe {
                    if let Some((cm, drift_opt)) = run_collapse_probe_cuda(
                        &mut online,
                        &mut target,
                        &mut gpu,
                        p_ids,
                        pb,
                        pt_max,
                        p_vlens,
                        cfg.train.cosine_k as f32,
                    )? {
                        insert_f64(&mut state_map, "std_per_dim", cm.std_per_dim as f64);
                        insert_f64(
                            &mut state_map,
                            "avg_pairwise_cos",
                            cm.avg_pairwise_cos as f64,
                        );
                        insert_f64(&mut state_map, "effective_rank", cm.effective_rank as f64);
                        state_map.insert(
                            "collapsed_warning".to_string(),
                            JsonValue::Bool(cm.collapsed_warning),
                        );
                        if let Some(dm) = drift_opt {
                            for &(k, loss) in &dm.loss_by_k {
                                insert_f64(
                                    &mut state_map,
                                    &format!("drift_loss_k{k}"),
                                    loss as f64,
                                );
                            }
                            for &(k, pct) in &dm.rel_drift_pct {
                                insert_f64(
                                    &mut state_map,
                                    &format!("rel_drift_k{k}_pct"),
                                    pct as f64,
                                );
                            }
                            if let Some(&(_, last_pct)) = dm.rel_drift_pct.last() {
                                insert_f64(&mut state_map, "rel_drift_pct", last_pct as f64);
                            }
                        }
                    }
                }

                let state_json = JsonValue::Object(state_map);
                let model_tensors = online_cpu.to_safetensors()?;
                let target_tensors = target_cpu.to_safetensors()?;
                let opt_tensors = opt_cpu.to_safetensors(&param_name_refs)?;
                if is_best {
                    save_checkpoint_atomic(
                        &args.ckpt_dir,
                        "best_val",
                        &model_tensors,
                        Some(&opt_tensors),
                        Some(&target_tensors),
                        &state_json,
                        true,
                    )?;
                }
                save_checkpoint_atomic(
                    &args.ckpt_dir,
                    "latest",
                    &model_tensors,
                    Some(&opt_tensors),
                    Some(&target_tensors),
                    &state_json,
                    true,
                )?;
                append_metrics_jsonl(&args.ckpt_dir, &state_json)?;
                timer.mark_saved();
            }
        }
    }

    online.sync_to_cpu(&mut online_cpu)?;
    let out_path = args.ckpt_dir.join("reasoner_phase2.safetensors");
    write_safetensors_atomic(&out_path, &online_cpu.to_safetensors()?)?;
    finish_weave_profile(&mut gpu, weave_cfg.as_ref())?;
    Ok(out_path)
}

// ---------------------------------------------------------------------------
// Top-level GPU-resident Mono-Talker runner
// ---------------------------------------------------------------------------

pub fn run_mono_cuda(cfg: &ExperimentConfig, args: &MonoArgs) -> Result<PathBuf> {
    cfg.validate()?;
    let ordinal = parse_cuda_ordinal(&args.device, "run_mono_cuda")?;
    let total_steps = args.max_steps.unwrap_or(cfg.train.max_steps);
    if total_steps == 0 {
        return Err(AppError::InvalidInput(format!(
            "Mono-Talker total_steps must be > 0, got {total_steps}"
        )));
    }
    std::fs::create_dir_all(&args.ckpt_dir)?;

    let pairs = load_filtered_mono_pairs(
        &args.mono_probe_path,
        cfg.model.ctx_len,
        cfg.model.latent_steps,
    )?;

    let mut init_rng = ChaCha20Rng::new(cfg.train.seed);
    let mut reasoner_cpu = JEPAReasoner::new_phase2_sst(&cfg.model, &mut init_rng)?;
    let r_state = load_model_safetensors(&args.reasoner_ckpt)?;
    reasoner_cpu.load_safetensors(&r_state)?;

    let mut mono_cpu = MonoTalker::new(&cfg.model, &mut init_rng)?;
    let param_names: Vec<String> = mono_cpu
        .named_shapes()
        .into_iter()
        .map(|(n, _)| n.to_string())
        .collect();
    let param_name_refs: Vec<&str> = param_names.iter().map(String::as_str).collect();
    let shapes_owned: Vec<(String, Vec<usize>)> = mono_cpu
        .named_shapes()
        .into_iter()
        .map(|(n, s)| (n.to_string(), s.to_vec()))
        .collect();
    let shapes_refs: Vec<(&str, &[usize])> = shapes_owned
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();
    let param_lens: Vec<usize> = mono_cpu
        .named_params()
        .into_iter()
        .map(|(_, p)| p.len())
        .collect();
    let group_meta = build_param_group_meta(&shapes_refs, cfg.train.weight_decay, 1.0, 1.0, 1.0);

    let mut start_step = 0usize;
    let mut best_loss = f64::INFINITY;
    let mut loaded_opt = None;
    let muon_hp = MuonHyperparams::from_train_config(&cfg.train);
    let shape_slices: Vec<&[usize]> = shapes_refs.iter().map(|&(_, s)| s).collect();
    if args.resume
        && args
            .ckpt_dir
            .join("latest")
            .join("train_state.json")
            .is_file()
    {
        let ckpt = load_checkpoint(&args.ckpt_dir, "latest")?;
        mono_cpu.load_safetensors(&ckpt.model)?;
        if let Some(ref opt_t) = ckpt.optimizer {
            loaded_opt = Some(HybridOptimizerState::load_from_safetensors(
                opt_t,
                &param_name_refs,
                group_meta.clone(),
                &param_lens,
                &shape_slices,
                cfg.train.optimizer,
                muon_hp,
            )?);
        }
        start_step = parse_state_usize(&ckpt.state, "step", 0);
        best_loss = parse_state_f64(&ckpt.state, "best_val_loss", f64::INFINITY);
    }

    let mut gpu = CudaBackend::new(
        ordinal,
        &cfg.model,
        cfg.train.batch_size,
        GradCheckpointMode::Off,
    )?;
    let weave_cfg = setup_weave_profile(
        &mut gpu,
        args.weave_profile_out.as_deref(),
        args.weave_profile_steps,
    )?;
    let mut reasoner = CudaReasoner::from_cpu(&gpu, &reasoner_cpu, false)?;
    let mut mono = CudaMonoTalker::from_cpu(&gpu, &mono_cpu)?;
    let mut opt = CudaHybridOptimizer::new(
        &gpu.stream,
        &shapes_refs,
        group_meta,
        cfg.train.optimizer,
        muon_hp,
    )?;
    if let Some(ref st) = loaded_opt {
        opt.load_from_cpu_state(st)?;
    }

    let mut rng = ChaCha20Rng::new(
        cfg.train
            .seed
            .wrapping_add(31)
            .wrapping_add(start_step as u64),
    );
    let mut timer = CheckpointTimer::new(
        cfg.train.checkpoint_every_steps,
        cfg.train.checkpoint_every_minutes,
    );
    let m_steps = cfg.model.latent_steps;
    let b = cfg.train.batch_size;
    let grad_accum = cfg.train.grad_accum_steps;
    let grad_scale = 1.0 / (grad_accum as f32);

    gpu.metrics.zero_async()?;
    let mut scaler = DynamicGradScaler::for_precision(gpu.half_precision());
    let mut ce_acc = 0.0f64;
    let mut steps_since_flush = 0usize;

    for step in (start_step + 1)..=total_steps {
        maybe_activate_weave(&mut gpu, weave_cfg.as_ref(), step, total_steps)?;
        let lr_mult =
            cosine_lr_multiplier(step, total_steps, cfg.train.warmup_steps, MONO_MIN_LR_RATIO);
        let cur_lr = cfg.train.lr * (lr_mult as f64);
        let cur_scale = scaler.scale();
        let scaled_gs = grad_scale * cur_scale;

        mono.zero_grad_async()?;
        for _ in 0..grad_accum {
            let chosen: Vec<&(Vec<u32>, Vec<i32>)> =
                (0..b).map(|_| &pairs[rng.gen_range(pairs.len())]).collect();
            let p_max = chosen.iter().map(|p| p.0.len()).max().unwrap_or(1);
            let mut prefix_padded = vec![0u32; b * p_max];
            let mut valid_lens = Vec::with_capacity(b);
            let mut targets = vec![IGNORE_INDEX; b * m_steps];
            for (bi, (p_ids, t_ids)) in chosen.iter().enumerate() {
                valid_lens.push(p_ids.len());
                for (ti, &tok) in p_ids.iter().enumerate() {
                    prefix_padded[bi * p_max + ti] = tok;
                }
                for (ti, &tgt) in t_ids.iter().enumerate() {
                    targets[bi * m_steps + ti] = tgt;
                }
            }
            let rollout_ks = vec![m_steps; b];

            let (r_out, _) = reasoner.prefill_and_rollout_fwd_cached(
                &mut gpu,
                &prefix_padded,
                b,
                p_max,
                &valid_lens,
                &valid_lens,
                &rollout_ks,
                false,
                None,
                false,
                0,
                0,
                false,
            )?;
            let _ = mono.forward_bwd(
                &mut gpu,
                &r_out.p_rollout,
                b,
                m_steps,
                &targets,
                m_steps,
                scaled_gs,
                None,
                true,
            )?;
        }

        let stepped = {
            let mut params_mut = mono.params_mut();
            opt.step_all_scaled(
                &mut gpu,
                &mut params_mut,
                lr_mult,
                cfg.train.lr as f32,
                cfg.train.grad_clip as f32,
                cur_scale,
                scaler.is_enabled(),
            )?
        };
        if scaler.is_enabled() {
            let m_host = gpu.metrics.read_host()?;
            gpu.metrics.zero_async()?;
            if stepped {
                ce_acc += (m_host[MetricSlot::CeLoss as usize] as f64) / (cur_scale as f64);
                steps_since_flush += 1;
            }
            scaler.update(stepped);
            if scaler.consecutive_skips() >= FP16_MAX_CONSECUTIVE_SKIPS {
                return Err(AppError::Cuda(format!(
                    "[mono] FP16 DynamicGradScaler hit {} consecutive overflow skips at step {step}/{total_steps} (fp16_scale={:.0}); aborting to prevent wasted compute — lower train.lr or train.muon_theta_peak",
                    scaler.consecutive_skips(),
                    scaler.scale()
                )));
            }
        } else {
            steps_since_flush += 1;
        }

        let save_now = timer.should_save(step, total_steps);
        let log_now = should_log_step(step, total_steps, args.log_every);
        if save_now || log_now {
            let denom = steps_since_flush.max(1) as f64;
            let avg_loss = if scaler.is_enabled() {
                let l = ce_acc / denom;
                ce_acc = 0.0;
                l
            } else {
                let m_host = gpu.metrics.read_host()?;
                gpu.metrics.zero_async()?;
                (m_host[MetricSlot::CeLoss as usize] as f64) / denom
            };
            let had_valid_steps = steps_since_flush > 0;
            steps_since_flush = 0;

            if log_now {
                if scaler.is_enabled() {
                    println!(
                        "[mono] step {step}/{total_steps} loss={avg_loss:.5} lr={cur_lr:.6e} fp16_scale={:.0} skip={}",
                        scaler.scale(),
                        scaler.skipped_steps()
                    );
                } else {
                    println!("[mono] step {step}/{total_steps} loss={avg_loss:.5} lr={cur_lr:.6e}");
                }
            }
            if save_now {
                mono.sync_to_cpu(&mut mono_cpu)?;
                let opt_cpu = opt.download_to_cpu_state()?;
                let is_best = had_valid_steps && avg_loss.is_finite() && avg_loss < best_loss;
                if is_best {
                    best_loss = avg_loss;
                }
                let mut state_map = BTreeMap::new();
                insert_str(&mut state_map, "phase", "mono_talker");
                insert_usize(&mut state_map, "step", step);
                insert_f64(&mut state_map, "best_val_loss", best_loss);
                insert_f64(&mut state_map, "train_loss", avg_loss);
                insert_f64(&mut state_map, "lr", cur_lr);
                let state_json = JsonValue::Object(state_map);

                let model_tensors = mono_cpu.to_safetensors()?;
                let opt_tensors = opt_cpu.to_safetensors(&param_name_refs)?;
                if is_best {
                    save_checkpoint_atomic(
                        &args.ckpt_dir,
                        "best_val",
                        &model_tensors,
                        Some(&opt_tensors),
                        None,
                        &state_json,
                        true,
                    )?;
                }
                save_checkpoint_atomic(
                    &args.ckpt_dir,
                    "latest",
                    &model_tensors,
                    Some(&opt_tensors),
                    None,
                    &state_json,
                    true,
                )?;
                append_metrics_jsonl(&args.ckpt_dir, &state_json)?;
                timer.mark_saved();
            }
        }
    }

    mono.sync_to_cpu(&mut mono_cpu)?;
    let out_path = args.ckpt_dir.join("mono_talker.safetensors");
    write_safetensors_atomic(&out_path, &mono_cpu.to_safetensors()?)?;
    finish_weave_profile(&mut gpu, weave_cfg.as_ref())?;
    Ok(out_path)
}

// ---------------------------------------------------------------------------
// Top-level GPU-resident Dual-Talker (+ optional LoRA & Latent Anchor) runner
// ---------------------------------------------------------------------------

pub fn run_dual_cuda(cfg: &ExperimentConfig, args: &DualArgs) -> Result<PathBuf> {
    cfg.validate()?;
    let ordinal = parse_cuda_ordinal(&args.device, "run_dual_cuda")?;
    let ckpt_mode = GradCheckpointMode::parse(&args.grad_checkpointing)?;
    if args.eval_every == 0 {
        return Err(AppError::InvalidInput(format!(
            "eval_every must be > 0, got {}",
            args.eval_every
        )));
    }
    if !args.label_smoothing.is_finite() || !(0.0..1.0).contains(&args.label_smoothing) {
        return Err(AppError::InvalidInput(format!(
            "label_smoothing must be in [0, 1), got {}",
            args.label_smoothing
        )));
    }
    if cfg.model.ctx_len < 2 {
        return Err(AppError::Config(format!(
            "Dual-Talker Stage 3a requires model.ctx_len >= 2, got {}",
            cfg.model.ctx_len
        )));
    }

    let qa_train = load_filtered_qa_dual(&args.qa_train_path)?;
    let qa_val = load_filtered_qa_dual(&args.qa_val_path)?;
    if qa_train.is_empty() {
        return Err(AppError::InvalidInput(
            "qa_train must not be empty for Dual-Talker Stage 3b".to_string(),
        ));
    }
    let (s3a_steps, s3b_steps) = resolve_dual_steps(cfg, args.stage3a_steps, args.stage3b_steps);
    let total_steps = s3a_steps
        .checked_add(s3b_steps)
        .ok_or_else(|| AppError::InvalidInput("Dual-Talker total_steps overflow".to_string()))?;
    if total_steps == 0 {
        return Err(AppError::InvalidInput(
            "Dual-Talker total steps must be > 0".to_string(),
        ));
    }

    std::fs::create_dir_all(&args.ckpt_dir)?;
    let shard_paths = discover_train_shards(&args.shards_dir)?;
    let pretrain_ds = MemmapShardDataset::open(&shard_paths, cfg.model.ctx_len, None)?;

    let use_multilayer = cfg.train.use_multilayer_latents;
    let use_lora = cfg.train.reasoner_lora_rank > 0;
    let anchor_weight = if use_lora {
        cfg.train.latent_anchor_weight as f32
    } else {
        0.0
    };
    let m_steps = cfg.model.latent_steps;
    let m_lat = if use_multilayer { 2 * m_steps } else { m_steps };
    let d_model = cfg.model.d_model;

    let mut init_rng = ChaCha20Rng::new(cfg.train.seed);
    let mut dual_cpu = DualTalker::new(&cfg.model, &mut init_rng)?;
    let p1_state = load_model_safetensors(&args.phase1_ckpt)?;
    let _ = dual_cpu.load_warm_start_from_reasoner(&p1_state)?;

    let mut adapted_cpu = JEPAReasoner::new_phase2_sst(&cfg.model, &mut init_rng)?;
    let r_state = load_model_safetensors(&args.reasoner_ckpt)?;
    adapted_cpu.load_safetensors(&r_state)?;

    let ref_cpu = (use_lora && anchor_weight > 0.0).then(|| adapted_cpu.clone());
    let mut lora_cpu = if use_lora {
        Some(LoRAAdapter::inject_top_n(
            &cfg.model,
            cfg.train.reasoner_lora_rank,
            cfg.train.reasoner_lora_alpha as f32,
            cfg.train.reasoner_lora_layers,
            LORA_DROPOUT,
            &mut init_rng,
        )?)
    } else {
        None
    };

    let dual_shapes_owned: Vec<(String, Vec<usize>)> = dual_cpu
        .named_shapes()
        .into_iter()
        .map(|(n, s)| (n.to_string(), s.to_vec()))
        .collect();
    let dual_shapes_refs: Vec<(&str, &[usize])> = dual_shapes_owned
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();
    let mut group_meta = build_param_group_meta_with_base(
        &dual_shapes_refs,
        cfg.train.weight_decay,
        cfg.train.dual_decoder_lr_scale,
        1.0,
        1.0,
        CROSS_LR_SCALE,
    );
    let mut param_names: Vec<String> = dual_shapes_owned.iter().map(|(n, _)| n.clone()).collect();
    let mut param_shapes: Vec<Vec<usize>> =
        dual_shapes_owned.iter().map(|(_, s)| s.clone()).collect();
    let mut param_lens: Vec<usize> = dual_cpu
        .named_params()
        .into_iter()
        .map(|(_, p)| p.len())
        .collect();
    let mut bridge_active: Vec<bool> = dual_shapes_owned
        .iter()
        .map(|(n, _)| is_latent_bridge_param(n))
        .collect();

    if let Some(ref l) = lora_cpu {
        for (name, shape) in l.named_shapes() {
            param_names.push(name.to_string());
            param_shapes.push(shape.to_vec());
            param_lens.push(shape.iter().copied().product());
            group_meta.push(ParamGroupMeta {
                lr_scale: cfg.train.reasoner_lora_lr_scale as f32,
                weight_decay: 0.0,
            });
            bridge_active.push(false);
        }
    }
    let all_active = vec![true; param_names.len()];
    let param_name_refs: Vec<&str> = param_names.iter().map(String::as_str).collect();
    let param_shape_slices: Vec<&[usize]> = param_shapes.iter().map(Vec::as_slice).collect();
    let all_named_shapes: Vec<(&str, &[usize])> = param_name_refs
        .iter()
        .copied()
        .zip(param_shape_slices.iter().copied())
        .collect();
    let muon_hp = MuonHyperparams::from_train_config(&cfg.train);

    let mut start_step = 0usize;
    let mut best_loss = f64::INFINITY;
    let mut best_s3b_val_loss = f64::INFINITY;
    let mut loaded_opt = None;

    if args.resume
        && args
            .ckpt_dir
            .join("latest")
            .join("train_state.json")
            .is_file()
    {
        let ckpt = load_checkpoint(&args.ckpt_dir, "latest")?;
        dual_cpu.load_safetensors(&ckpt.model)?;
        if let (Some(l), Some(extra)) = (&mut lora_cpu, &ckpt.extra) {
            l.load_state_dict(extra)?;
        }
        if let Some(ref opt_t) = ckpt.optimizer {
            loaded_opt = Some(HybridOptimizerState::load_from_safetensors(
                opt_t,
                &param_name_refs,
                group_meta.clone(),
                &param_lens,
                &param_shape_slices,
                cfg.train.optimizer,
                muon_hp,
            )?);
        }
        start_step = parse_state_usize(&ckpt.state, "step", 0);
        best_loss = parse_state_f64(&ckpt.state, "best_val_loss", f64::INFINITY);
        best_s3b_val_loss = parse_state_f64(&ckpt.state, "best_s3b_val_loss", f64::INFINITY);
    }

    let mut gpu = CudaBackend::new(ordinal, &cfg.model, cfg.train.batch_size, ckpt_mode)?;
    let weave_cfg = setup_weave_profile(
        &mut gpu,
        args.weave_profile_out.as_deref(),
        args.weave_profile_steps,
    )?;
    let prefill_ckpt = gpu.checkpoint_decision.prefill_checkpoint;
    let dual_ckpt = estimate_dual_checkpointing(
        ckpt_mode,
        gpu.vram_estimate.free_bytes,
        gpu.vram_estimate.total_bytes,
        &cfg.model,
        cfg.train.batch_size,
        m_lat,
    )?
    .0
    .prefill_checkpoint;
    let mut dual = CudaDualTalker::from_cpu(&gpu, &dual_cpu)?;
    let mut adapted = CudaReasoner::from_cpu(&gpu, &adapted_cpu, false)?;
    let mut ref_reasoner = match ref_cpu {
        Some(ref r) => Some(CudaReasoner::from_cpu(&gpu, r, false)?),
        None => None,
    };
    let mut lora = match lora_cpu {
        Some(ref l) => Some(CudaLoRAAdapter::from_cpu(&gpu, l)?),
        None => None,
    };
    let mut opt = CudaHybridOptimizer::new(
        &gpu.stream,
        &all_named_shapes,
        group_meta,
        cfg.train.optimizer,
        muon_hp,
    )?;
    if let Some(ref st) = loaded_opt {
        opt.load_from_cpu_state(st)?;
    }

    let mut shard_cursor = ShardCursor::new(
        pretrain_ds.len(),
        cfg.train.seed.wrapping_add(start_step as u64),
    )?;
    let mut rng = ChaCha20Rng::new(
        cfg.train
            .seed
            .wrapping_add(47)
            .wrapping_add(start_step as u64),
    );
    let mut timer = CheckpointTimer::new(
        cfg.train.checkpoint_every_steps,
        cfg.train.checkpoint_every_minutes,
    );
    let warmup_freeze_steps =
        resolve_stage3a_freeze_steps(s3a_steps, cfg.train.stage3a_freeze_frac);
    let grad_accum = cfg.train.grad_accum_steps;
    let grad_scale = 1.0 / (grad_accum as f32);
    let b = cfg.train.batch_size;
    let philox_seed = cfg.train.seed;

    gpu.metrics.zero_async()?;
    let mut scaler = DynamicGradScaler::for_precision(gpu.half_precision());
    let mut ce_acc = 0.0f64;
    let mut anc_acc = 0.0f64;
    let mut steps_since_flush = 0usize;

    for step in (start_step + 1)..=total_steps {
        maybe_activate_weave(&mut gpu, weave_cfg.as_ref(), step, total_steps)?;
        let cur_scale = scaler.scale();
        let scaled_gs = grad_scale * cur_scale;
        let is_stage3b = step > s3a_steps;
        let stage_tag = if is_stage3b { "stage3b" } else { "stage3a" };
        let freeze_backbone = !is_stage3b && step <= warmup_freeze_steps;
        let train_lora_this_step = use_lora && !freeze_backbone;

        let lr_mult = if !is_stage3b {
            cosine_lr_multiplier(
                step,
                s3a_steps,
                cfg.train.warmup_steps.min((s3a_steps / 10).max(1)),
                DUAL_MIN_LR_RATIO,
            )
        } else {
            let s3b_step = step - s3a_steps;
            STAGE3B_LR_MULT
                * cosine_lr_multiplier(
                    s3b_step,
                    s3b_steps,
                    50usize.min((s3b_steps / 10).max(1)),
                    DUAL_MIN_LR_RATIO,
                )
        };
        let cur_lr = cfg.train.lr * (lr_mult as f64);

        dual.zero_grad_async()?;
        if let Some(ref l) = lora {
            l.zero_grad_async()?;
        }
        let mut philox_offset = 0u64;

        for micro_idx in 0..grad_accum {
            let (rp_padded, rp_max, rp_lens, ctx_ids, targets, pm_u8, t_q, dropout_p, ls) =
                if !is_stage3b {
                    let seq = shard_cursor.next_batch(&pretrain_ds, b)?;
                    let seq_len = cfg.model.ctx_len;
                    let cont_len = 512usize.min((seq_len / 2).max(1));
                    let split = seq_len.saturating_sub(cont_len).max(1);
                    let t_q = seq_len - split;
                    let mut rp = Vec::with_capacity(b * split);
                    let mut ctx = Vec::with_capacity(b * t_q);
                    let mut tgt = Vec::with_capacity(b * t_q);
                    for bi in 0..b {
                        let row = &seq[bi * seq_len..(bi + 1) * seq_len];
                        rp.extend_from_slice(&row[..split]);
                        ctx.extend_from_slice(&row[split - 1..seq_len - 1]);
                        for &tok in &row[split..seq_len] {
                            tgt.push(tok as i32);
                        }
                    }
                    (
                        rp,
                        split,
                        vec![split; b],
                        ctx,
                        tgt,
                        None,
                        t_q,
                        0.0f32,
                        0.0f32,
                    )
                } else {
                    let chosen: Vec<&QaDualRecord> = (0..b)
                        .map(|_| &qa_train[rng.gen_range(qa_train.len())])
                        .collect();
                    let (rp, rp_max, rp_lens, ctx, tgt, pm, seq_max) = pad_qa_dual_batch(&chosen);
                    let pm_u8: Vec<u8> = pm.into_iter().map(u8::from).collect();
                    (
                        rp,
                        rp_max,
                        rp_lens,
                        ctx,
                        tgt,
                        Some(pm_u8),
                        seq_max,
                        cfg.train.context_dropout_p as f32,
                        args.label_smoothing,
                    )
                };

            let rollout_ks = vec![m_steps; b];

            // IMPORTANT: run frozen `ref_reasoner` BEFORE `adapted` so `gpu.kv_arena`
            // holds `adapted`'s untouched K/V cache when `adapted.prefill_and_rollout_bwd` runs!
            let z_ref_f32 = if train_lora_this_step && anchor_weight > 0.0 {
                if let Some(ref mut ref_r) = ref_reasoner {
                    let (z_ref_out, _) = ref_r.prefill_and_rollout_fwd_cached(
                        &mut gpu,
                        &rp_padded,
                        b,
                        rp_max,
                        &rp_lens,
                        &rp_lens,
                        &rollout_ks,
                        use_multilayer,
                        None,
                        false,
                        0,
                        0,
                        false,
                    )?;
                    let ref_bf16 = if use_multilayer {
                        let zm = z_ref_out.z_mid_rollout.as_ref().ok_or_else(|| {
                            AppError::InvalidInput(
                                "missing z_mid_rollout on ref_reasoner".to_string(),
                            )
                        })?;
                        let packed =
                            DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), b * m_lat * d_model)?;
                        // SAFETY: Packs `[z_mid, p_rollout]` -> `[B, 2*M, D]` BF16.
                        unsafe {
                            gpu.launch_pack_multilayer_bf16(
                                zm.ptr(),
                                z_ref_out.p_rollout.ptr(),
                                b,
                                m_steps,
                                d_model,
                                packed.ptr(),
                            )?;
                        }
                        packed
                    } else {
                        z_ref_out.p_rollout
                    };
                    Some(bf16_to_new_f32(&gpu, &ref_bf16)?)
                } else {
                    None
                }
            } else {
                None
            };

            let (r_out, r_cache) = adapted.prefill_and_rollout_fwd_cached(
                &mut gpu,
                &rp_padded,
                b,
                rp_max,
                &rp_lens,
                &rp_lens,
                &rollout_ks,
                use_multilayer,
                train_lora_this_step.then_some(lora.as_ref()).flatten(),
                train_lora_this_step,
                philox_seed,
                (step as u64)
                    .wrapping_mul(1024)
                    .wrapping_add(micro_idx as u64),
                prefill_ckpt && train_lora_this_step,
            )?;

            let latents_bf16 = if use_multilayer {
                let zm = r_out.z_mid_rollout.as_ref().ok_or_else(|| {
                    AppError::InvalidInput(
                        "missing z_mid_rollout for multilayer latents".to_string(),
                    )
                })?;
                let packed = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), b * m_lat * d_model)?;
                // SAFETY: Packs `[z_mid, p_rollout]` -> `[B, 2*M, D]` BF16.
                unsafe {
                    gpu.launch_pack_multilayer_bf16(
                        zm.ptr(),
                        r_out.p_rollout.ptr(),
                        b,
                        m_steps,
                        d_model,
                        packed.ptr(),
                    )?;
                }
                packed
            } else {
                r_out.p_rollout
            };

            let mut d_latents_f32 = if train_lora_this_step {
                Some(DeviceBuf::<f32>::alloc_zeroed(
                    Rc::clone(&gpu.stream),
                    b * m_lat * d_model,
                )?)
            } else {
                None
            };
            let _ = dual.forward_bwd(
                &mut gpu,
                &ctx_ids,
                b,
                t_q,
                &latents_bf16,
                m_lat,
                &targets,
                pm_u8.as_deref(),
                dropout_p,
                ls,
                true,
                philox_seed,
                step as u64,
                &mut philox_offset,
                scaled_gs,
                d_latents_f32.as_mut(),
                true,
                dual_ckpt,
            )?;

            if train_lora_this_step {
                let d_lat = d_latents_f32.as_ref().ok_or_else(|| {
                    AppError::InvalidInput("missing d_latents_f32 for LoRA backward".to_string())
                })?;
                if let Some(ref z_ref) = z_ref_f32 {
                    let lat_f32 = bf16_to_new_f32(&gpu, &latents_bf16)?;
                    let d_anc = DeviceBuf::<f32>::alloc_zeroed(
                        Rc::clone(&gpu.stream),
                        b * m_lat * d_model,
                    )?;
                    // SAFETY: Latent anchor loss `anchor_weight * scaled_gs * mean(1 - cos)`.
                    unsafe {
                        gpu.launch_latent_anchor_fwd_bwd(
                            lat_f32.ptr(),
                            z_ref.ptr(),
                            b * m_lat,
                            d_model,
                            anchor_weight * scaled_gs,
                            COSINE_EPS,
                            d_anc.ptr(),
                            None,
                            Some(&gpu.metrics),
                            Some(MetricSlot::AnchorLoss),
                        )?;
                        gpu.launch_add_scaled_f32(
                            d_lat.ptr(),
                            d_anc.ptr(),
                            1.0,
                            b * m_lat * d_model,
                        )?;
                    }
                }

                if use_multilayer {
                    let d_mid =
                        DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), b * m_steps * d_model)?;
                    let d_p =
                        DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), b * m_steps * d_model)?;
                    // SAFETY: Unpacks FP32 `[B, 2*M, D]` -> `(d_z_mid, d_p_rollout)`.
                    unsafe {
                        gpu.launch_unpack_multilayer_grad(
                            d_lat.ptr(),
                            b,
                            m_steps,
                            d_model,
                            d_mid.ptr(),
                            d_p.ptr(),
                        )?;
                    }
                    adapted.prefill_and_rollout_bwd(
                        &mut gpu,
                        &r_cache,
                        None,
                        None,
                        None,
                        Some(&d_p),
                        Some(&d_mid),
                        lora.as_mut(),
                    )?;
                } else {
                    adapted.prefill_and_rollout_bwd(
                        &mut gpu,
                        &r_cache,
                        None,
                        None,
                        None,
                        Some(d_lat),
                        None,
                        lora.as_mut(),
                    )?;
                }
            }
        }

        // Clip and step active parameters only (bridge params during Stage 3a warmup freeze).
        let stepped = {
            let mut d_params = dual.params_mut();
            let mut l_params = lora.as_mut().map(CudaLoRAAdapter::params_mut);
            let total_n = d_params.len() + l_params.as_ref().map_or(0, Vec::len);
            let mut params_mut: Vec<&mut CudaParam> = Vec::with_capacity(total_n);
            for p in d_params.drain(..) {
                params_mut.push(p);
            }
            if let Some(ref mut lp) = l_params {
                for p in lp.drain(..) {
                    params_mut.push(p);
                }
            }
            let active = if freeze_backbone {
                &bridge_active[..]
            } else {
                &all_active[..]
            };
            opt.step_masked_scaled(
                &mut gpu,
                &mut params_mut,
                active,
                lr_mult,
                cfg.train.lr as f32,
                cfg.train.grad_clip as f32,
                cur_scale,
                scaler.is_enabled(),
            )?
        };
        if scaler.is_enabled() {
            let m_host = gpu.metrics.read_host()?;
            gpu.metrics.zero_async()?;
            if stepped {
                let inv_s = 1.0 / (cur_scale as f64);
                ce_acc += (m_host[MetricSlot::CeLoss as usize] as f64) * inv_s;
                anc_acc += (m_host[MetricSlot::AnchorLoss as usize] as f64) * inv_s;
                steps_since_flush += 1;
            }
            scaler.update(stepped);
            if scaler.consecutive_skips() >= FP16_MAX_CONSECUTIVE_SKIPS {
                return Err(AppError::Cuda(format!(
                    "[dual] FP16 DynamicGradScaler hit {} consecutive overflow skips at step {step}/{total_steps} (fp16_scale={:.0}); aborting to prevent wasted compute — lower train.lr or train.muon_theta_peak",
                    scaler.consecutive_skips(),
                    scaler.scale()
                )));
            }
        } else {
            steps_since_flush += 1;
        }

        let should_save = timer.should_save(step, total_steps);
        let should_eval_s3b = is_stage3b
            && !qa_val.is_empty()
            && (should_save || step == total_steps || (step - s3a_steps) % args.eval_every == 0);
        let log_now = should_log_step(step, total_steps, args.log_every);

        if should_save || should_eval_s3b || log_now {
            let denom = steps_since_flush.max(1) as f64;
            let (ce_l, anc_l) = if scaler.is_enabled() {
                let vals = (ce_acc / denom, anc_acc / denom);
                ce_acc = 0.0;
                anc_acc = 0.0;
                vals
            } else {
                let m_host = gpu.metrics.read_host()?;
                gpu.metrics.zero_async()?;
                (
                    (m_host[MetricSlot::CeLoss as usize] as f64) / denom,
                    (m_host[MetricSlot::AnchorLoss as usize] as f64) / denom,
                )
            };
            let had_valid_steps = steps_since_flush > 0;
            steps_since_flush = 0;
            let avg_loss = ce_l + anc_l;

            if log_now {
                if scaler.is_enabled() {
                    println!(
                        "[dual/{stage_tag}] step {step}/{total_steps} loss={avg_loss:.5} lr={cur_lr:.6e} fp16_scale={:.0} skip={}",
                        scaler.scale(),
                        scaler.skipped_steps()
                    );
                } else {
                    println!(
                        "[dual/{stage_tag}] step {step}/{total_steps} loss={avg_loss:.5} lr={cur_lr:.6e}"
                    );
                }
            }

            if should_save || should_eval_s3b {
                dual.sync_to_cpu(&mut dual_cpu)?;
                if let (Some(l_gpu), Some(l_cpu)) = (&lora, &mut lora_cpu) {
                    l_gpu.sync_to_cpu(l_cpu)?;
                }
                let opt_cpu = opt.download_to_cpu_state()?;
                let extra_tensors = match lora_cpu {
                    Some(ref l) => Some(l.extract_state_dict()?),
                    None => None,
                };

                let mut state_map = BTreeMap::new();
                insert_str(&mut state_map, "phase", stage_tag);
                insert_usize(&mut state_map, "step", step);
                insert_f64(&mut state_map, "train_loss", avg_loss);
                insert_f64(&mut state_map, "lr", cur_lr);
                if use_lora {
                    insert_f64(&mut state_map, "anchor_loss", anc_l);
                }

                let is_best = if should_eval_s3b {
                    let val_loss = evaluate_dual_qa_val_loss_cuda(
                        &mut dual,
                        &mut adapted,
                        lora.as_ref(),
                        &qa_val,
                        cfg,
                        &mut gpu,
                        use_multilayer,
                    )?;
                    let better = val_loss < best_s3b_val_loss;
                    best_s3b_val_loss = best_s3b_val_loss.min(val_loss);
                    best_loss = best_loss.min(val_loss);
                    insert_f64(&mut state_map, "val_loss", val_loss);
                    insert_f64(&mut state_map, "best_s3b_val_loss", best_s3b_val_loss);
                    insert_f64(&mut state_map, "best_val_loss", best_loss);
                    better
                } else if !qa_val.is_empty() {
                    insert_f64(&mut state_map, "best_s3b_val_loss", best_s3b_val_loss);
                    insert_f64(&mut state_map, "best_val_loss", best_loss);
                    false
                } else {
                    let better = had_valid_steps && avg_loss.is_finite() && avg_loss < best_loss;
                    if better {
                        best_loss = avg_loss;
                    }
                    insert_f64(&mut state_map, "best_val_loss", best_loss);
                    better
                };

                let state_json = JsonValue::Object(state_map);
                let model_tensors = dual_cpu.to_safetensors()?;
                let opt_tensors = opt_cpu.to_safetensors(&param_name_refs)?;
                if is_best {
                    save_checkpoint_atomic(
                        &args.ckpt_dir,
                        "best_val",
                        &model_tensors,
                        Some(&opt_tensors),
                        extra_tensors.as_ref(),
                        &state_json,
                        true,
                    )?;
                }
                save_checkpoint_atomic(
                    &args.ckpt_dir,
                    "latest",
                    &model_tensors,
                    Some(&opt_tensors),
                    extra_tensors.as_ref(),
                    &state_json,
                    true,
                )?;
                append_metrics_jsonl(&args.ckpt_dir, &state_json)?;
                timer.mark_saved();
            }
        }
    }

    let out_path = args.ckpt_dir.join("dual_talker.safetensors");
    let best_src = args.ckpt_dir.join("best_val").join("model.safetensors");
    let best_extra_src = args
        .ckpt_dir
        .join("best_val")
        .join("extra_tensors.safetensors");

    if let (Some(l_gpu), Some(l_cpu)) = (&lora, &mut lora_cpu) {
        if !qa_val.is_empty() && best_s3b_val_loss.is_finite() && best_extra_src.is_file() {
            let best_extra = load_model_safetensors(&best_extra_src)?;
            l_cpu.load_state_dict(&best_extra)?;
        } else {
            l_gpu.sync_to_cpu(l_cpu)?;
        }
        l_cpu.merge_into_reasoner(&mut adapted_cpu)?;
        write_safetensors_atomic(
            &args.ckpt_dir.join("reasoner_adapted.safetensors"),
            &adapted_cpu.to_safetensors()?,
        )?;
    }

    if !qa_val.is_empty() && best_s3b_val_loss.is_finite() && best_src.is_file() {
        copy_file_atomic(&best_src, &out_path)?;
    } else {
        dual.sync_to_cpu(&mut dual_cpu)?;
        write_safetensors_atomic(&out_path, &dual_cpu.to_safetensors()?)?;
    }
    finish_weave_profile(&mut gpu, weave_cfg.as_ref())?;
    Ok(out_path)
}
