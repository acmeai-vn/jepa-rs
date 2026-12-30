use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::backend::{Backend, DeviceSpec, Tensor};
use crate::config::{ExperimentConfig, RegMode};
use crate::error::{AppError, Result};
use crate::io::checkpoint::{
    append_metrics_jsonl, load_checkpoint, load_model_safetensors, load_warm_resume_weights,
    save_checkpoint_atomic,
};
use crate::io::json::JsonValue;
use crate::io::memmap::{MemmapShardDataset, discover_train_shards};
use crate::io::qa_pack::{QaAlignRecord, QaSstRecord, load_qa_align, load_qa_sst};
use crate::io::safetensors::write_safetensors_atomic;
use crate::losses::infonce::{adaptive_avg_pool1d_varlen_fwd, infonce_fwd_bwd};
use crate::losses::polarreg::{polarreg_dir_fwd_bwd, polarreg_radial_fwd_bwd};
use crate::losses::sigreg::sigreg_fwd_bwd;
use crate::losses::sst::cosine_sst_fwd_bwd;
use crate::losses::vicreg::vicreg_unif_fwd_bwd;
use crate::losses::weak_sigreg::weak_sigreg_fwd_bwd;
use crate::model::JEPAReasoner;
use crate::optim::ema::ema_update_backbone;
use crate::optim::muon::{HybridOptimizerState, MuonHyperparams};
use crate::optim::schedule::{
    cosine_ema_momentum, cosine_lr_multiplier, warm_resume_lr_multiplier,
};
use crate::rng::ChaCha20Rng;
use crate::train::collapse::{
    CollapseMetrics, RolloutDriftMetrics, compute_collapse_metrics,
    compute_rollout_drift_from_tensors,
};
use crate::train::{
    CheckpointTimer, ShardCursor, build_param_group_meta, insert_f64, insert_str, insert_usize,
    parse_state_f64, parse_state_usize, should_log_step, validate_ema_key_sets,
};

pub(crate) const SIGREG_NUM_KNOTS: usize = 17;
pub(crate) const SIGREG_T_MAX: f32 = 3.0;
pub(crate) const INFONCE_TEMP: f32 = 0.07;
pub(crate) const INFONCE_WEIGHT: f32 = 0.25;
pub(crate) const MIN_LR_RATIO: f32 = 0.1;

#[derive(Debug, Clone)]
pub struct Phase2Args {
    pub shards_dir: PathBuf,
    pub qa_sst_path: Option<PathBuf>,
    pub qa_align_path: Option<PathBuf>,
    pub phase1_ckpt: PathBuf,
    pub ckpt_dir: PathBuf,
    pub device: String,
    pub grad_checkpointing: String,
    pub log_every: usize,
    pub resume: bool,
    pub warm_resume_weights: Option<PathBuf>,
    pub rewarmup_steps: usize,
    pub max_steps: Option<usize>,
    pub phase2a_steps: Option<usize>,
    pub phase2b_steps: Option<usize>,
    pub weave_profile_out: Option<PathBuf>,
    pub weave_profile_steps: usize,
}

#[derive(Default)]
struct StepMetrics {
    sst_loss: f64,
    prefix_loss: f64,
    rollout_loss: f64,
    endpoint_loss: f64,
    cos_sim: f64,
    vicreg_loss: f64,
    sigreg_loss: f64,
    chunk_loss: f64,
    infonce_loss: f64,
    ans_cos_sim: f64,
    has_sst: bool,
    has_align: bool,
}

pub(crate) fn resolve_phase2_steps(
    cfg: &ExperimentConfig,
    has_qa_rows: bool,
    max_steps_override: Option<usize>,
    phase2a_steps: Option<usize>,
    phase2b_steps: Option<usize>,
) -> (usize, usize) {
    if let (Some(p2a), Some(p2b)) = (phase2a_steps, phase2b_steps) {
        return (p2a, p2b);
    }
    let total = max_steps_override.unwrap_or(cfg.train.max_steps);
    let p2b = match phase2b_steps {
        Some(v) => v,
        None => {
            if has_qa_rows && cfg.train.qa_align_frac > 0.0 {
                ((total as f64) * cfg.train.qa_align_frac).round().max(1.0) as usize
            } else {
                0
            }
        }
    };
    let p2a = match phase2a_steps {
        Some(v) => v,
        None => total.saturating_sub(p2b).max(1),
    };
    (p2a, p2b)
}

pub(crate) fn load_filtered_qa_sst(
    path: Option<&Path>,
    ctx_len: usize,
) -> Result<Vec<QaSstRecord>> {
    let Some(p) = path else {
        return Ok(Vec::new());
    };
    let raw = load_qa_sst(p)?;
    let mut out = Vec::with_capacity(raw.len());
    for mut rec in raw {
        if rec.ids.len() > ctx_len {
            rec.ids.truncate(ctx_len);
            if rec.lat_pos.is_some_and(|lp| lp >= ctx_len) {
                rec.lat_pos = None;
            }
        }
        if rec.ids.len() >= 2 {
            out.push(rec);
        }
    }
    Ok(out)
}

pub(crate) fn load_filtered_qa_align(
    path: Option<&Path>,
    ctx_len: usize,
) -> Result<Vec<QaAlignRecord>> {
    let Some(p) = path else {
        return Ok(Vec::new());
    };
    let raw = load_qa_align(p)?;
    let mut out = Vec::with_capacity(raw.len());
    for mut rec in raw {
        if rec.p_ids.len() > ctx_len {
            rec.p_ids.truncate(ctx_len);
        }
        if rec.a_ids.len() > ctx_len {
            rec.a_ids.truncate(ctx_len);
        }
        if !rec.p_ids.is_empty() && !rec.a_ids.is_empty() {
            out.push(rec);
        }
    }
    Ok(out)
}

pub(crate) fn sample_sigreg_dirs(dim: usize, num_slices: usize, rng: &mut ChaCha20Rng) -> Vec<f32> {
    let n = dim * num_slices;
    let mut dirs = Vec::with_capacity(n);
    for _ in 0..n {
        dirs.push(rng.next_normal_f32());
    }
    dirs
}

fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    if scale == 0.0 {
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s * scale;
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SstStepMetrics {
    pub total: f64,
    pub sst: f64,
    pub prefix: f64,
    pub rollout: f64,
    pub endpoint: f64,
    pub cos_sim: f64,
    pub vicreg: f64,
    pub sigreg: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct AlignStepMetrics {
    pub total: f64,
    pub chunk: f64,
    pub infonce: f64,
    pub ans_cos_sim: f64,
    pub vicreg: f64,
    pub sigreg: f64,
}

/// Run parallel SST returning `SstStepMetrics`.
#[allow(clippy::too_many_arguments)]
fn backward_parallel_sst_full<B: Backend>(
    cfg: &ExperimentConfig,
    online: &mut JEPAReasoner,
    target: &JEPAReasoner,
    backend: &B,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
) -> Result<SstStepMetrics> {
    parallel_sst_step_with_dirs(
        cfg, online, target, backend, padded_ids, batch_size, t_max, valid_lens, loss_scale, rng,
        None, None,
    )
}

/// Shared parallel SST step allowing optional fixed SIGReg directions and output capture (parity tests).
#[allow(clippy::too_many_arguments)]
pub fn parallel_sst_step_with_dirs<B: Backend>(
    cfg: &ExperimentConfig,
    online: &mut JEPAReasoner,
    target: &JEPAReasoner,
    backend: &B,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], &[f32], usize, f32)>,
    capture: Option<&mut (Vec<f32>, Vec<f32>)>,
) -> Result<SstStepMetrics> {
    let d_model = cfg.model.d_model;
    let rows = batch_size * t_max;
    let (z_target, _) = target.forward_encode_latents_with_cache(
        backend,
        padded_ids,
        batch_size,
        t_max,
        Some(valid_lens),
        None,
        false,
        None,
    )?;
    let (z_enc_online, enc_cache) = online.forward_encode_latents_with_cache(
        backend,
        padded_ids,
        batch_size,
        t_max,
        Some(valid_lens),
        None,
        true,
        None,
    )?;
    let (pred_online, pred_cache) =
        online.predict_next_latent_with_cache(backend, &z_enc_online, rows, None, true, None)?;
    if let Some(slot) = capture {
        *slot = (z_enc_online.clone(), pred_online.clone());
    }

    let mut tgt_shifted = vec![0.0f32; rows * d_model];
    let mut valid_mask = vec![false; rows];
    for (bi, &vlen) in valid_lens.iter().enumerate() {
        let valid_preds = vlen.saturating_sub(1);
        for ti in 0..valid_preds {
            let src = (bi * t_max + ti + 1) * d_model;
            let dst = (bi * t_max + ti) * d_model;
            tgt_shifted[dst..dst + d_model].copy_from_slice(&z_target[src..src + d_model]);
            valid_mask[bi * t_max + ti] = true;
        }
    }

    let pred_t = Tensor::from_vec(vec![rows, d_model], pred_online.clone())?;
    let tgt_t = Tensor::from_vec(vec![rows, d_model], tgt_shifted)?;
    let (sst_loss, cos_sim, d_pred_sst) = cosine_sst_fwd_bwd(
        &pred_t,
        &tgt_t,
        Some(&valid_mask),
        cfg.train.cosine_k as f32,
    );

    let mut d_pred_total = vec![0.0f32; rows * d_model];
    let mut d_enc_total = vec![0.0f32; rows * d_model];
    add_scaled(&mut d_pred_total, &d_pred_sst.data, loss_scale);

    let mut vicreg_loss = 0.0f32;
    if cfg.train.use_vicreg_reg {
        let lv = cfg.train.lambda_var as f32;
        let lc = cfg.train.lambda_cov as f32;
        let lu = cfg.train.lambda_unif as f32;
        let (ve, d_ve) =
            vicreg_unif_fwd_bwd(&z_enc_online, rows, d_model, Some(&valid_mask), lv, lc, lu);
        let (vp, d_vp) =
            vicreg_unif_fwd_bwd(&pred_online, rows, d_model, Some(&valid_mask), lv, lc, lu);
        vicreg_loss = 0.5 * ve + 0.5 * vp;
        add_scaled(&mut d_enc_total, &d_ve, 0.5 * loss_scale);
        add_scaled(&mut d_pred_total, &d_vp, 0.5 * loss_scale);
    }

    let mut sigreg_loss = 0.0f32;
    let mut d_pred_l2_norm: Option<Vec<f32>> = None;
    if let Some(reg_mode) = cfg.train.active_reg_mode() {
        let lam = cfg.train.lambda_sigreg as f32;
        let ns = cfg.train.sigreg_num_slices;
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
                let (se, d_se) = sigreg_fwd_bwd(
                    &z_enc_online,
                    rows,
                    d_model,
                    Some(&valid_mask),
                    dirs_e,
                    ns,
                    num_knots,
                    t_max_s,
                );
                let (sp, d_sp) = sigreg_fwd_bwd(
                    &pred_online,
                    rows,
                    d_model,
                    Some(&valid_mask),
                    dirs_p,
                    ns,
                    num_knots,
                    t_max_s,
                );
                sigreg_loss = lam * (0.5 * se + 0.5 * sp);
                add_scaled(&mut d_enc_total, &d_se, 0.5 * lam * loss_scale);
                add_scaled(&mut d_pred_total, &d_sp, 0.5 * lam * loss_scale);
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
                let (se, d_se) = weak_sigreg_fwd_bwd(
                    &z_enc_online,
                    rows,
                    d_model,
                    Some(&valid_mask),
                    dirs_e,
                    ns,
                );
                let (sp, d_sp) =
                    weak_sigreg_fwd_bwd(&pred_online, rows, d_model, Some(&valid_mask), dirs_p, ns);
                sigreg_loss = lam * (0.5 * se + 0.5 * sp);
                add_scaled(&mut d_enc_total, &d_se, 0.5 * lam * loss_scale);
                add_scaled(&mut d_pred_total, &d_sp, 0.5 * lam * loss_scale);
            }
            RegMode::PolarReg => {
                let (de, d_de) =
                    polarreg_dir_fwd_bwd(&z_enc_online, rows, d_model, Some(&valid_mask));
                let (dp, d_dp) =
                    polarreg_dir_fwd_bwd(&pred_online, rows, d_model, Some(&valid_mask));
                let (rp, d_rp) =
                    polarreg_radial_fwd_bwd(pred_cache.l2_norm(), rows, d_model, Some(&valid_mask));
                let s = 0.5 * lam * loss_scale;
                sigreg_loss = lam * (0.5 * de + 0.5 * dp + 0.5 * rp);
                add_scaled(&mut d_enc_total, &d_de, s);
                add_scaled(&mut d_pred_total, &d_dp, s);
                d_pred_l2_norm = Some(d_rp.into_iter().map(|v| v * s).collect());
            }
        }
    }

    let d_enc_from_pred = online.predict_next_latent_bwd_with_radial(
        backend,
        &d_pred_total,
        &pred_cache,
        None,
        d_pred_l2_norm.as_deref(),
    )?;
    for (de, &dp) in d_enc_total.iter_mut().zip(d_enc_from_pred.iter()) {
        *de += dp;
    }
    online.encode_latents_bwd(backend, &d_enc_total, &enc_cache, None)?;

    let total = (sst_loss + vicreg_loss + sigreg_loss) as f64;
    Ok(SstStepMetrics {
        total,
        sst: sst_loss as f64,
        prefix: sst_loss as f64,
        rollout: 0.0,
        endpoint: 0.0,
        cos_sim: cos_sim as f64,
        vicreg: vicreg_loss as f64,
        sigreg: sigreg_loss as f64,
    })
}

/// Run batched varlen BPTT rollout SST (`rollout_k > 0`) with pooled SIGReg/VICReg.
#[allow(clippy::too_many_arguments)]
fn backward_rollout_sst<B: Backend>(
    cfg: &ExperimentConfig,
    online: &mut JEPAReasoner,
    target: &JEPAReasoner,
    backend: &B,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    t0s: &[usize],
    rollout_ks: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
) -> Result<SstStepMetrics> {
    rollout_sst_step_with_dirs(
        cfg, online, target, backend, padded_ids, batch_size, t_max, valid_lens, t0s, rollout_ks,
        loss_scale, rng, None, None,
    )
}

/// Captured per-layer prefix + rollout trace emitted by `rollout_sst_step_traced`.
#[derive(Debug, Clone)]
pub struct Phase2LayerTrace {
    pub stages: Vec<(String, Vec<f32>)>,
}

/// Shared batched varlen BPTT rollout SST step allowing fixed SIGReg directions and output capture.
#[allow(clippy::too_many_arguments)]
pub fn rollout_sst_step_with_dirs<B: Backend>(
    cfg: &ExperimentConfig,
    online: &mut JEPAReasoner,
    target: &JEPAReasoner,
    backend: &B,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    t0s: &[usize],
    rollout_ks: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], &[f32], usize, f32)>,
    capture: Option<&mut crate::model::RolloutOutput>,
) -> Result<SstStepMetrics> {
    rollout_sst_step_inner(
        cfg, online, target, backend, padded_ids, batch_size, t_max, valid_lens, t0s, rollout_ks,
        loss_scale, rng, fixed_dirs, capture, None,
    )
}

/// Parity-traced rollout SST step returning `embed`, `blocks.{i}.post_attn`,
/// `blocks.{i}.post_mlp`, `norm_f`, `predictor`, `rollout_step_{s}`, `loss`.
#[allow(clippy::too_many_arguments)]
pub fn rollout_sst_step_traced<B: Backend>(
    cfg: &ExperimentConfig,
    online: &mut JEPAReasoner,
    target: &JEPAReasoner,
    backend: &B,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    t0s: &[usize],
    rollout_ks: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], &[f32], usize, f32)>,
) -> Result<(SstStepMetrics, Phase2LayerTrace)> {
    let mut trace = Phase2LayerTrace { stages: Vec::new() };
    let m = rollout_sst_step_inner(
        cfg,
        online,
        target,
        backend,
        padded_ids,
        batch_size,
        t_max,
        valid_lens,
        t0s,
        rollout_ks,
        loss_scale,
        rng,
        fixed_dirs,
        None,
        Some(&mut trace),
    )?;
    Ok((m, trace))
}

#[allow(clippy::too_many_arguments)]
fn rollout_sst_step_inner<B: Backend>(
    cfg: &ExperimentConfig,
    online: &mut JEPAReasoner,
    target: &JEPAReasoner,
    backend: &B,
    padded_ids: &[u32],
    batch_size: usize,
    t_max: usize,
    valid_lens: &[usize],
    t0s: &[usize],
    rollout_ks: &[usize],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
    fixed_dirs: Option<(&[f32], &[f32], usize, f32)>,
    capture: Option<&mut crate::model::RolloutOutput>,
    trace_out: Option<&mut Phase2LayerTrace>,
) -> Result<SstStepMetrics> {
    let d_model = cfg.model.d_model;
    let r_w = cfg.train.rollout_loss_weight as f32;
    let p_w = 1.0 - r_w;
    let w_end = cfg.train.endpoint_loss_weight as f32;

    let (z_target, _) = target.forward_encode_latents_with_cache(
        backend,
        padded_ids,
        batch_size,
        t_max,
        Some(valid_lens),
        None,
        false,
        None,
    )?;
    let (out, cache) = online.prefill_and_rollout_fwd_cached(
        backend, padded_ids, batch_size, t_max, valid_lens, t0s, rollout_ks, false, None, true,
        None,
    )?;
    if let Some(slot) = capture {
        *slot = out.clone();
    }
    if let Some(tr) = trace_out {
        let (embed, blocks) = cache.extract_prefix_trace();
        tr.stages.push(("embed".to_string(), embed));
        for (i, (pa, pm)) in blocks.into_iter().enumerate() {
            tr.stages.push((format!("blocks.{i}.post_attn"), pa));
            tr.stages.push((format!("blocks.{i}.post_mlp"), pm));
        }
        tr.stages
            .push(("norm_f".to_string(), out.z_enc_prefix.clone()));
        tr.stages
            .push(("predictor".to_string(), out.p_prefix.clone()));
        for s in 0..out.max_steps {
            let mut step_vec = Vec::with_capacity(batch_size * d_model);
            for bi in 0..batch_size {
                let off = (bi * out.max_steps + s) * d_model;
                step_vec.extend_from_slice(&out.p_rollout[off..off + d_model]);
            }
            tr.stages.push((format!("rollout_step_{s}"), step_vec));
        }
    }

    let max_steps = out.max_steps;
    let pref_rows = batch_size * t_max;
    let roll_rows = batch_size * max_steps;

    let mut tgt_prefix = vec![0.0f32; pref_rows * d_model];
    let mut prefix_mask = vec![false; pref_rows];
    let mut prefix_valid_count = 0usize;
    for bi in 0..batch_size {
        for ti in 0..t0s[bi] {
            let src = (bi * t_max + ti + 1) * d_model;
            let dst = (bi * t_max + ti) * d_model;
            tgt_prefix[dst..dst + d_model].copy_from_slice(&z_target[src..src + d_model]);
            prefix_mask[bi * t_max + ti] = true;
            prefix_valid_count += 1;
        }
    }

    let mut tgt_rollout = vec![0.0f32; roll_rows * d_model];
    let mut rollout_mask = vec![false; roll_rows];
    let mut rollout_valid_count = 0usize;
    for bi in 0..batch_size {
        for s in 0..rollout_ks[bi] {
            let src = (bi * t_max + t0s[bi] + 1 + s) * d_model;
            let dst = (bi * max_steps + s) * d_model;
            tgt_rollout[dst..dst + d_model].copy_from_slice(&z_target[src..src + d_model]);
            rollout_mask[bi * max_steps + s] = true;
            rollout_valid_count += 1;
        }
    }

    let k_cos = cfg.train.cosine_k as f32;
    let (prefix_loss, cos_prefix, d_p_pref_sst) = cosine_sst_fwd_bwd(
        &Tensor::from_vec(vec![pref_rows, d_model], out.p_prefix.clone())?,
        &Tensor::from_vec(vec![pref_rows, d_model], tgt_prefix)?,
        Some(&prefix_mask),
        k_cos,
    );
    let pred_roll_t = Tensor::from_vec(vec![roll_rows, d_model], out.p_rollout.clone())?;
    let tgt_roll_t = Tensor::from_vec(vec![roll_rows, d_model], tgt_rollout)?;
    let (rollout_loss, cos_rollout, d_p_roll_sst) =
        cosine_sst_fwd_bwd(&pred_roll_t, &tgt_roll_t, Some(&rollout_mask), k_cos);
    let (endpoint_loss, d_p_end_sst, roll_term_loss) = if w_end > 0.0 {
        let mut endpoint_mask = vec![false; roll_rows];
        for (bi, &rk) in rollout_ks.iter().enumerate() {
            if rk >= 1 {
                endpoint_mask[bi * max_steps + (rk - 1)] = true;
            }
        }
        let (ep_loss, _cos_ep, d_p_ep) =
            cosine_sst_fwd_bwd(&pred_roll_t, &tgt_roll_t, Some(&endpoint_mask), k_cos);
        (
            ep_loss,
            Some(d_p_ep),
            (1.0 - w_end) * rollout_loss + w_end * ep_loss,
        )
    } else {
        (0.0, None, rollout_loss)
    };
    let sst_loss = p_w * prefix_loss + r_w * roll_term_loss;
    let total_valid = (prefix_valid_count + rollout_valid_count).max(1) as f64;
    let cos_sim = ((cos_prefix as f64) * (prefix_valid_count as f64)
        + (cos_rollout as f64) * (rollout_valid_count as f64))
        / total_valid;

    let mut d_z_enc_prefix = vec![0.0f32; pref_rows * d_model];
    let mut d_z_enc_rollout = vec![0.0f32; roll_rows * d_model];
    let mut d_p_prefix = vec![0.0f32; pref_rows * d_model];
    let mut d_p_rollout = vec![0.0f32; roll_rows * d_model];
    add_scaled(&mut d_p_prefix, &d_p_pref_sst.data, p_w * loss_scale);
    if let Some(d_p_ep) = d_p_end_sst {
        add_scaled(
            &mut d_p_rollout,
            &d_p_roll_sst.data,
            r_w * (1.0 - w_end) * loss_scale,
        );
        add_scaled(&mut d_p_rollout, &d_p_ep.data, r_w * w_end * loss_scale);
    } else {
        add_scaled(&mut d_p_rollout, &d_p_roll_sst.data, r_w * loss_scale);
    }

    // Pool valid non-pad tokens across prefix + rollout for SIGReg/VICReg/Uniformity.
    let comb_rows = pref_rows + roll_rows;
    let pref_elems = pref_rows * d_model;
    let mut enc_comb = Vec::with_capacity(comb_rows * d_model);
    enc_comb.extend_from_slice(&out.z_enc_prefix);
    enc_comb.extend_from_slice(&out.z_enc_rollout);
    let mut pred_comb = Vec::with_capacity(comb_rows * d_model);
    pred_comb.extend_from_slice(&out.p_prefix);
    pred_comb.extend_from_slice(&out.p_rollout);
    let mut comb_mask = Vec::with_capacity(comb_rows);
    comb_mask.extend_from_slice(&prefix_mask);
    comb_mask.extend_from_slice(&rollout_mask);

    let mut vicreg_loss = 0.0f32;
    if cfg.train.use_vicreg_reg {
        let lv = cfg.train.lambda_var as f32;
        let lc = cfg.train.lambda_cov as f32;
        let lu = cfg.train.lambda_unif as f32;
        let (ve, d_ve) =
            vicreg_unif_fwd_bwd(&enc_comb, comb_rows, d_model, Some(&comb_mask), lv, lc, lu);
        let (vp, d_vp) =
            vicreg_unif_fwd_bwd(&pred_comb, comb_rows, d_model, Some(&comb_mask), lv, lc, lu);
        vicreg_loss = 0.5 * ve + 0.5 * vp;
        let s = 0.5 * loss_scale;
        add_scaled(&mut d_z_enc_prefix, &d_ve[..pref_elems], s);
        add_scaled(&mut d_z_enc_rollout, &d_ve[pref_elems..], s);
        add_scaled(&mut d_p_prefix, &d_vp[..pref_elems], s);
        add_scaled(&mut d_p_rollout, &d_vp[pref_elems..], s);
    }

    let mut sigreg_loss = 0.0f32;
    let mut d_prefix_l2_norm: Option<Vec<f32>> = None;
    let mut d_rollout_l2_norm: Option<Vec<f32>> = None;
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
                let (se, d_se) = sigreg_fwd_bwd(
                    &enc_comb,
                    comb_rows,
                    d_model,
                    Some(&comb_mask),
                    dirs_e,
                    ns,
                    num_knots,
                    t_max_s,
                );
                let (sp, d_sp) = sigreg_fwd_bwd(
                    &pred_comb,
                    comb_rows,
                    d_model,
                    Some(&comb_mask),
                    dirs_p,
                    ns,
                    num_knots,
                    t_max_s,
                );
                sigreg_loss = lam * (0.5 * se + 0.5 * sp);
                add_scaled(&mut d_z_enc_prefix, &d_se[..pref_elems], s);
                add_scaled(&mut d_z_enc_rollout, &d_se[pref_elems..], s);
                add_scaled(&mut d_p_prefix, &d_sp[..pref_elems], s);
                add_scaled(&mut d_p_rollout, &d_sp[pref_elems..], s);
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
                let (se, d_se) = weak_sigreg_fwd_bwd(
                    &enc_comb,
                    comb_rows,
                    d_model,
                    Some(&comb_mask),
                    dirs_e,
                    ns,
                );
                let (sp, d_sp) = weak_sigreg_fwd_bwd(
                    &pred_comb,
                    comb_rows,
                    d_model,
                    Some(&comb_mask),
                    dirs_p,
                    ns,
                );
                sigreg_loss = lam * (0.5 * se + 0.5 * sp);
                add_scaled(&mut d_z_enc_prefix, &d_se[..pref_elems], s);
                add_scaled(&mut d_z_enc_rollout, &d_se[pref_elems..], s);
                add_scaled(&mut d_p_prefix, &d_sp[..pref_elems], s);
                add_scaled(&mut d_p_rollout, &d_sp[pref_elems..], s);
            }
            RegMode::PolarReg => {
                let prefix_l2 = cache.prefix_l2_norm();
                let rollout_l2 = cache.rollout_l2_norm();
                let mut l2_comb = Vec::with_capacity(comb_rows);
                l2_comb.extend_from_slice(prefix_l2);
                l2_comb.extend_from_slice(&rollout_l2);
                let (de, d_de) =
                    polarreg_dir_fwd_bwd(&enc_comb, comb_rows, d_model, Some(&comb_mask));
                let (dp, d_dp) =
                    polarreg_dir_fwd_bwd(&pred_comb, comb_rows, d_model, Some(&comb_mask));
                let (rp, d_rp) =
                    polarreg_radial_fwd_bwd(&l2_comb, comb_rows, d_model, Some(&comb_mask));
                sigreg_loss = lam * (0.5 * de + 0.5 * dp + 0.5 * rp);
                add_scaled(&mut d_z_enc_prefix, &d_de[..pref_elems], s);
                add_scaled(&mut d_z_enc_rollout, &d_de[pref_elems..], s);
                add_scaled(&mut d_p_prefix, &d_dp[..pref_elems], s);
                add_scaled(&mut d_p_rollout, &d_dp[pref_elems..], s);
                d_prefix_l2_norm = Some(d_rp[..pref_rows].iter().map(|&v| v * s).collect());
                d_rollout_l2_norm = Some(d_rp[pref_rows..].iter().map(|&v| v * s).collect());
            }
        }
    }

    online.prefill_and_rollout_bwd_with_radial(
        backend,
        &cache,
        Some(&d_z_enc_prefix),
        Some(&d_p_prefix),
        Some(&d_z_enc_rollout),
        Some(&d_p_rollout),
        None,
        None,
        d_prefix_l2_norm.as_deref(),
        d_rollout_l2_norm.as_deref(),
    )?;

    let total = (sst_loss + vicreg_loss + sigreg_loss) as f64;
    Ok(SstStepMetrics {
        total,
        sst: sst_loss as f64,
        prefix: prefix_loss as f64,
        rollout: rollout_loss as f64,
        endpoint: endpoint_loss as f64,
        cos_sim,
        vicreg: vicreg_loss as f64,
        sigreg: sigreg_loss as f64,
    })
}

/// Run batched varlen Answer-Align + InfoNCE loss (Phase 2b).
/// Returns `(total, chunk_loss, infonce_loss, ans_cos_sim, vicreg_loss, sigreg_loss)`.
#[allow(clippy::too_many_arguments)]
fn backward_answer_align<B: Backend>(
    cfg: &ExperimentConfig,
    online: &mut JEPAReasoner,
    target: &JEPAReasoner,
    backend: &B,
    chosen: &[&QaAlignRecord],
    loss_scale: f32,
    rng: &mut ChaCha20Rng,
) -> Result<(f64, f64, f64, f64, f64, f64)> {
    let b = chosen.len();
    let p_max = chosen.iter().map(|r| r.p_ids.len()).max().unwrap_or(0);
    let a_max = chosen.iter().map(|r| r.a_ids.len()).max().unwrap_or(0);
    if b == 0 || p_max == 0 || a_max == 0 {
        return Ok((0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    }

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
    let m = answer_align_step_with_dirs(
        cfg, online, target, backend, &p_padded, b, p_max, &p_lens, &a_padded, a_max, &a_lens,
        loss_scale, rng, None, None,
    )?;
    Ok((
        m.total,
        m.chunk,
        m.infonce,
        m.ans_cos_sim,
        m.vicreg,
        m.sigreg,
    ))
}

/// Shared batched varlen Answer-Align + InfoNCE step allowing fixed SIGReg directions and capture.
#[allow(clippy::too_many_arguments)]
pub fn answer_align_step_with_dirs<B: Backend>(
    cfg: &ExperimentConfig,
    online: &mut JEPAReasoner,
    target: &JEPAReasoner,
    backend: &B,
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
    capture: Option<&mut (Vec<f32>, Vec<f32>)>,
) -> Result<AlignStepMetrics> {
    let b = batch_size;
    let d_model = cfg.model.d_model;
    let m_steps = cfg.model.latent_steps;
    if b == 0 || p_max == 0 || a_max == 0 {
        return Ok(AlignStepMetrics {
            total: 0.0,
            chunk: 0.0,
            infonce: 0.0,
            ans_cos_sim: 0.0,
            vicreg: 0.0,
            sigreg: 0.0,
        });
    }
    let rollout_ks = vec![m_steps; b];

    let (z_ans, _) = target.forward_encode_latents_with_cache(
        backend,
        a_padded,
        b,
        a_max,
        Some(a_lens),
        None,
        false,
        None,
    )?;
    let z_chunks = adaptive_avg_pool1d_varlen_fwd(&z_ans, a_lens, m_steps, d_model);

    let (out, cache) = online.prefill_and_rollout_fwd_cached(
        backend,
        p_padded,
        b,
        p_max,
        p_lens,
        p_lens,
        &rollout_ks,
        false,
        None,
        true,
        None,
    )?;
    if let Some(slot) = capture {
        *slot = (z_chunks.clone(), out.p_rollout.clone());
    }

    let rows = b * m_steps;
    let (chunk_loss, ans_cos_sim, d_chunk) = cosine_sst_fwd_bwd(
        &Tensor::from_vec(vec![rows, d_model], out.p_rollout.clone())?,
        &Tensor::from_vec(vec![rows, d_model], z_chunks.clone())?,
        None,
        cfg.train.cosine_k as f32,
    );

    let mut d_p_rollout = vec![0.0f32; rows * d_model];
    add_scaled(&mut d_p_rollout, &d_chunk.data, loss_scale);

    let (infonce_loss, d_infonce) = if b >= 2 && INFONCE_WEIGHT > 0.0 {
        infonce_fwd_bwd(&out.p_rollout, &z_chunks, b, m_steps, d_model, INFONCE_TEMP)
    } else {
        (0.0, vec![0.0f32; rows * d_model])
    };
    add_scaled(&mut d_p_rollout, &d_infonce, INFONCE_WEIGHT * loss_scale);

    let mut vicreg_loss = 0.0f32;
    if cfg.train.use_vicreg_reg {
        let (vl, d_vl) = vicreg_unif_fwd_bwd(
            &out.p_rollout,
            rows,
            d_model,
            None,
            cfg.train.lambda_var as f32,
            cfg.train.lambda_cov as f32,
            cfg.train.lambda_unif as f32,
        );
        vicreg_loss = vl;
        add_scaled(&mut d_p_rollout, &d_vl, loss_scale);
    }

    let mut sigreg_loss = 0.0f32;
    let mut d_rollout_l2_norm: Option<Vec<f32>> = None;
    if let Some(reg_mode) = cfg.train.active_reg_mode() {
        let lam = cfg.train.lambda_sigreg as f32;
        let ns = cfg.train.sigreg_num_slices;
        let s = lam * loss_scale;
        match reg_mode {
            RegMode::Sigreg => {
                let sampled_dirs;
                let (dirs, num_knots, t_max_s) = match fixed_dirs {
                    Some((d, nk, tm)) => (d, nk, tm),
                    None => {
                        sampled_dirs = sample_sigreg_dirs(d_model, ns, rng);
                        (sampled_dirs.as_slice(), SIGREG_NUM_KNOTS, SIGREG_T_MAX)
                    }
                };
                let (sl, d_sl) = sigreg_fwd_bwd(
                    &out.p_rollout,
                    rows,
                    d_model,
                    None,
                    dirs,
                    ns,
                    num_knots,
                    t_max_s,
                );
                sigreg_loss = lam * sl;
                add_scaled(&mut d_p_rollout, &d_sl, s);
            }
            RegMode::WeakSigreg => {
                let sampled_dirs;
                let dirs = match fixed_dirs {
                    Some((d, _, _)) => d,
                    None => {
                        sampled_dirs = sample_sigreg_dirs(d_model, ns, rng);
                        sampled_dirs.as_slice()
                    }
                };
                let (sl, d_sl) = weak_sigreg_fwd_bwd(&out.p_rollout, rows, d_model, None, dirs, ns);
                sigreg_loss = lam * sl;
                add_scaled(&mut d_p_rollout, &d_sl, s);
            }
            RegMode::PolarReg => {
                let (dp, d_dp) = polarreg_dir_fwd_bwd(&out.p_rollout, rows, d_model, None);
                let rollout_l2 = cache.rollout_l2_norm();
                let (rp, d_rp) = polarreg_radial_fwd_bwd(&rollout_l2, rows, d_model, None);
                sigreg_loss = lam * (dp + rp);
                add_scaled(&mut d_p_rollout, &d_dp, s);
                d_rollout_l2_norm = Some(d_rp.into_iter().map(|v| v * s).collect());
            }
        }
    }

    online.prefill_and_rollout_bwd_with_radial(
        backend,
        &cache,
        None,
        None,
        None,
        Some(&d_p_rollout),
        None,
        None,
        None,
        d_rollout_l2_norm.as_deref(),
    )?;

    let total = (chunk_loss + INFONCE_WEIGHT * infonce_loss + vicreg_loss + sigreg_loss) as f64;
    Ok(AlignStepMetrics {
        total,
        chunk: chunk_loss as f64,
        infonce: infonce_loss as f64,
        ans_cos_sim: ans_cos_sim as f64,
        vicreg: vicreg_loss as f64,
        sigreg: sigreg_loss as f64,
    })
}

pub(crate) fn pad_u16_rows(rows: &[&QaSstRecord]) -> (Vec<u32>, usize, Vec<usize>) {
    let b = rows.len();
    let t_max = rows.iter().map(|r| r.ids.len()).max().unwrap_or(0);
    let mut padded = vec![0u32; b * t_max];
    let mut valid_lens = Vec::with_capacity(b);
    for (bi, rec) in rows.iter().enumerate() {
        valid_lens.push(rec.ids.len());
        for (ti, &tok) in rec.ids.iter().enumerate() {
            padded[bi * t_max + ti] = tok as u32;
        }
    }
    (padded, t_max, valid_lens)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_collapse_probe<B: Backend>(
    online: &JEPAReasoner,
    target: &JEPAReasoner,
    backend: &B,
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
        backend, &p_ids, pb, t_max, &p_vlens, &p_t0s, &p_ks, false, None, false, None,
    )?;
    let mut latents = Vec::new();
    let mut n_samples = 0usize;
    for (bi, &k) in p_ks.iter().enumerate() {
        for s in 0..k {
            let off = (bi * out.max_steps + s) * d_model;
            latents.extend_from_slice(&out.p_rollout[off..off + d_model]);
            n_samples += 1;
        }
    }
    if n_samples == 0 {
        return Ok(None);
    }
    let collapse = compute_collapse_metrics(&latents, n_samples, d_model)?;

    // Multi-horizon drift probe over probe rows with valid_len >= 3.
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
            let (z_target, _) = target.forward_encode_latents_with_cache(
                backend,
                &d_ids,
                db,
                t_max,
                Some(&d_vlens),
                None,
                false,
                None,
            )?;
            let (d_out, _) = online.prefill_and_rollout_fwd_cached(
                backend, &d_ids, db, t_max, &d_vlens, &d_t0s, &d_ks, false, None, false, None,
            )?;
            compute_rollout_drift_from_tensors(
                &d_out.p_rollout,
                &z_target,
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

pub fn run_phase2<B: Backend>(
    cfg: &ExperimentConfig,
    args: &Phase2Args,
    backend: &B,
) -> Result<PathBuf> {
    cfg.validate()?;
    match DeviceSpec::parse(&args.device)? {
        DeviceSpec::Cpu => {}
        DeviceSpec::Cuda(_) => {
            return Err(AppError::Cuda(
                "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
            ));
        }
    }

    std::fs::create_dir_all(&args.ckpt_dir)?;
    let qa_sst = load_filtered_qa_sst(args.qa_sst_path.as_deref(), cfg.model.ctx_len)?;
    let qa_align = load_filtered_qa_align(args.qa_align_path.as_deref(), cfg.model.ctx_len)?;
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
    let mut online = JEPAReasoner::new_phase2_sst(&cfg.model, &mut init_rng)?;
    let mut target = JEPAReasoner::new_phase2_sst(&cfg.model, &mut init_rng)?;

    let phase1_state = load_model_safetensors(&args.phase1_ckpt)?;
    online.load_phase1_state_dict(&phase1_state)?;
    target.load_phase1_state_dict(&phase1_state)?;

    let param_names: Vec<String> = online
        .named_shapes()
        .into_iter()
        .map(|(n, _)| n.to_string())
        .collect();
    let param_name_refs: Vec<&str> = param_names.iter().map(String::as_str).collect();
    let shapes_owned: Vec<(String, Vec<usize>)> = online
        .named_shapes()
        .into_iter()
        .map(|(n, s)| (n.to_string(), s.to_vec()))
        .collect();
    let shapes_refs: Vec<(&str, &[usize])> = shapes_owned
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();
    let param_lens: Vec<usize> = online
        .named_params()
        .into_iter()
        .map(|(_, p)| p.len())
        .collect();
    let shape_slices: Vec<&[usize]> = shapes_owned.iter().map(|(_, s)| s.as_slice()).collect();
    let group_meta = build_param_group_meta(&shapes_refs, cfg.train.weight_decay, 0.1, 2.0, 1.0);
    let muon_hp = MuonHyperparams::from_train_config(&cfg.train);
    let mut opt_state = {
        let p_refs = online.named_params();
        let p_slices: Vec<&[f32]> = p_refs.into_iter().map(|(_, p)| p).collect();
        HybridOptimizerState::new(
            &shapes_refs,
            &p_slices,
            group_meta.clone(),
            cfg.train.optimizer,
            muon_hp,
        )
    };

    let mut start_step = 0usize;
    let mut best_loss = f64::INFINITY;
    let mut is_warm_resumed = false;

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

    if has_rust_latest {
        let ckpt = load_checkpoint(&args.ckpt_dir, "latest")?;
        online.load_safetensors(&ckpt.model)?;
        if let Some(ref extra) = ckpt.extra {
            target.load_safetensors(extra)?;
        } else {
            target.load_safetensors(&ckpt.model)?;
        }
        if let Some(ref opt_t) = ckpt.optimizer {
            opt_state = HybridOptimizerState::load_from_safetensors(
                opt_t,
                &param_name_refs,
                group_meta,
                &param_lens,
                &shape_slices,
                cfg.train.optimizer,
                muon_hp,
            )?;
        }
        start_step = parse_state_usize(&ckpt.state, "step", 0);
        best_loss = parse_state_f64(&ckpt.state, "best_val_loss", f64::INFINITY);
    } else if let Some(ref warm_dir) = args.warm_resume_weights {
        let warm = load_warm_resume_weights(warm_dir)?;
        online.load_safetensors(&warm.model)?;
        if let Some(ref extra) = warm.extra {
            target.load_safetensors(extra)?;
        } else {
            target.load_safetensors(&warm.model)?;
        }
        start_step = warm.step;
        best_loss = warm.best_val_loss;
        is_warm_resumed = true;
    }

    // Validate EMA parameter key sets once before training loop.
    {
        let on_named = online.named_params();
        let tgt_named = target.named_params();
        validate_ema_key_sets(&on_named, &tgt_named)?;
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

    let mut last_probe: Option<(Vec<u32>, usize, usize, Vec<usize>)> = None;

    for step in (start_step + 1)..=total_steps {
        let lr_mult = if is_warm_resumed && args.rewarmup_steps > 0 {
            warm_resume_lr_multiplier(
                step,
                start_step,
                total_steps,
                cfg.train.warmup_steps,
                args.rewarmup_steps,
                MIN_LR_RATIO,
            )
        } else {
            cosine_lr_multiplier(step, total_steps, cfg.train.warmup_steps, MIN_LR_RATIO)
        };
        let cur_lr = cfg.train.lr * (lr_mult as f64);
        let is_phase2b = step > p2a_steps && (!qa_sst.is_empty() || !qa_align.is_empty());
        let phase_tag = if is_phase2b { "phase2b" } else { "phase2a" };

        online.zero_grad();
        let mut accum_loss = 0.0f64;
        let mut sm = StepMetrics::default();
        let grad_accum = cfg.train.grad_accum_steps;
        let grad_scale = 1.0 / (grad_accum as f32);

        for _ in 0..grad_accum {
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
                let batch_size = cfg.train.batch_size;
                let seq_len = cfg.model.ctx_len;
                let input_ids = shard_cursor.next_batch(&train_ds, batch_size)?;
                let valid_lens = vec![seq_len; batch_size];
                last_probe = Some((input_ids.clone(), batch_size, seq_len, valid_lens.clone()));

                let m = if step <= parallel_steps || seq_len < 4 {
                    backward_parallel_sst_full(
                        cfg,
                        &mut online,
                        &target,
                        backend,
                        &input_ids,
                        batch_size,
                        seq_len,
                        &valid_lens,
                        grad_scale,
                        &mut rng,
                    )?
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
                    let t0s = vec![t0; batch_size];
                    let rks = vec![rollout_steps; batch_size];
                    backward_rollout_sst(
                        cfg,
                        &mut online,
                        &target,
                        backend,
                        &input_ids,
                        batch_size,
                        seq_len,
                        &valid_lens,
                        &t0s,
                        &rks,
                        grad_scale,
                        &mut rng,
                    )?
                };
                let mf = grad_scale as f64;
                accum_loss += m.total * mf;
                sm.has_sst = true;
                sm.sst_loss += m.sst * mf;
                sm.prefix_loss += m.prefix * mf;
                sm.rollout_loss += m.rollout * mf;
                sm.endpoint_loss += m.endpoint * mf;
                sm.cos_sim += m.cos_sim * mf;
                sm.vicreg_loss += m.vicreg * mf;
                sm.sigreg_loss += m.sigreg * mf;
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
                        let sub_frac = parallel_rows.len() as f32 / b as f32;
                        let sub_w = sst_w * sub_frac;
                        let (padded, t_max, vlens) = pad_u16_rows(&parallel_rows);
                        last_probe =
                            Some((padded.clone(), parallel_rows.len(), t_max, vlens.clone()));
                        let m = backward_parallel_sst_full(
                            cfg,
                            &mut online,
                            &target,
                            backend,
                            &padded,
                            parallel_rows.len(),
                            t_max,
                            &vlens,
                            sub_w * grad_scale,
                            &mut rng,
                        )?;
                        let mf = (sub_w * grad_scale) as f64;
                        accum_loss += m.total * mf;
                        sm.has_sst = true;
                        sm.sst_loss += m.sst * mf;
                        sm.prefix_loss += m.prefix * mf;
                        sm.rollout_loss += m.rollout * mf;
                        sm.endpoint_loss += m.endpoint * mf;
                        sm.cos_sim += m.cos_sim * mf;
                        sm.vicreg_loss += m.vicreg * mf;
                        sm.sigreg_loss += m.sigreg * mf;
                    }

                    if !rollout_rows.is_empty() {
                        let sub_frac = rollout_rows.len() as f32 / b as f32;
                        let sub_w = sst_w * sub_frac;
                        let recs: Vec<&QaSstRecord> =
                            rollout_rows.iter().map(|&(r, _, _)| r).collect();
                        let t0s: Vec<usize> = rollout_rows.iter().map(|&(_, t0, _)| t0).collect();
                        let rks: Vec<usize> = rollout_rows.iter().map(|&(_, _, rk)| rk).collect();
                        let (padded, t_max, vlens) = pad_u16_rows(&recs);
                        last_probe = Some((padded.clone(), recs.len(), t_max, vlens.clone()));
                        let m = backward_rollout_sst(
                            cfg,
                            &mut online,
                            &target,
                            backend,
                            &padded,
                            recs.len(),
                            t_max,
                            &vlens,
                            &t0s,
                            &rks,
                            sub_w * grad_scale,
                            &mut rng,
                        )?;
                        let mf = (sub_w * grad_scale) as f64;
                        accum_loss += m.total * mf;
                        sm.has_sst = true;
                        sm.sst_loss += m.sst * mf;
                        sm.prefix_loss += m.prefix * mf;
                        sm.rollout_loss += m.rollout * mf;
                        sm.endpoint_loss += m.endpoint * mf;
                        sm.cos_sim += m.cos_sim * mf;
                        sm.vicreg_loss += m.vicreg * mf;
                        sm.sigreg_loss += m.sigreg * mf;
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
                        let m = backward_rollout_sst(
                            cfg,
                            &mut online,
                            &target,
                            backend,
                            &input_ids,
                            b,
                            seq_len,
                            &valid_lens,
                            &t0s,
                            &rks,
                            replay_w * grad_scale,
                            &mut rng,
                        )?;
                        let mf = (replay_w * grad_scale) as f64;
                        accum_loss += m.total * mf;
                        sm.has_sst = true;
                        sm.sst_loss += m.sst * mf;
                        sm.prefix_loss += m.prefix * mf;
                        sm.rollout_loss += m.rollout * mf;
                        sm.endpoint_loss += m.endpoint * mf;
                        sm.cos_sim += m.cos_sim * mf;
                        sm.vicreg_loss += m.vicreg * mf;
                        sm.sigreg_loss += m.sigreg * mf;
                    }
                }

                if align_w > 0.0 && !qa_align.is_empty() {
                    let b = cfg.train.batch_size;
                    let chosen: Vec<&QaAlignRecord> = (0..b)
                        .map(|_| &qa_align[rng.gen_range(qa_align.len())])
                        .collect();
                    let (loss_val, chunk_l, infonce_l, ans_cos, vic_l, sig_l) =
                        backward_answer_align(
                            cfg,
                            &mut online,
                            &target,
                            backend,
                            &chosen,
                            align_w * grad_scale,
                            &mut rng,
                        )?;
                    let mf = (align_w * grad_scale) as f64;
                    accum_loss += loss_val * mf;
                    sm.has_align = true;
                    sm.chunk_loss += chunk_l * (grad_scale as f64);
                    sm.infonce_loss += infonce_l * (grad_scale as f64);
                    sm.ans_cos_sim += ans_cos * (grad_scale as f64);
                    sm.vicreg_loss += vic_l * mf;
                    sm.sigreg_loss += sig_l * mf;
                }
            }
        }

        // Global grad clip + hybrid optimizer step
        {
            let mut pg = online.named_params_grads_mut();
            let mut grads_mut: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
            let mut params_mut: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
            for (_, _, p, g) in &mut pg {
                params_mut.push(&mut **p);
                grads_mut.push(&mut **g);
            }
            let _ = opt_state.step_all(
                &mut params_mut,
                &mut grads_mut,
                lr_mult,
                cfg.train.lr as f32,
                cfg.train.grad_clip as f32,
            )?;
        }

        // EMA update (backbone only)
        let ema_m = cosine_ema_momentum(
            step,
            total_steps,
            cfg.train.ema_m_start as f32,
            cfg.train.ema_m_end as f32,
        );
        {
            let on_named = online.named_params();
            let mut tgt_named = target.named_params_mut();
            ema_update_backbone(&on_named, &mut tgt_named, ema_m);
        }

        let save_now = timer.should_save(step, total_steps);
        let log_now = should_log_step(step, total_steps, args.log_every);
        if save_now {
            let is_best = accum_loss < best_loss;
            best_loss = best_loss.min(accum_loss);

            let mut state_map = BTreeMap::new();
            insert_str(&mut state_map, "phase", phase_tag);
            insert_usize(&mut state_map, "step", step);
            insert_usize(&mut state_map, "ema_step", step);
            insert_f64(&mut state_map, "ema_momentum", ema_m as f64);
            insert_f64(&mut state_map, "best_val_loss", best_loss);
            insert_f64(&mut state_map, "train_loss", accum_loss);
            insert_f64(&mut state_map, "lr", cur_lr);
            insert_f64(&mut state_map, "lr_mult", lr_mult as f64);
            if sm.has_sst {
                insert_f64(&mut state_map, "sst_loss", sm.sst_loss);
                insert_f64(&mut state_map, "prefix_loss", sm.prefix_loss);
                insert_f64(&mut state_map, "rollout_loss", sm.rollout_loss);
                if cfg.train.endpoint_loss_weight > 0.0 {
                    insert_f64(&mut state_map, "endpoint_loss", sm.endpoint_loss);
                }
                insert_f64(&mut state_map, "cos_sim", sm.cos_sim);
            }
            if sm.has_align {
                insert_f64(&mut state_map, "chunk_loss", sm.chunk_loss);
                insert_f64(&mut state_map, "infonce_loss", sm.infonce_loss);
                insert_f64(&mut state_map, "ans_cos_sim", sm.ans_cos_sim);
            }
            insert_f64(&mut state_map, "vicreg_loss", sm.vicreg_loss);
            insert_f64(&mut state_map, "sigreg_loss", sm.sigreg_loss);

            if let Some((ref p_ids, pb, pt_max, ref p_vlens)) = last_probe {
                if let Some((cm, drift_opt)) = run_collapse_probe(
                    &online,
                    &target,
                    backend,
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
                            insert_f64(&mut state_map, &format!("drift_loss_k{k}"), loss as f64);
                        }
                        for &(k, pct) in &dm.rel_drift_pct {
                            insert_f64(&mut state_map, &format!("rel_drift_k{k}_pct"), pct as f64);
                        }
                        if let Some(&(_, last_pct)) = dm.rel_drift_pct.last() {
                            insert_f64(&mut state_map, "rel_drift_pct", last_pct as f64);
                        }
                    }
                }
            }

            let state_json = JsonValue::Object(state_map);
            let model_tensors = online.to_safetensors()?;
            let target_tensors = target.to_safetensors()?;
            let opt_tensors = opt_state.to_safetensors(&param_name_refs)?;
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
        if log_now {
            println!(
                "[phase2/{phase_tag}] step {step}/{total_steps} loss={accum_loss:.5} lr={cur_lr:.6e}"
            );
        }
    }

    let out_path = args.ckpt_dir.join("reasoner_phase2.safetensors");
    write_safetensors_atomic(&out_path, &online.to_safetensors()?)?;
    Ok(out_path)
}
