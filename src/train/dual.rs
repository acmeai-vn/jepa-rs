use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::backend::{Backend, DeviceSpec, Tensor};
use crate::config::ExperimentConfig;
use crate::error::{AppError, Result};
use crate::io::checkpoint::{
    append_metrics_jsonl, copy_file_atomic, load_checkpoint, load_model_safetensors,
    save_checkpoint_atomic,
};
use crate::io::json::JsonValue;
use crate::io::memmap::{MemmapShardDataset, discover_train_shards};
use crate::io::qa_pack::{QaDualRecord, load_qa_dual};
use crate::io::safetensors::write_safetensors_atomic;
use crate::losses::cross_entropy::IGNORE_INDEX;
use crate::losses::sst::latent_anchor_fwd_bwd;
use crate::model::{DualTalker, JEPAReasoner, LoRAAdapter, RolloutOutput};
use crate::optim::adamw::ParamGroupMeta;
use crate::optim::muon::{HybridOptimizerState, MuonHyperparams};
use crate::optim::schedule::cosine_lr_multiplier;
use crate::rng::ChaCha20Rng;
use crate::train::{
    CheckpointTimer, ShardCursor, build_param_group_meta_with_base, insert_f64, insert_str,
    insert_usize, is_latent_bridge_param, parse_state_f64, parse_state_usize,
    resolve_stage3a_freeze_steps, scale_grads_inplace, should_log_step,
};

pub(crate) const LORA_DROPOUT: f32 = 0.05;
pub(crate) const MIN_LR_RATIO: f32 = 0.1;
pub(crate) const STAGE3B_LR_MULT: f32 = 0.35;
pub(crate) const CROSS_LR_SCALE: f64 = 2.5;
pub(crate) const MAX_VAL_SAMPLES: usize = 64;

#[derive(Debug, Clone)]
pub struct DualArgs {
    pub shards_dir: PathBuf,
    pub qa_train_path: PathBuf,
    pub qa_val_path: PathBuf,
    pub phase1_ckpt: PathBuf,
    pub reasoner_ckpt: PathBuf,
    pub ckpt_dir: PathBuf,
    pub stage3a_steps: Option<usize>,
    pub stage3b_steps: Option<usize>,
    pub eval_every: usize,
    pub label_smoothing: f32,
    pub grad_checkpointing: String,
    pub device: String,
    pub log_every: usize,
    pub resume: bool,
    pub weave_profile_out: Option<PathBuf>,
    pub weave_profile_steps: usize,
}

pub(crate) fn resolve_dual_steps(
    cfg: &ExperimentConfig,
    stage3a_steps: Option<usize>,
    stage3b_steps: Option<usize>,
) -> (usize, usize) {
    if let (Some(s3a), Some(s3b)) = (stage3a_steps, stage3b_steps) {
        return (s3a, s3b);
    }
    let total = cfg.train.max_steps;
    match (stage3a_steps, stage3b_steps) {
        (None, None) => {
            let s3a = (total / 2).max(1);
            let s3b = total.saturating_sub(s3a).max(1);
            (s3a, s3b)
        }
        (Some(s3a), None) => (s3a, total.saturating_sub(s3a).max(1)),
        (None, Some(s3b)) => (total.saturating_sub(s3b).max(1), s3b),
        (Some(s3a), Some(s3b)) => (s3a, s3b),
    }
}

/// Pack `RolloutOutput` into `[B, M_lat, D]`.
/// When `use_multilayer`, concatenates `[z_mid_rollout[bi], p_rollout[bi]]` per row `[bi]`.
pub fn pack_reasoner_latents(
    out: &RolloutOutput,
    m_steps: usize,
    d_model: usize,
    use_multilayer: bool,
) -> Result<Vec<f32>> {
    if !use_multilayer {
        return Ok(out.p_rollout.clone());
    }
    let z_mid = out.z_mid_rollout.as_deref().ok_or_else(|| {
        AppError::InvalidInput(
            "expected z_mid_rollout when use_multilayer_latents is true".to_string(),
        )
    })?;
    let b = out.batch_size;
    let span = m_steps * d_model;
    let mut latents = Vec::with_capacity(b * 2 * span);
    for bi in 0..b {
        let off = bi * span;
        latents.extend_from_slice(&z_mid[off..off + span]);
        latents.extend_from_slice(&out.p_rollout[off..off + span]);
    }
    Ok(latents)
}

/// Split `[B, 2*M, D]` gradients back into `(d_z_mid_rollout, d_p_rollout)` per row.
pub fn split_multilayer_grad(
    d_latents: &[f32],
    b: usize,
    m_steps: usize,
    d_model: usize,
) -> (Vec<f32>, Vec<f32>) {
    let span = m_steps * d_model;
    let mut d_mid = Vec::with_capacity(b * span);
    let mut d_p = Vec::with_capacity(b * span);
    for bi in 0..b {
        let off = bi * 2 * span;
        d_mid.extend_from_slice(&d_latents[off..off + span]);
        d_p.extend_from_slice(&d_latents[off + span..off + 2 * span]);
    }
    (d_mid, d_p)
}

type QaDualPaddedBatch = (
    Vec<u32>,
    usize,
    Vec<usize>,
    Vec<u32>,
    Vec<i32>,
    Vec<bool>,
    usize,
);

pub(crate) fn pad_qa_dual_batch(rows: &[&QaDualRecord]) -> QaDualPaddedBatch {
    let b = rows.len();
    let rp_max = rows.iter().map(|r| r.rp_ids.len()).max().unwrap_or(1);
    let seq_max = rows.iter().map(|r| r.ctx_ids.len()).max().unwrap_or(1);

    let mut rp_padded = vec![0u32; b * rp_max];
    let mut rp_lens = Vec::with_capacity(b);
    let mut ctx_padded = vec![0u32; b * seq_max];
    let mut tgt_padded = vec![IGNORE_INDEX; b * seq_max];
    let mut prompt_mask = vec![false; b * seq_max];

    for (bi, rec) in rows.iter().enumerate() {
        rp_lens.push(rec.rp_ids.len());
        for (ti, &tok) in rec.rp_ids.iter().enumerate() {
            rp_padded[bi * rp_max + ti] = tok as u32;
        }
        let sl = rec.ctx_ids.len();
        for ti in 0..sl {
            ctx_padded[bi * seq_max + ti] = rec.ctx_ids[ti] as u32;
            tgt_padded[bi * seq_max + ti] = rec.tgt_ids[ti];
            if ti < rec.prompt_len {
                prompt_mask[bi * seq_max + ti] = true;
            }
        }
    }
    (
        rp_padded,
        rp_max,
        rp_lens,
        ctx_padded,
        tgt_padded,
        prompt_mask,
        seq_max,
    )
}

fn cross_entropy_nll_sum(logits: &[f32], targets: &[i32], vocab_size: usize) -> (f64, usize) {
    let mut nll_sum = 0.0f64;
    let mut valid = 0usize;
    for (t, &tgt) in targets.iter().enumerate() {
        if tgt == IGNORE_INDEX {
            continue;
        }
        if tgt < 0 || (tgt as usize) >= vocab_size {
            continue;
        }
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        let mut max_v = f64::NEG_INFINITY;
        for &v in row {
            let vf = v as f64;
            if vf > max_v {
                max_v = vf;
            }
        }
        let mut sum_exp = 0.0f64;
        for &v in row {
            sum_exp += ((v as f64) - max_v).exp();
        }
        let log_z = max_v + sum_exp.ln();
        nll_sum += log_z - (row[tgt as usize] as f64);
        valid += 1;
    }
    (nll_sum, valid)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_dual_qa_val_loss<B: Backend>(
    dual: &DualTalker,
    reasoner: &JEPAReasoner,
    lora: Option<&LoRAAdapter>,
    val_rows: &[QaDualRecord],
    cfg: &ExperimentConfig,
    backend: &B,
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
    let vocab = cfg.model.vocab_size;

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

        let (r_out, _) = reasoner.prefill_and_rollout_fwd_cached(
            backend,
            &rp_padded,
            cb,
            rp_max,
            &rp_lens,
            &rp_lens,
            &rollout_ks,
            use_multilayer,
            lora,
            false,
            None,
        )?;
        let latents = pack_reasoner_latents(&r_out, m_steps, d_model, use_multilayer)?;
        let logits = dual.forward(backend, &ctx_padded, cb, seq_max, &latents, m_lat)?;
        let (nll, valid) = cross_entropy_nll_sum(&logits, &tgt_padded, vocab);
        total_nll += nll;
        total_tokens += valid;
        start = end;
    }

    Ok(total_nll / (total_tokens.max(1) as f64))
}

pub(crate) fn load_filtered_qa_dual(path: &Path) -> Result<Vec<QaDualRecord>> {
    let raw = load_qa_dual(path)?;
    Ok(raw
        .into_iter()
        .filter(|r| {
            !r.rp_ids.is_empty() && !r.ctx_ids.is_empty() && r.ctx_ids.len() == r.tgt_ids.len()
        })
        .collect())
}

pub fn run_dual<B: Backend>(
    cfg: &ExperimentConfig,
    args: &DualArgs,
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
    let mut dual = DualTalker::new(&cfg.model, &mut init_rng)?;
    let p1_state = load_model_safetensors(&args.phase1_ckpt)?;
    let _ = dual.load_warm_start_from_reasoner(&p1_state)?;

    let mut adapted_reasoner = JEPAReasoner::new_phase2_sst(&cfg.model, &mut init_rng)?;
    let r_state = load_model_safetensors(&args.reasoner_ckpt)?;
    adapted_reasoner.load_safetensors(&r_state)?;

    let ref_reasoner = if use_lora && anchor_weight > 0.0 {
        Some(adapted_reasoner.clone())
    } else {
        None
    };

    let mut lora = if use_lora {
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

    // Build combined parameter metadata across DualTalker + optional LoRA.
    let dual_shapes_owned: Vec<(String, Vec<usize>)> = dual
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
    let mut param_lens: Vec<usize> = dual
        .named_params()
        .into_iter()
        .map(|(_, p)| p.len())
        .collect();
    let mut bridge_active: Vec<bool> = dual_shapes_owned
        .iter()
        .map(|(n, _)| is_latent_bridge_param(n))
        .collect();

    if let Some(ref l) = lora {
        for (name, shape) in l.named_shapes() {
            param_names.push(name.to_string());
            param_shapes.push(shape.to_vec());
            param_lens.push(shape.iter().product());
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
    let named_shapes_all: Vec<(&str, &[usize])> = param_name_refs
        .iter()
        .copied()
        .zip(param_shape_slices.iter().copied())
        .collect();
    let muon_hp = MuonHyperparams::from_train_config(&cfg.train);

    let mut opt_state = {
        let mut p_slices: Vec<&[f32]> = dual.named_params().into_iter().map(|(_, p)| p).collect();
        if let Some(ref l) = lora {
            for (_, p) in l.named_params() {
                p_slices.push(p);
            }
        }
        HybridOptimizerState::new(
            &named_shapes_all,
            &p_slices,
            group_meta.clone(),
            cfg.train.optimizer,
            muon_hp,
        )
    };

    let mut start_step = 0usize;
    let mut best_loss = f64::INFINITY;
    let mut best_s3b_val_loss = f64::INFINITY;

    if args.resume
        && args
            .ckpt_dir
            .join("latest")
            .join("train_state.json")
            .is_file()
    {
        let ckpt = load_checkpoint(&args.ckpt_dir, "latest")?;
        dual.load_safetensors(&ckpt.model)?;
        if let (Some(l), Some(extra)) = (&mut lora, &ckpt.extra) {
            l.load_state_dict(extra)?;
        }
        if let Some(ref opt_t) = ckpt.optimizer {
            opt_state = HybridOptimizerState::load_from_safetensors(
                opt_t,
                &param_name_refs,
                group_meta,
                &param_lens,
                &param_shape_slices,
                cfg.train.optimizer,
                muon_hp,
            )?;
        }
        start_step = parse_state_usize(&ckpt.state, "step", 0);
        best_loss = parse_state_f64(&ckpt.state, "best_val_loss", f64::INFINITY);
        best_s3b_val_loss = parse_state_f64(&ckpt.state, "best_s3b_val_loss", f64::INFINITY);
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
    let b = cfg.train.batch_size;

    for step in (start_step + 1)..=total_steps {
        let is_stage3b = step > s3a_steps;
        let stage_tag = if is_stage3b { "stage3b" } else { "stage3a" };
        let freeze_backbone = !is_stage3b && step <= warmup_freeze_steps;
        let train_lora_this_step = use_lora && !freeze_backbone;

        let lr_mult = if !is_stage3b {
            cosine_lr_multiplier(
                step,
                s3a_steps,
                cfg.train.warmup_steps.min((s3a_steps / 10).max(1)),
                MIN_LR_RATIO,
            )
        } else {
            let s3b_step = step - s3a_steps;
            STAGE3B_LR_MULT
                * cosine_lr_multiplier(
                    s3b_step,
                    s3b_steps,
                    50usize.min((s3b_steps / 10).max(1)),
                    MIN_LR_RATIO,
                )
        };
        let cur_lr = cfg.train.lr * (lr_mult as f64);

        dual.zero_grad();
        if let Some(ref mut l) = lora {
            l.zero_grad();
        }
        let mut accum_loss = 0.0f64;
        let mut accum_anchor = 0.0f64;

        for _ in 0..grad_accum {
            let (rp_padded, rp_max, rp_lens, ctx_ids, targets, prompt_mask, t_q, dropout_p, ls) =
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
                    (
                        rp,
                        rp_max,
                        rp_lens,
                        ctx,
                        tgt,
                        Some(pm),
                        seq_max,
                        cfg.train.context_dropout_p as f32,
                        args.label_smoothing,
                    )
                };

            let rollout_ks = vec![m_steps; b];
            let (r_out, r_cache) = adapted_reasoner.prefill_and_rollout_fwd_cached(
                backend,
                &rp_padded,
                b,
                rp_max,
                &rp_lens,
                &rp_lens,
                &rollout_ks,
                use_multilayer,
                if train_lora_this_step {
                    lora.as_ref()
                } else {
                    None
                },
                train_lora_this_step,
                if train_lora_this_step {
                    Some(&mut rng)
                } else {
                    None
                },
            )?;
            let latents = pack_reasoner_latents(&r_out, m_steps, d_model, use_multilayer)?;

            let mut d_latents = if train_lora_this_step {
                vec![0.0f32; b * m_lat * d_model]
            } else {
                Vec::new()
            };
            let d_out = dual.forward_bwd(
                backend,
                &ctx_ids,
                b,
                t_q,
                &latents,
                m_lat,
                &targets,
                prompt_mask.as_deref(),
                dropout_p,
                ls,
                true,
                if train_lora_this_step {
                    Some(&mut d_latents)
                } else {
                    None
                },
                if dropout_p > 0.0 {
                    Some(&mut rng)
                } else {
                    None
                },
            )?;

            let mut anchor_loss = 0.0f32;
            if train_lora_this_step {
                if let Some(ref ref_r) = ref_reasoner {
                    if anchor_weight > 0.0 {
                        let (z_ref_out, _) = ref_r.prefill_and_rollout_fwd_cached(
                            backend,
                            &rp_padded,
                            b,
                            rp_max,
                            &rp_lens,
                            &rp_lens,
                            &rollout_ks,
                            use_multilayer,
                            None,
                            false,
                            None,
                        )?;
                        let z_ref =
                            pack_reasoner_latents(&z_ref_out, m_steps, d_model, use_multilayer)?;
                        let (al, d_al) = latent_anchor_fwd_bwd(
                            &Tensor::from_vec(vec![b, m_lat, d_model], latents)?,
                            &Tensor::from_vec(vec![b, m_lat, d_model], z_ref)?,
                        );
                        anchor_loss = al;
                        for (dl, &da) in d_latents.iter_mut().zip(d_al.data.iter()) {
                            *dl += anchor_weight * da;
                        }
                    }
                }

                if use_multilayer {
                    let (d_mid, d_p) = split_multilayer_grad(&d_latents, b, m_steps, d_model);
                    adapted_reasoner.prefill_and_rollout_bwd(
                        backend,
                        &r_cache,
                        None,
                        None,
                        None,
                        Some(&d_p),
                        Some(&d_mid),
                        lora.as_mut(),
                    )?;
                } else {
                    adapted_reasoner.prefill_and_rollout_bwd(
                        backend,
                        &r_cache,
                        None,
                        None,
                        None,
                        Some(&d_latents),
                        None,
                        lora.as_mut(),
                    )?;
                }
            }

            let step_total = (d_out.loss as f64) + (anchor_weight as f64) * (anchor_loss as f64);
            accum_loss += step_total / (grad_accum as f64);
            accum_anchor += (anchor_loss as f64) / (grad_accum as f64);
        }

        // Clip and step active parameters only (bridge during warmup freeze; all dual + LoRA otherwise).
        {
            let mut d_pg = dual.named_params_grads_mut();
            let mut l_pg = lora.as_mut().map(|l| l.named_params_grads_mut());
            let total_n = d_pg.len() + l_pg.as_ref().map_or(0, Vec::len);
            let mut params_mut: Vec<&mut [f32]> = Vec::with_capacity(total_n);
            let mut grads_mut: Vec<&mut [f32]> = Vec::with_capacity(total_n);
            for (_, _, p, g) in &mut d_pg {
                params_mut.push(&mut **p);
                grads_mut.push(&mut **g);
            }
            if let Some(ref mut lp) = l_pg {
                for (_, _, p, g) in lp.iter_mut() {
                    params_mut.push(&mut **p);
                    grads_mut.push(&mut **g);
                }
            }
            scale_grads_inplace(&mut grads_mut, 1.0 / (grad_accum as f32));
            let active = if freeze_backbone {
                &bridge_active[..]
            } else {
                &all_active[..]
            };
            let _ = opt_state.step_masked(
                &mut params_mut,
                &mut grads_mut,
                active,
                lr_mult,
                cfg.train.lr as f32,
                cfg.train.grad_clip as f32,
            )?;
        }

        let should_save = timer.should_save(step, total_steps);
        let should_eval_s3b = is_stage3b
            && !qa_val.is_empty()
            && (should_save || step == total_steps || (step - s3a_steps) % args.eval_every == 0);
        let log_now = should_log_step(step, total_steps, args.log_every);

        if should_save || should_eval_s3b {
            let extra_tensors = match lora {
                Some(ref l) => Some(l.extract_state_dict()?),
                None => None,
            };
            let mut state_map = BTreeMap::new();
            insert_str(&mut state_map, "phase", stage_tag);
            insert_usize(&mut state_map, "step", step);
            insert_f64(&mut state_map, "train_loss", accum_loss);
            insert_f64(&mut state_map, "lr", cur_lr);
            if use_lora {
                insert_f64(&mut state_map, "anchor_loss", accum_anchor);
            }

            let is_best = if should_eval_s3b {
                let val_loss = evaluate_dual_qa_val_loss(
                    &dual,
                    &adapted_reasoner,
                    lora.as_ref(),
                    &qa_val,
                    cfg,
                    backend,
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
                let better = accum_loss < best_loss;
                best_loss = best_loss.min(accum_loss);
                insert_f64(&mut state_map, "best_val_loss", best_loss);
                better
            };

            let state_json = JsonValue::Object(state_map);
            let model_tensors = dual.to_safetensors()?;
            let opt_tensors = opt_state.to_safetensors(&param_name_refs)?;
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
        if log_now {
            println!(
                "[dual/{stage_tag}] step {step}/{total_steps} loss={accum_loss:.5} lr={cur_lr:.6e}"
            );
        }
    }

    let out_path = args.ckpt_dir.join("dual_talker.safetensors");
    let best_src = args.ckpt_dir.join("best_val").join("model.safetensors");
    let best_extra_src = args
        .ckpt_dir
        .join("best_val")
        .join("extra_tensors.safetensors");

    if let Some(ref mut l) = lora {
        if !qa_val.is_empty() && best_s3b_val_loss.is_finite() && best_extra_src.is_file() {
            let best_extra = load_model_safetensors(&best_extra_src)?;
            l.load_state_dict(&best_extra)?;
        }
        l.merge_into_reasoner(&mut adapted_reasoner)?;
        write_safetensors_atomic(
            &args.ckpt_dir.join("reasoner_adapted.safetensors"),
            &adapted_reasoner.to_safetensors()?,
        )?;
    }

    if !qa_val.is_empty() && best_s3b_val_loss.is_finite() && best_src.is_file() {
        copy_file_atomic(&best_src, &out_path)?;
    } else {
        write_safetensors_atomic(&out_path, &dual.to_safetensors()?)?;
    }
    Ok(out_path)
}
