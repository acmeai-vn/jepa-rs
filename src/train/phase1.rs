use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::backend::{Backend, DeviceSpec, GradCheckpointMode};
use crate::config::ExperimentConfig;
use crate::error::{AppError, Result};
use crate::io::checkpoint::{
    append_metrics_jsonl, copy_file_atomic, load_checkpoint, save_checkpoint_atomic,
};
use crate::io::json::JsonValue;
use crate::io::memmap::{MemmapShardDataset, discover_train_shards, discover_val_shards};
use crate::io::safetensors::write_safetensors_atomic;
use crate::model::ReasonerPhase1;
use crate::optim::muon::{HybridOptimizerState, MuonHyperparams};
use crate::optim::schedule::cosine_lr_multiplier;
use crate::rng::ChaCha20Rng;
use crate::train::{
    CheckpointTimer, ShardCursor, build_param_group_meta, insert_f64, insert_str, insert_usize,
    parse_state_f64, parse_state_usize, should_log_step,
};

pub(crate) const MIN_LR_RATIO: f32 = 0.1;

#[derive(Debug, Clone)]
pub struct Phase1Args {
    pub shards_dir: PathBuf,
    pub val_shards_dir: Option<PathBuf>,
    pub ckpt_dir: PathBuf,
    pub device: String,
    pub grad_checkpointing: String,
    pub val_batches: usize,
    pub log_every: usize,
    pub max_steps: Option<usize>,
    pub resume: bool,
    pub weave_profile_out: Option<PathBuf>,
    pub weave_profile_steps: usize,
}

fn evaluate_phase1_val_loss<B: Backend>(
    model: &ReasonerPhase1,
    backend: &B,
    val_ds: &MemmapShardDataset,
    batch_size: usize,
    val_batches: usize,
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
        let (nll, valid) = model.forward_loss_only(backend, &x_batch, &y_batch, cb, ctx_len)?;
        total_nll += nll;
        total_valid += valid;
        start += cb;
    }
    Ok(total_nll / (total_valid.max(1) as f64))
}

pub fn run_phase1<B: Backend>(
    cfg: &ExperimentConfig,
    args: &Phase1Args,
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
    let _ = GradCheckpointMode::parse(&args.grad_checkpointing)?;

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
    let mut model = ReasonerPhase1::new(&cfg.model, &mut init_rng)?;

    let param_names: Vec<String> = model
        .named_shapes()
        .into_iter()
        .map(|(n, _)| n.to_string())
        .collect();
    let param_name_refs: Vec<&str> = param_names.iter().map(String::as_str).collect();
    let shapes_owned: Vec<(String, Vec<usize>)> = model
        .named_shapes()
        .into_iter()
        .map(|(n, s)| (n.to_string(), s.to_vec()))
        .collect();
    let shapes_refs: Vec<(&str, &[usize])> = shapes_owned
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();
    let param_lens: Vec<usize> = model
        .named_params()
        .into_iter()
        .map(|(_, p)| p.len())
        .collect();
    let shape_slices: Vec<&[usize]> = shapes_owned.iter().map(|(_, s)| s.as_slice()).collect();
    let group_meta = build_param_group_meta(&shapes_refs, cfg.train.weight_decay, 1.0, 1.0, 1.0);
    let muon_hp = MuonHyperparams::from_train_config(&cfg.train);
    let mut opt_state = {
        let p_slices: Vec<&[f32]> = model.named_params().into_iter().map(|(_, p)| p).collect();
        HybridOptimizerState::new(
            &shapes_refs,
            &p_slices,
            group_meta.clone(),
            cfg.train.optimizer,
            muon_hp,
        )
    };

    let mut start_step = 0usize;
    let mut best_val_loss = f64::INFINITY;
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

    if has_rust_latest {
        let ckpt = load_checkpoint(&args.ckpt_dir, "latest")?;
        model.load_safetensors(&ckpt.model)?;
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
        best_val_loss = parse_state_f64(&ckpt.state, "best_val_loss", f64::INFINITY);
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

    for step in (start_step + 1)..=total_steps {
        let lr_mult = cosine_lr_multiplier(step, total_steps, cfg.train.warmup_steps, MIN_LR_RATIO);
        let cur_lr = cfg.train.lr * (lr_mult as f64);

        model.zero_grad();
        let mut accum_loss = 0.0f64;
        for _ in 0..grad_accum {
            let (x_batch, y_batch) = shard_cursor.next_xy_batch(&train_ds, batch_size)?;
            let (loss_val, _) =
                model.forward_bwd(backend, &x_batch, &y_batch, batch_size, seq_len, grad_scale)?;
            accum_loss += (loss_val as f64) * (grad_scale as f64);
        }

        {
            let mut pg = model.named_params_grads_mut();
            let mut params_mut: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
            let mut grads_mut: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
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

        let save_now = timer.should_save(step, total_steps);
        let log_now = should_log_step(step, total_steps, args.log_every);
        if save_now {
            let mut state_map = BTreeMap::new();
            insert_str(&mut state_map, "phase", "phase1");
            insert_usize(&mut state_map, "step", step);
            insert_f64(&mut state_map, "train_loss", accum_loss);
            insert_f64(&mut state_map, "lr", cur_lr);
            insert_f64(&mut state_map, "lr_mult", lr_mult as f64);

            let is_best = if run_val {
                let vds = val_ds.as_ref().ok_or_else(|| {
                    AppError::InvalidInput("missing validation dataset".to_string())
                })?;
                let val_loss =
                    evaluate_phase1_val_loss(&model, backend, vds, batch_size, args.val_batches)?;
                let better = val_loss.is_finite() && val_loss < best_val_loss;
                if better {
                    best_val_loss = val_loss;
                }
                insert_f64(&mut state_map, "val_loss", val_loss);
                insert_f64(&mut state_map, "best_val_loss", best_val_loss);
                better
            } else {
                let better = accum_loss.is_finite() && accum_loss < best_val_loss;
                if better {
                    best_val_loss = accum_loss;
                }
                insert_f64(&mut state_map, "best_val_loss", best_val_loss);
                better
            };

            let state_json = JsonValue::Object(state_map);
            let model_tensors = model.to_safetensors()?;
            let opt_tensors = opt_state.to_safetensors(&param_name_refs)?;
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
        if log_now {
            println!("[phase1] step {step}/{total_steps} loss={accum_loss:.5} lr={cur_lr:.6e}");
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
        write_safetensors_atomic(&out_path, &model.to_safetensors()?)?;
    }
    Ok(out_path)
}
