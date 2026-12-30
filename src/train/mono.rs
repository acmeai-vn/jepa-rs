use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::backend::{Backend, DeviceSpec};
use crate::config::ExperimentConfig;
use crate::error::{AppError, Result};
use crate::io::checkpoint::{
    append_metrics_jsonl, load_checkpoint, load_model_safetensors, save_checkpoint_atomic,
};
use crate::io::json::JsonValue;
use crate::io::qa_pack::load_mono_probe;
use crate::io::safetensors::write_safetensors_atomic;
use crate::losses::cross_entropy::IGNORE_INDEX;
use crate::model::{JEPAReasoner, MonoTalker};
use crate::optim::muon::{HybridOptimizerState, MuonHyperparams};
use crate::optim::schedule::cosine_lr_multiplier;
use crate::rng::ChaCha20Rng;
use crate::train::{
    CheckpointTimer, build_param_group_meta, insert_f64, insert_str, insert_usize, parse_state_f64,
    parse_state_usize, scale_grads_inplace, should_log_step,
};

pub(crate) const BOS_ID: u32 = 1;
pub(crate) const MIN_LR_RATIO: f32 = 0.1;

pub(crate) fn load_filtered_mono_pairs(
    path: &std::path::Path,
    ctx_len: usize,
    latent_steps: usize,
) -> Result<Vec<(Vec<u32>, Vec<i32>)>> {
    let raw_probes = load_mono_probe(path)?;
    let mut pairs: Vec<(Vec<u32>, Vec<i32>)> = Vec::with_capacity(raw_probes.len());
    for rec in raw_probes {
        let mut p_ids: Vec<u32> = rec
            .p_ids
            .into_iter()
            .take(ctx_len)
            .map(|x| x as u32)
            .collect();
        if p_ids.is_empty() {
            p_ids.push(BOS_ID);
        }
        let t_ids: Vec<i32> = rec
            .t_ids
            .into_iter()
            .take(latent_steps)
            .map(|x| x as i32)
            .collect();
        if !t_ids.is_empty() {
            pairs.push((p_ids, t_ids));
        }
    }
    if pairs.is_empty() {
        return Err(AppError::InvalidInput(
            "no valid Mono-Talker probe samples found".to_string(),
        ));
    }
    Ok(pairs)
}

#[derive(Debug, Clone)]
pub struct MonoArgs {
    pub reasoner_ckpt: PathBuf,
    pub mono_probe_path: PathBuf,
    pub ckpt_dir: PathBuf,
    pub device: String,
    pub log_every: usize,
    pub resume: bool,
    pub max_steps: Option<usize>,
    pub weave_profile_out: Option<PathBuf>,
    pub weave_profile_steps: usize,
}

pub fn run_mono<B: Backend>(
    cfg: &ExperimentConfig,
    args: &MonoArgs,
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
    let mut reasoner = JEPAReasoner::new_phase2_sst(&cfg.model, &mut init_rng)?;
    let r_state = load_model_safetensors(&args.reasoner_ckpt)?;
    reasoner.load_safetensors(&r_state)?;

    let mut mono = MonoTalker::new(&cfg.model, &mut init_rng)?;
    let param_names: Vec<String> = mono
        .named_shapes()
        .into_iter()
        .map(|(n, _)| n.to_string())
        .collect();
    let param_name_refs: Vec<&str> = param_names.iter().map(String::as_str).collect();
    let shapes_owned: Vec<(String, Vec<usize>)> = mono
        .named_shapes()
        .into_iter()
        .map(|(n, s)| (n.to_string(), s.to_vec()))
        .collect();
    let shapes_refs: Vec<(&str, &[usize])> = shapes_owned
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();
    let param_lens: Vec<usize> = mono
        .named_params()
        .into_iter()
        .map(|(_, p)| p.len())
        .collect();
    let shape_slices: Vec<&[usize]> = shapes_owned.iter().map(|(_, s)| s.as_slice()).collect();
    let group_meta = build_param_group_meta(&shapes_refs, cfg.train.weight_decay, 1.0, 1.0, 1.0);
    let muon_hp = MuonHyperparams::from_train_config(&cfg.train);
    let mut opt_state = {
        let p_slices: Vec<&[f32]> = mono.named_params().into_iter().map(|(_, p)| p).collect();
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
    if args.resume
        && args
            .ckpt_dir
            .join("latest")
            .join("train_state.json")
            .is_file()
    {
        let ckpt = load_checkpoint(&args.ckpt_dir, "latest")?;
        mono.load_safetensors(&ckpt.model)?;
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

    for step in (start_step + 1)..=total_steps {
        let lr_mult = cosine_lr_multiplier(step, total_steps, cfg.train.warmup_steps, MIN_LR_RATIO);
        let cur_lr = cfg.train.lr * (lr_mult as f64);

        mono.zero_grad();
        let mut accum_loss = 0.0f64;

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
                backend,
                &prefix_padded,
                b,
                p_max,
                &valid_lens,
                &valid_lens,
                &rollout_ks,
                false,
                None,
                false,
                None,
            )?;

            let m_out = mono.forward_bwd(
                backend,
                &r_out.p_rollout,
                b,
                m_steps,
                &targets,
                m_steps,
                None,
            )?;
            accum_loss += (m_out.loss as f64) / (grad_accum as f64);
        }

        {
            let mut pg = mono.named_params_grads_mut();
            let mut params_mut: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
            let mut grads_mut: Vec<&mut [f32]> = Vec::with_capacity(pg.len());
            for (_, _, p, g) in &mut pg {
                params_mut.push(&mut **p);
                grads_mut.push(&mut **g);
            }
            scale_grads_inplace(&mut grads_mut, 1.0 / (grad_accum as f32));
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
            let is_best = accum_loss < best_loss;
            best_loss = best_loss.min(accum_loss);
            let mut state_map = BTreeMap::new();
            insert_str(&mut state_map, "phase", "mono_talker");
            insert_usize(&mut state_map, "step", step);
            insert_f64(&mut state_map, "best_val_loss", best_loss);
            insert_f64(&mut state_map, "train_loss", accum_loss);
            insert_f64(&mut state_map, "lr", cur_lr);
            let state_json = JsonValue::Object(state_map);

            let model_tensors = mono.to_safetensors()?;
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
            println!("[mono] step {step}/{total_steps} loss={accum_loss:.5} lr={cur_lr:.6e}");
        }
    }

    let out_path = args.ckpt_dir.join("mono_talker.safetensors");
    write_safetensors_atomic(&out_path, &mono.to_safetensors()?)?;
    Ok(out_path)
}
