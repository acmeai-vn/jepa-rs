use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use jepa_rs::backend::CpuBackend;
use jepa_rs::config::ExperimentConfig;
use jepa_rs::io::checkpoint::{load_checkpoint, load_warm_resume_weights, save_checkpoint_atomic};
use jepa_rs::io::json::{JsonValue, parse_json};
use jepa_rs::io::qa_pack::{
    JBIN_MAGIC, JBIN_VERSION, KIND_MONO_PROBE, KIND_QA_ALIGN, KIND_QA_DUAL, KIND_QA_SST,
};
use jepa_rs::io::safetensors::{DType, TensorData, read_safetensors, write_safetensors_atomic};
use jepa_rs::model::{DualTalker, JEPAReasoner, MonoTalker};
use jepa_rs::optim::schedule::cosine_lr_multiplier;
use jepa_rs::rng::ChaCha20Rng;
use jepa_rs::train::collapse::compute_collapse_metrics;
use jepa_rs::train::dual::{DualArgs, run_dual};
use jepa_rs::train::mono::{MonoArgs, run_mono};
use jepa_rs::train::phase2::{Phase2Args, run_phase2};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("jepa_rs_t6_{prefix}_{}_{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny_config() -> ExperimentConfig {
    let mut cfg = ExperimentConfig {
        name: "tiny_t6".to_string(),
        tier: "test".to_string(),
        ..ExperimentConfig::default()
    };
    cfg.model.vocab_size = 64;
    cfg.model.ctx_len = 16;
    cfg.model.d_model = 16;
    cfg.model.n_heads = 2;
    cfg.model.d_ff = 32;
    cfg.model.n_layers = 2;
    cfg.model.mono_layers = 1;
    cfg.model.dual_enc_layers = 1;
    cfg.model.dual_dec_layers = 1;
    cfg.model.latent_steps = 4;
    cfg.model.rope_theta = 10000.0;
    cfg.model.norm_eps = 1e-6;
    cfg.model.tie_embeddings = true;

    cfg.train.ema_m_start = 0.5;
    cfg.train.ema_m_end = 0.9;
    cfg.train.cosine_k = 4.0;
    cfg.train.rollout_k_schedule = vec![2, 3];
    cfg.train.parallel_sst_frac = 0.4;
    cfg.train.rollout_loss_weight = 0.65;
    cfg.train.qa_align_frac = 0.5;
    cfg.train.use_vicreg_reg = true;
    cfg.train.lambda_var = 0.4;
    cfg.train.lambda_cov = 0.02;
    cfg.train.lambda_unif = 0.15;
    cfg.train.use_sigreg = true;
    cfg.train.lambda_sigreg = 0.05;
    cfg.train.sigreg_num_slices = 8;
    cfg.train.answer_align_weight = 0.3;
    cfg.train.use_multilayer_latents = false;
    cfg.train.reasoner_lora_rank = 0;
    cfg.train.reasoner_lora_alpha = 8.0;
    cfg.train.reasoner_lora_layers = 1;
    cfg.train.reasoner_lora_lr_scale = 0.5;
    cfg.train.latent_anchor_weight = 0.1;
    cfg.train.context_dropout_p = 0.2;
    cfg.train.batch_size = 4;
    cfg.train.grad_accum_steps = 1;
    cfg.train.lr = 2e-2;
    cfg.train.weight_decay = 0.01;
    cfg.train.warmup_steps = 1;
    cfg.train.max_steps = 8;
    cfg.train.grad_clip = 1.0;
    cfg.train.seed = 1234;
    cfg.train.bf16 = false;
    cfg.train.grad_checkpointing = false;
    cfg.train.checkpoint_every_steps = 2;
    cfg.train.checkpoint_every_minutes = 60;
    cfg
}

fn write_bin_shard(path: &Path, tokens: &[u16]) {
    let mut bytes = Vec::with_capacity(tokens.len() * 2);
    for &t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

fn write_jbin_header(buf: &mut Vec<u8>, kind: u32, num_records: u32) {
    buf.extend_from_slice(JBIN_MAGIC);
    buf.extend_from_slice(&JBIN_VERSION.to_le_bytes());
    buf.extend_from_slice(&kind.to_le_bytes());
    buf.extend_from_slice(&num_records.to_le_bytes());
}

fn write_qa_sst_jbin(path: &Path, records: &[(i16, Vec<u16>)]) {
    let mut buf = Vec::new();
    write_jbin_header(&mut buf, KIND_QA_SST, records.len() as u32);
    for (lat_pos, ids) in records {
        buf.extend_from_slice(&(ids.len() as u16).to_le_bytes());
        buf.extend_from_slice(&lat_pos.to_le_bytes());
        for &id in ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

fn write_qa_align_jbin(path: &Path, records: &[(Vec<u16>, Vec<u16>)]) {
    let mut buf = Vec::new();
    write_jbin_header(&mut buf, KIND_QA_ALIGN, records.len() as u32);
    for (p_ids, a_ids) in records {
        buf.extend_from_slice(&(p_ids.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(a_ids.len() as u16).to_le_bytes());
        for &id in p_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &id in a_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

fn write_mono_probe_jbin(path: &Path, records: &[(Vec<u16>, Vec<u16>)]) {
    let mut buf = Vec::new();
    write_jbin_header(&mut buf, KIND_MONO_PROBE, records.len() as u32);
    for (p_ids, t_ids) in records {
        buf.extend_from_slice(&(p_ids.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(t_ids.len() as u16).to_le_bytes());
        for &id in p_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &id in t_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

type QaDualTestRecord = (Vec<u16>, Vec<u16>, Vec<i32>, u16);

fn write_qa_dual_jbin(path: &Path, records: &[QaDualTestRecord]) {
    let mut buf = Vec::new();
    write_jbin_header(&mut buf, KIND_QA_DUAL, records.len() as u32);
    for (rp_ids, ctx_ids, tgt_ids, prompt_len) in records {
        assert_eq!(ctx_ids.len(), tgt_ids.len());
        buf.extend_from_slice(&(rp_ids.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(ctx_ids.len() as u16).to_le_bytes());
        buf.extend_from_slice(&prompt_len.to_le_bytes());
        for &id in rp_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &id in ctx_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &id in tgt_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

/// Export a synthetic Phase-1 checkpoint matching PyTorch's tied-weight deduplication rule
/// (`lm_head.weight` present, `tok_emb.weight` omitted, `norm_f.weight`).
fn write_synthetic_phase1(path: &Path, cfg: &ExperimentConfig, seed: u64) {
    let mut rng = ChaCha20Rng::new(seed);
    let reasoner = JEPAReasoner::new_phase2_sst(&cfg.model, &mut rng).unwrap();
    let full = reasoner.to_safetensors().unwrap();
    let mut p1 = BTreeMap::new();
    for (k, v) in full {
        if k.starts_with("latent_in_proj.") || k.starts_with("predictor.") {
            continue;
        }
        if k == "tok_emb.weight" {
            p1.insert("lm_head.weight".to_string(), v);
        } else if k == "norm_f.rms_norm.weight" {
            p1.insert("norm_f.weight".to_string(), v);
        } else {
            p1.insert(k, v);
        }
    }
    write_safetensors_atomic(path, &p1).unwrap();
}

fn read_metrics_jsonl(path: &Path) -> Vec<JsonValue> {
    let text = fs::read_to_string(path).unwrap();
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| parse_json(l).unwrap())
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_phase2_mixed_rollout_k0_and_answer_align_decreases_loss() {
    let dir = make_temp_dir("phase2");
    let shards_dir = dir.join("shards");
    fs::create_dir_all(&shards_dir).unwrap();
    let cfg = tiny_config();

    // Repetitive synthetic token pattern so SST loss reliably drops.
    let mut tokens = Vec::new();
    for i in 0..256u16 {
        tokens.push(8 + (i % 8));
    }
    write_bin_shard(&shards_dir.join("train_000.bin"), &tokens);

    let p1_path = dir.join("reasoner_phase1.safetensors");
    write_synthetic_phase1(&p1_path, &cfg, 77);

    // Mix rows: (1) valid <|latent_start|> with tail >= 2 (rollout_k > 0),
    // (2) NO <|latent_start|> (lat_pos = -1, rollout_k == 0),
    // (3) <|latent_start|> with only 1 token left (rollout_k == 0).
    let qa_sst_path = dir.join("qa_sst.jbin");
    write_qa_sst_jbin(
        &qa_sst_path,
        &[
            (3, vec![3, 9, 10, 6, 11, 12, 13, 14, 15, 4]),
            (-1, vec![3, 9, 10, 11, 12, 13, 4]),
            (4, vec![3, 9, 10, 11, 6, 12]),
            (2, vec![3, 8, 6, 9, 10, 11, 12, 4]),
        ],
    );

    let qa_align_path = dir.join("qa_align.jbin");
    write_qa_align_jbin(
        &qa_align_path,
        &[
            (vec![3, 8, 9, 6], vec![10, 11, 12, 13, 14]),
            (vec![3, 10, 6], vec![11, 12, 13]),
            (vec![3, 12, 13, 14, 6], vec![8, 9, 10, 11, 12, 13]),
            (vec![3, 15, 6], vec![9, 10, 11, 12]),
        ],
    );

    let ckpt_dir = dir.join("ckpt_p2");
    let backend = CpuBackend;
    let mut cfg_run = cfg.clone();
    cfg_run.train.checkpoint_every_steps = 1;
    let args = Phase2Args {
        shards_dir: shards_dir.clone(),
        qa_sst_path: Some(qa_sst_path),
        qa_align_path: Some(qa_align_path),
        step_qa_path: None,
        phase1_ckpt: p1_path.clone(),
        ckpt_dir: ckpt_dir.clone(),
        device: "cpu".to_string(),
        grad_checkpointing: "off".to_string(),
        log_every: 1,
        resume: false,
        warm_resume_weights: None,
        rewarmup_steps: 0,
        max_steps: None,
        phase2a_steps: Some(4),
        phase2b_steps: Some(4),
        weave_profile_out: None,
        weave_profile_steps: 1,
    };

    let out_path = run_phase2(&cfg_run, &args, &backend).unwrap();
    assert_eq!(out_path, ckpt_dir.join("reasoner_phase2.safetensors"));
    assert!(out_path.is_file());

    let extra_path = ckpt_dir.join("latest").join("extra_tensors.safetensors");
    assert!(extra_path.is_file());

    // Verify outputs load strictly into JEPAReasoner.
    let mut rng = ChaCha20Rng::new(1);
    let mut online_loaded = JEPAReasoner::new_phase2_sst(&cfg_run.model, &mut rng).unwrap();
    let online_state = read_safetensors(&out_path).unwrap();
    online_loaded.load_safetensors(&online_state).unwrap();

    let mut target_loaded = JEPAReasoner::new_phase2_sst(&cfg_run.model, &mut rng).unwrap();
    let target_state = read_safetensors(&extra_path).unwrap();
    target_loaded.load_safetensors(&target_state).unwrap();

    // Verify initial heads vs EMA target: backbone updated toward online, heads untouched.
    // Mirror phase2.rs initialization order: online uses 1st draw, target uses 2nd draw.
    let mut init_rng = ChaCha20Rng::new(cfg_run.train.seed);
    let _online_init = JEPAReasoner::new_phase2_sst(&cfg_run.model, &mut init_rng).unwrap();
    let mut init_reasoner = JEPAReasoner::new_phase2_sst(&cfg_run.model, &mut init_rng).unwrap();
    let p1_state = read_safetensors(&p1_path).unwrap();
    init_reasoner.load_phase1_state_dict(&p1_state).unwrap();
    let init_state = init_reasoner.to_safetensors().unwrap();

    let backbone_diff_tgt_vs_init = max_abs_diff(
        &target_state["blocks.0.attn.q_proj.weight"]
            .to_f32_vec()
            .unwrap(),
        &init_state["blocks.0.attn.q_proj.weight"]
            .to_f32_vec()
            .unwrap(),
    );
    assert!(
        backbone_diff_tgt_vs_init > 1e-6,
        "EMA target backbone should have updated from init"
    );
    let backbone_diff_tgt_vs_online = max_abs_diff(
        &target_state["blocks.0.attn.q_proj.weight"]
            .to_f32_vec()
            .unwrap(),
        &online_state["blocks.0.attn.q_proj.weight"]
            .to_f32_vec()
            .unwrap(),
    );
    assert!(
        backbone_diff_tgt_vs_online > 1e-6,
        "EMA target backbone should lag online (momentum < 1)"
    );

    // Heads MUST remain identical to initial target (skipped by EMA).
    let pred_diff = max_abs_diff(
        &target_state["predictor.fc1.weight"].to_f32_vec().unwrap(),
        &init_state["predictor.fc1.weight"].to_f32_vec().unwrap(),
    );
    assert!(
        pred_diff == 0.0,
        "EMA must NOT update predictor.fc1.weight, got diff={pred_diff}"
    );
    let in_proj_diff = max_abs_diff(
        &target_state["latent_in_proj.proj.weight"]
            .to_f32_vec()
            .unwrap(),
        &init_state["latent_in_proj.proj.weight"]
            .to_f32_vec()
            .unwrap(),
    );
    assert!(
        in_proj_diff == 0.0,
        "EMA must NOT update latent_in_proj.proj.weight, got diff={in_proj_diff}"
    );

    // Check metrics.jsonl records: finite values, both phase2a and phase2b present, collapse metrics present.
    let metrics = read_metrics_jsonl(&ckpt_dir.join("metrics.jsonl"));
    assert_eq!(metrics.len(), 8);
    let mut saw_p2a = false;
    let mut saw_p2b = false;
    for rec in &metrics {
        let phase = rec.get("phase").and_then(JsonValue::as_str).unwrap();
        if phase == "phase2a" {
            saw_p2a = true;
        }
        if phase == "phase2b" {
            saw_p2b = true;
        }
        let loss = rec.get("train_loss").and_then(JsonValue::as_f64).unwrap();
        assert!(loss.is_finite(), "non-finite train_loss: {loss}");
        let std_d = rec.get("std_per_dim").and_then(JsonValue::as_f64).unwrap();
        let cos_p = rec
            .get("avg_pairwise_cos")
            .and_then(JsonValue::as_f64)
            .unwrap();
        let eff_r = rec
            .get("effective_rank")
            .and_then(JsonValue::as_f64)
            .unwrap();
        assert!(std_d.is_finite() && cos_p.is_finite() && eff_r.is_finite());
    }
    assert!(saw_p2a && saw_p2b);

    // Verify loss decreased in Phase 2b mixed batch run (step 5 vs step 8).
    let loss_p2b_start = metrics[4]
        .get("train_loss")
        .and_then(JsonValue::as_f64)
        .unwrap();
    let loss_p2b_end = metrics[7]
        .get("train_loss")
        .and_then(JsonValue::as_f64)
        .unwrap();
    assert!(
        loss_p2b_end < loss_p2b_start,
        "expected Phase 2b loss to decrease: start={loss_p2b_start}, end={loss_p2b_end}"
    );

    // Also sanity-check standalone collapse metrics helper.
    let z = vec![
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let cm = compute_collapse_metrics(&z, 4, 4).unwrap();
    assert!(
        (cm.effective_rank - 4.0).abs() < 1e-4,
        "expected rank 4, got {}",
        cm.effective_rank
    );
    assert!(cm.avg_pairwise_cos.abs() < 1e-4);
    assert!(!cm.collapsed_warning);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_mono_and_dual_with_lora_and_val_early_stop() {
    let dir = make_temp_dir("mono_dual");
    let shards_dir = dir.join("shards");
    fs::create_dir_all(&shards_dir).unwrap();

    let mut cfg = tiny_config();
    cfg.train.use_multilayer_latents = true;
    cfg.train.reasoner_lora_rank = 4;
    cfg.train.reasoner_lora_alpha = 8.0;
    cfg.train.reasoner_lora_layers = 1;
    cfg.train.reasoner_lora_lr_scale = 0.5;
    cfg.train.latent_anchor_weight = 0.1;
    cfg.train.checkpoint_every_steps = 2;

    let tokens: Vec<u16> = (0..256u16).map(|i| 8 + (i % 16)).collect();
    write_bin_shard(&shards_dir.join("train_000.bin"), &tokens);

    let p1_path = dir.join("reasoner_phase1.safetensors");
    write_synthetic_phase1(&p1_path, &cfg, 55);

    // Build a full Phase-2 reasoner checkpoint to feed Mono and Dual.
    let p2_path = dir.join("reasoner_phase2.safetensors");
    let mut r_init = JEPAReasoner::new_phase2_sst(&cfg.model, &mut ChaCha20Rng::new(99)).unwrap();
    r_init
        .load_phase1_state_dict(&read_safetensors(&p1_path).unwrap())
        .unwrap();
    let p2_orig = r_init.to_safetensors().unwrap();
    write_safetensors_atomic(&p2_path, &p2_orig).unwrap();

    // 1. Run Mono-Talker (4 steps, varying prefix lengths).
    let mono_probe_path = dir.join("mono_probe.jbin");
    write_mono_probe_jbin(
        &mono_probe_path,
        &[
            (vec![3, 8, 9, 10], vec![11, 12, 13, 14]),
            (vec![3, 12, 13], vec![14, 15]),
            (vec![3, 9, 10, 11, 12], vec![13, 14, 15]),
            (vec![3, 15, 14, 13, 12, 11], vec![8, 9, 10, 11]),
        ],
    );
    let mono_ckpt_dir = dir.join("ckpt_mono");
    let backend = CpuBackend;
    let mono_out = run_mono(
        &cfg,
        &MonoArgs {
            reasoner_ckpt: p2_path.clone(),
            mono_probe_path,
            ckpt_dir: mono_ckpt_dir.clone(),
            device: "cpu".to_string(),
            log_every: 2,
            resume: false,
            max_steps: Some(4),
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert!(mono_out.is_file());
    let mono_state = read_safetensors(&mono_out).unwrap();
    assert!(!mono_state.contains_key("tok_emb.weight"));
    let mut mono_loaded = MonoTalker::new(&cfg.model, &mut ChaCha20Rng::new(2)).unwrap();
    mono_loaded.load_safetensors(&mono_state).unwrap();

    // 2. Run Dual-Talker (Stage 3a 2 steps -> resume to 4 steps + Stage 3b 4 steps, eval_every=2).
    // Include one ALL-IGNORE (-100) row to pin empty-target batch safety.
    let qa_train_path = dir.join("qa_train.jbin");
    write_qa_dual_jbin(
        &qa_train_path,
        &[
            (
                vec![3, 8, 9, 6],
                vec![3, 8, 9, 10, 11],
                vec![-100, -100, 10, 11, 2],
                3,
            ),
            (
                vec![3, 10, 6],
                vec![3, 10, 12, 13],
                vec![-100, 12, 13, 2],
                2,
            ),
            (
                vec![3, 11, 12, 13, 6],
                vec![3, 11, 12, 13],
                vec![-100, -100, -100, -100],
                4,
            ),
            (
                vec![3, 14, 6],
                vec![3, 14, 15, 8, 9, 10],
                vec![-100, 15, 8, 9, 10, 2],
                2,
            ),
        ],
    );
    let qa_val_path = dir.join("qa_val.jbin");
    write_qa_dual_jbin(
        &qa_val_path,
        &[
            (
                vec![3, 9, 10, 6],
                vec![3, 9, 10, 11, 12],
                vec![-100, -100, 11, 12, 2],
                3,
            ),
            (
                vec![3, 12, 6],
                vec![3, 12, 13, 14],
                vec![-100, 13, 14, 2],
                2,
            ),
        ],
    );

    let dual_ckpt_dir = dir.join("ckpt_dual");
    let _ = run_dual(
        &cfg,
        &DualArgs {
            shards_dir: shards_dir.clone(),
            qa_train_path: qa_train_path.clone(),
            qa_val_path: qa_val_path.clone(),
            phase1_ckpt: p1_path.clone(),
            reasoner_ckpt: p2_path.clone(),
            ckpt_dir: dual_ckpt_dir.clone(),
            stage3a_steps: Some(2),
            stage3b_steps: Some(0),
            eval_every: 2,
            label_smoothing: 0.05,
            grad_checkpointing: "off".to_string(),
            device: "cpu".to_string(),
            log_every: 2,
            resume: false,
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert!(
        dual_ckpt_dir
            .join("latest")
            .join("optimizer.safetensors")
            .is_file()
    );

    // Resume into full 4 + 4 run.
    let dual_out = run_dual(
        &cfg,
        &DualArgs {
            shards_dir,
            qa_train_path,
            qa_val_path,
            phase1_ckpt: p1_path,
            reasoner_ckpt: p2_path,
            ckpt_dir: dual_ckpt_dir.clone(),
            stage3a_steps: Some(4),
            stage3b_steps: Some(4),
            eval_every: 2,
            label_smoothing: 0.05,
            grad_checkpointing: "off".to_string(),
            device: "cpu".to_string(),
            log_every: 2,
            resume: true,
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert!(dual_out.is_file());

    // Verify tied-weight rule: dual_talker.safetensors omits tok_emb.weight, keeps lm_head.weight.
    let dual_state = read_safetensors(&dual_out).unwrap();
    assert!(
        !dual_state.contains_key("tok_emb.weight"),
        "dual_talker.safetensors must omit tok_emb.weight when tie_embeddings=true"
    );
    assert!(dual_state.contains_key("lm_head.weight"));
    let mut dual_loaded = DualTalker::new(&cfg.model, &mut ChaCha20Rng::new(3)).unwrap();
    dual_loaded.load_safetensors(&dual_state).unwrap();

    // Verify reasoner_adapted.safetensors merged cleanly without lora_ keys.
    let adapted_path = dual_ckpt_dir.join("reasoner_adapted.safetensors");
    assert!(adapted_path.is_file());
    let adapted_state = read_safetensors(&adapted_path).unwrap();
    for key in adapted_state.keys() {
        assert!(
            !key.contains("lora_"),
            "unexpected lora_ key in adapted reasoner: {key}"
        );
    }
    let mut adapted_loaded =
        JEPAReasoner::new_phase2_sst(&cfg.model, &mut ChaCha20Rng::new(4)).unwrap();
    adapted_loaded.load_safetensors(&adapted_state).unwrap();

    // Top layer (blocks.1) was LoRA-injected and should differ; bottom layer (blocks.0) untouched.
    let blk0_diff = max_abs_diff(
        &adapted_state["blocks.0.attn.q_proj.weight"]
            .to_f32_vec()
            .unwrap(),
        &p2_orig["blocks.0.attn.q_proj.weight"].to_f32_vec().unwrap(),
    );
    assert_eq!(
        blk0_diff, 0.0,
        "blocks.0 must remain unchanged with top_n_layers=1"
    );
    let blk1_diff = max_abs_diff(
        &adapted_state["blocks.1.attn.q_proj.weight"]
            .to_f32_vec()
            .unwrap(),
        &p2_orig["blocks.1.attn.q_proj.weight"].to_f32_vec().unwrap(),
    );
    let pred_diff = max_abs_diff(
        &adapted_state["predictor.fc2.weight"].to_f32_vec().unwrap(),
        &p2_orig["predictor.fc2.weight"].to_f32_vec().unwrap(),
    );
    assert!(
        blk1_diff > 0.0 || pred_diff > 0.0,
        "expected merged LoRA to update blocks.1 or predictor weights"
    );

    // Verify best_val/extra_tensors.safetensors holds LoRA weights and val_loss was logged.
    let best_extra = read_safetensors(
        &dual_ckpt_dir
            .join("best_val")
            .join("extra_tensors.safetensors"),
    )
    .unwrap();
    assert!(best_extra.keys().any(|k| k.contains("lora_a")));
    assert!(best_extra.keys().any(|k| k.contains("lora_b")));

    let latest_state = parse_json(
        &fs::read_to_string(dual_ckpt_dir.join("latest").join("train_state.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        latest_state.get("step").and_then(JsonValue::as_f64),
        Some(8.0)
    );
    assert!(
        latest_state
            .get("val_loss")
            .and_then(JsonValue::as_f64)
            .unwrap()
            .is_finite()
    );
    assert!(
        latest_state
            .get("best_s3b_val_loss")
            .and_then(JsonValue::as_f64)
            .unwrap()
            .is_finite()
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_checkpoint_rotation_stale_tmp_and_warm_resume() {
    let dir = make_temp_dir("ckpt_warm_resume");
    let ckpt_dir = dir.join("ckpt");
    fs::create_dir_all(ckpt_dir.join("latest")).unwrap();
    fs::create_dir_all(ckpt_dir.join("step_10")).unwrap();
    fs::write(ckpt_dir.join("step_10").join("train_state.json"), "{}").unwrap();
    fs::write(
        ckpt_dir.join("latest").join(".model.safetensors.123.tmp"),
        b"stale",
    )
    .unwrap();
    fs::write(ckpt_dir.join(".model.safetensors.999.tmp"), b"stale").unwrap();

    let mut model_t = BTreeMap::new();
    model_t.insert(
        "w".to_string(),
        TensorData::from_f32(vec![2, 2], &[1.0, 2.0, 3.0, 4.0], DType::F32).unwrap(),
    );
    let mut opt_t = BTreeMap::new();
    opt_t.insert(
        "w.m".to_string(),
        TensorData::from_f32(vec![4], &[0.1, 0.2, 0.3, 0.4], DType::F32).unwrap(),
    );
    let mut extra_t = BTreeMap::new();
    extra_t.insert(
        "e".to_string(),
        TensorData::from_f32(vec![2], &[5.0, 6.0], DType::F32).unwrap(),
    );
    let mut state_map = BTreeMap::new();
    state_map.insert("step".to_string(), JsonValue::Number(12.0));
    state_map.insert("best_val_loss".to_string(), JsonValue::Number(1.25));
    let state_json = JsonValue::Object(state_map);

    save_checkpoint_atomic(
        &ckpt_dir,
        "latest",
        &model_t,
        Some(&opt_t),
        Some(&extra_t),
        &state_json,
        true,
    )
    .unwrap();
    save_checkpoint_atomic(
        &ckpt_dir,
        "best_val",
        &model_t,
        Some(&opt_t),
        Some(&extra_t),
        &state_json,
        true,
    )
    .unwrap();

    let mut entries: Vec<String> = fs::read_dir(&ckpt_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    entries.sort();
    assert_eq!(entries, vec!["best_val".to_string(), "latest".to_string()]);
    assert!(
        !ckpt_dir
            .join("latest")
            .join(".model.safetensors.123.tmp")
            .exists()
    );

    let loaded = load_checkpoint(&ckpt_dir, "latest").unwrap();
    assert_eq!(
        loaded.model["w"].to_f32_vec().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        loaded.optimizer.unwrap()["w.m"].to_f32_vec().unwrap(),
        vec![0.1, 0.2, 0.3, 0.4]
    );
    assert_eq!(
        loaded.extra.unwrap()["e"].to_f32_vec().unwrap(),
        vec![5.0, 6.0]
    );
    assert_eq!(
        loaded.state.get("step").and_then(JsonValue::as_f64),
        Some(12.0)
    );

    // Create synthetic Python-style latest/ directory (no optimizer.safetensors, step=40, best_val_loss=2.5).
    let cfg = tiny_config();
    let shards_dir = dir.join("shards");
    fs::create_dir_all(&shards_dir).unwrap();
    let tokens: Vec<u16> = (0..128u16).map(|i| 8 + (i % 8)).collect();
    write_bin_shard(&shards_dir.join("train_000.bin"), &tokens);

    let p1_path = dir.join("reasoner_phase1.safetensors");
    write_synthetic_phase1(&p1_path, &cfg, 19);

    let mut r = JEPAReasoner::new_phase2_sst(&cfg.model, &mut ChaCha20Rng::new(21)).unwrap();
    r.load_phase1_state_dict(&read_safetensors(&p1_path).unwrap())
        .unwrap();
    let py_tensors = r.to_safetensors().unwrap();
    // Negate target's norm_f.rms_norm.weight so initial cosine ~ -1 and train_loss ~ 8 > 2.5.
    let mut py_target_tensors = py_tensors.clone();
    let neg_norm: Vec<f32> = py_target_tensors["norm_f.rms_norm.weight"]
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|v| -v)
        .collect();
    py_target_tensors.insert(
        "norm_f.rms_norm.weight".to_string(),
        TensorData::from_f32(vec![cfg.model.d_model], &neg_norm, DType::F32).unwrap(),
    );

    let py_latest = dir.join("py_latest");
    fs::create_dir_all(&py_latest).unwrap();
    write_safetensors_atomic(&py_latest.join("model.safetensors"), &py_tensors).unwrap();
    write_safetensors_atomic(
        &py_latest.join("extra_tensors.safetensors"),
        &py_target_tensors,
    )
    .unwrap();
    fs::write(
        py_latest.join("train_state.json"),
        r#"{"phase":"phase2a","step":40,"ema_step":40,"best_val_loss":2.5}"#,
    )
    .unwrap();

    let warm = load_warm_resume_weights(&py_latest).unwrap();
    assert_eq!(warm.step, 40);
    assert_eq!(warm.ema_step, 40);
    assert_eq!(warm.best_val_loss, 2.5);
    assert!(warm.extra.is_some());

    // Run warm-resume for 3 steps (41, 42, 43) with rewarmup_steps = 50 and higher best_val_loss preservation check.
    let warm_ckpt_dir = dir.join("warm_ckpt");
    let mut cfg_warm = cfg.clone();
    cfg_warm.train.checkpoint_every_steps = 1;
    cfg_warm.train.warmup_steps = 5;
    // Set cosine_k huge or verify preservation: use best_val_loss = 2.5 vs huge loss (cosine_k = 4 -> max loss ~ 8).
    let backend = CpuBackend;
    let _ = run_phase2(
        &cfg_warm,
        &Phase2Args {
            shards_dir,
            qa_sst_path: None,
            qa_align_path: None,
            step_qa_path: None,
            phase1_ckpt: p1_path,
            ckpt_dir: warm_ckpt_dir.clone(),
            device: "cpu".to_string(),
            grad_checkpointing: "off".to_string(),
            log_every: 1,
            resume: false,
            warm_resume_weights: Some(py_latest),
            rewarmup_steps: 50,
            max_steps: None,
            phase2a_steps: Some(43),
            phase2b_steps: Some(0),
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();

    let metrics = read_metrics_jsonl(&warm_ckpt_dir.join("metrics.jsonl"));
    assert_eq!(metrics.len(), 3);
    let step_41 = &metrics[0];
    let step_42 = &metrics[1];
    let step_43 = &metrics[2];
    assert_eq!(step_41.get("step").and_then(JsonValue::as_f64), Some(41.0));
    assert_eq!(step_42.get("step").and_then(JsonValue::as_f64), Some(42.0));
    assert_eq!(step_43.get("step").and_then(JsonValue::as_f64), Some(43.0));

    // Verify LR multiplier ramps linearly over 50 steps starting near 0.
    let base_41 = cosine_lr_multiplier(41, 43, 5, 0.1) as f64;
    let base_42 = cosine_lr_multiplier(42, 43, 5, 0.1) as f64;
    let base_43 = cosine_lr_multiplier(43, 43, 5, 0.1) as f64;
    let mult_41 = step_41.get("lr_mult").and_then(JsonValue::as_f64).unwrap();
    let mult_42 = step_42.get("lr_mult").and_then(JsonValue::as_f64).unwrap();
    let mult_43 = step_43.get("lr_mult").and_then(JsonValue::as_f64).unwrap();
    assert!(
        (mult_41 - base_41 * (1.0 / 50.0)).abs() < 1e-6,
        "mult_41={mult_41}"
    );
    assert!(
        (mult_42 - base_42 * (2.0 / 50.0)).abs() < 1e-6,
        "mult_42={mult_42}"
    );
    assert!(
        (mult_43 - base_43 * (3.0 / 50.0)).abs() < 1e-6,
        "mult_43={mult_43}"
    );
    assert!(mult_41 < mult_42 && mult_42 < mult_43);

    // Verify best_val_loss = 2.5 from Python train_state.json was preserved (loss > 2.5 with cosine_k=4).
    let best_after = step_41
        .get("best_val_loss")
        .and_then(JsonValue::as_f64)
        .unwrap();
    assert_eq!(
        best_after, 2.5,
        "expected best_val_loss 2.5 preserved, got {best_after}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_phase2_resume_guard_rejects_latest_without_optimizer() {
    let dir = make_temp_dir("phase2_resume_guard");
    let cfg = tiny_config();
    let shards_dir = dir.join("shards");
    fs::create_dir_all(&shards_dir).unwrap();
    let tokens: Vec<u16> = (0..128u16).map(|i| 8 + (i % 8)).collect();
    write_bin_shard(&shards_dir.join("train_000.bin"), &tokens);

    let p1_path = dir.join("reasoner_phase1.safetensors");
    write_synthetic_phase1(&p1_path, &cfg, 29);

    let ckpt_dir = dir.join("ckpt");
    let latest_dir = ckpt_dir.join("latest");
    fs::create_dir_all(&latest_dir).unwrap();
    let state_json = r#"{"phase":"phase2a","step":40,"ema_step":40,"best_val_loss":2.5}"#;
    fs::write(latest_dir.join("train_state.json"), state_json).unwrap();
    let sentinel_path = latest_dir.join("model.safetensors");
    fs::write(&sentinel_path, b"sentinel-python-weights").unwrap();

    let backend = CpuBackend;
    let err = run_phase2(
        &cfg,
        &Phase2Args {
            shards_dir,
            qa_sst_path: None,
            qa_align_path: None,
            step_qa_path: None,
            phase1_ckpt: p1_path,
            ckpt_dir: ckpt_dir.clone(),
            device: "cpu".to_string(),
            grad_checkpointing: "off".to_string(),
            log_every: 1,
            resume: true,
            warm_resume_weights: None,
            rewarmup_steps: 0,
            max_steps: Some(2),
            phase2a_steps: Some(2),
            phase2b_steps: Some(0),
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .expect_err("expected resume guard error when latest/train_state.json exists without optimizer.safetensors");

    let msg = err.to_string();
    assert!(
        msg.contains("--warm-resume-weights"),
        "expected error message to instruct --warm-resume-weights, got: {msg}"
    );
    assert_eq!(
        fs::read_to_string(latest_dir.join("train_state.json")).unwrap(),
        state_json
    );
    assert_eq!(
        fs::read(&sentinel_path).unwrap(),
        b"sentinel-python-weights"
    );
    assert!(!latest_dir.join("optimizer.safetensors").exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v3_1_configs_param_groups_freeze_and_cpu_loops() {
    use jepa_rs::config::parse_config_str;
    use jepa_rs::train::{build_param_group_meta_with_base, resolve_stage3a_freeze_steps};

    let smoke_v3_1 = concat!(
        "name: smoke_v3_1\n",
        "tier: smoke\n",
        "model:\n",
        "  dual_dec_layers: 8\n",
        "train:\n",
        "  phase2b_replay_frac: 0.30\n",
        "  stage3a_freeze_frac: 0.25\n",
        "  dual_decoder_lr_scale: 0.25\n",
        "  use_vicreg_reg: true\n",
        "  use_sigreg: true\n",
        "  lambda_sigreg: 1.5\n",
    );
    let lab_v3_1 = concat!(
        "name: lab_v3_1\n",
        "tier: lab\n",
        "model:\n",
        "  dual_dec_layers: 12\n",
        "train:\n",
        "  phase2b_replay_frac: 0.30\n",
        "  stage3a_freeze_frac: 0.25\n",
        "  dual_decoder_lr_scale: 0.25\n",
        "  use_vicreg_reg: true\n",
        "  use_sigreg: true\n",
        "  lambda_sigreg: 1.5\n",
    );
    for (yaml, expected_dec_layers) in [(smoke_v3_1, 8usize), (lab_v3_1, 12usize)] {
        let loaded = parse_config_str(yaml).unwrap();
        assert!(loaded.data.is_none());
        assert_eq!(loaded.model.dual_dec_layers, expected_dec_layers);
        assert!((loaded.train.phase2b_replay_frac - 0.30).abs() < 1e-9);
        assert!((loaded.train.stage3a_freeze_frac - 0.25).abs() < 1e-9);
        assert!((loaded.train.dual_decoder_lr_scale - 0.25).abs() < 1e-9);
        assert!(loaded.train.use_vicreg_reg);
        assert!(loaded.train.use_sigreg);
        assert!((loaded.train.lambda_sigreg - 1.5).abs() < 1e-9);
    }

    assert_eq!(resolve_stage3a_freeze_steps(16000, 0.25), 4000);
    assert_eq!(resolve_stage3a_freeze_steps(4, 0.10), 1);
    assert_eq!(resolve_stage3a_freeze_steps(16000, 0.0), 0);

    let meta = build_param_group_meta_with_base(
        &[
            ("tok_emb.weight", &[128, 32]),
            ("decoder_blocks.0.self_attn.q_proj.weight", &[32, 32]),
            ("decoder_blocks.0.cross_attn.q_proj.weight", &[32, 32]),
            ("latent_encoder.norm.weight", &[32]),
        ],
        0.1,
        0.25,
        1.0,
        1.0,
        2.5,
    );
    assert!((meta[0].lr_scale - 0.25).abs() < 1e-6);
    assert!((meta[1].lr_scale - 0.25).abs() < 1e-6);
    assert!((meta[2].lr_scale - 2.5).abs() < 1e-6);
    assert!((meta[3].lr_scale - 2.5).abs() < 1e-6);

    let dir = make_temp_dir("v3_1_cpu");
    let shards_dir = dir.join("shards");
    fs::create_dir_all(&shards_dir).unwrap();
    let tokens: Vec<u16> = (0..256u16).map(|i| 8 + (i % 16)).collect();
    write_bin_shard(&shards_dir.join("train_000.bin"), &tokens);

    let mut cfg = tiny_config();
    cfg.train.use_vicreg_reg = true;
    cfg.train.lambda_var = 0.35;
    cfg.train.lambda_cov = 0.02;
    cfg.train.lambda_unif = 0.15;
    cfg.train.use_sigreg = true;
    cfg.train.lambda_sigreg = 1.5;
    cfg.train.sigreg_num_slices = 16;
    cfg.train.phase2b_replay_frac = 0.30;
    cfg.train.answer_align_weight = 0.40;
    cfg.train.stage3a_freeze_frac = 0.25;
    cfg.train.dual_decoder_lr_scale = 0.25;
    cfg.train.use_multilayer_latents = true;
    cfg.train.reasoner_lora_rank = 4;
    cfg.train.reasoner_lora_alpha = 8.0;
    cfg.train.reasoner_lora_layers = 1;
    cfg.train.reasoner_lora_lr_scale = 1.5;
    cfg.train.latent_anchor_weight = 0.02;
    cfg.train.checkpoint_every_steps = 2;

    let p1_path = dir.join("reasoner_phase1.safetensors");
    write_synthetic_phase1(&p1_path, &cfg, 77);
    let qa_sst_path = dir.join("qa_sst.jbin");
    write_qa_sst_jbin(
        &qa_sst_path,
        &[
            (3, vec![3, 8, 9, 6, 10, 11, 12, 13, 14, 15]),
            (3, vec![3, 12, 13, 6, 14, 15, 8, 9, 10]),
        ],
    );
    let qa_align_path = dir.join("qa_align.jbin");
    write_qa_align_jbin(
        &qa_align_path,
        &[
            (vec![3, 8, 9, 6], vec![10, 11, 12, 13]),
            (vec![3, 12, 13, 6], vec![14, 15, 8, 9]),
        ],
    );
    let backend = CpuBackend;
    let p2_out = run_phase2(
        &cfg,
        &Phase2Args {
            shards_dir: shards_dir.clone(),
            qa_sst_path: Some(qa_sst_path),
            qa_align_path: Some(qa_align_path),
            step_qa_path: None,
            phase1_ckpt: p1_path.clone(),
            ckpt_dir: dir.join("ckpt_p2"),
            device: "cpu".to_string(),
            grad_checkpointing: "off".to_string(),
            log_every: 1,
            resume: false,
            warm_resume_weights: None,
            rewarmup_steps: 0,
            max_steps: Some(4),
            phase2a_steps: Some(2),
            phase2b_steps: Some(2),
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert!(p2_out.is_file());

    let qa_train_path = dir.join("qa_train.jbin");
    write_qa_dual_jbin(
        &qa_train_path,
        &[
            (
                vec![3, 8, 9, 6],
                vec![3, 8, 9, 10, 11],
                vec![-100, -100, 10, 11, 2],
                3,
            ),
            (
                vec![3, 10, 6],
                vec![3, 10, 12, 13],
                vec![-100, 12, 13, 2],
                2,
            ),
        ],
    );
    let qa_val_path = dir.join("qa_val.jbin");
    write_qa_dual_jbin(
        &qa_val_path,
        &[(vec![3, 8, 6], vec![3, 8, 14, 15], vec![-100, 14, 15, 2], 2)],
    );
    let dual_out = run_dual(
        &cfg,
        &DualArgs {
            shards_dir,
            qa_train_path,
            qa_val_path,
            phase1_ckpt: p1_path,
            reasoner_ckpt: p2_out,
            ckpt_dir: dir.join("ckpt_dual"),
            stage3a_steps: Some(4),
            stage3b_steps: Some(2),
            eval_every: 1,
            label_smoothing: 0.05,
            grad_checkpointing: "off".to_string(),
            device: "cpu".to_string(),
            log_every: 1,
            resume: false,
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert!(dual_out.is_file());
    assert!(
        dir.join("ckpt_dual")
            .join("reasoner_adapted.safetensors")
            .is_file()
    );

    let _ = fs::remove_dir_all(&dir);
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        Self(make_temp_dir(prefix))
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn test_full_4stage_pipeline_phase1_to_dual_and_partial_val_resume() {
    use jepa_rs::train::phase1::{Phase1Args, run_phase1};

    let guard = TempDirGuard::new("full_4stage");
    let dir = guard.path();
    let shards_dir = dir.join("shards");
    fs::create_dir_all(&shards_dir).unwrap();

    let mut cfg = tiny_config();
    cfg.train.batch_size = 4;
    cfg.train.grad_accum_steps = 1;
    cfg.train.checkpoint_every_steps = 1;
    cfg.train.use_multilayer_latents = true;
    cfg.train.reasoner_lora_rank = 4;
    cfg.train.reasoner_lora_alpha = 8.0;
    cfg.train.reasoner_lora_layers = 1;
    cfg.train.reasoner_lora_lr_scale = 0.5;
    cfg.train.latent_anchor_weight = 0.05;

    let train_tokens: Vec<u16> = (0..256u16).map(|i| 8 + (i % 16)).collect();
    write_bin_shard(&shards_dir.join("train_000.bin"), &train_tokens);
    // Tiny val shard: 33 tokens with ctx_len=16 -> 2 windows (< batch_size=4, Review Focus #2).
    let val_tokens: Vec<u16> = (0..33u16).map(|i| 8 + (i % 16)).collect();
    write_bin_shard(&shards_dir.join("val_000.bin"), &val_tokens);

    let backend = CpuBackend;
    let p1_ckpt_dir = dir.join("ckpt_p1");

    // 1. Run Phase 1 for 2 steps.
    let p1_out_2 = run_phase1(
        &cfg,
        &Phase1Args {
            shards_dir: shards_dir.clone(),
            val_shards_dir: None,
            ckpt_dir: p1_ckpt_dir.clone(),
            device: "cpu".to_string(),
            grad_checkpointing: "off".to_string(),
            val_batches: 5,
            log_every: 1,
            max_steps: Some(2),
            resume: false,
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert_eq!(p1_out_2, p1_ckpt_dir.join("reasoner_phase1.safetensors"));
    assert!(p1_out_2.is_file());
    assert!(
        p1_ckpt_dir
            .join("latest")
            .join("optimizer.safetensors")
            .is_file()
    );
    assert!(
        p1_ckpt_dir
            .join("best_val")
            .join("model.safetensors")
            .is_file()
    );

    let p1_sd = read_safetensors(&p1_out_2).unwrap();
    assert!(p1_sd.contains_key("lm_head.weight"));
    assert!(p1_sd.contains_key("norm_f.weight"));
    assert!(!p1_sd.contains_key("tok_emb.weight"));

    let metrics_2 = read_metrics_jsonl(&p1_ckpt_dir.join("metrics.jsonl"));
    assert_eq!(metrics_2.len(), 2);
    for rec in &metrics_2 {
        let vl = rec.get("val_loss").and_then(JsonValue::as_f64).unwrap();
        assert!(
            vl.is_finite(),
            "expected finite partial-tail val_loss, got {vl}"
        );
    }
    let state_2 = parse_json(
        &fs::read_to_string(p1_ckpt_dir.join("latest").join("train_state.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(state_2.get("step").and_then(JsonValue::as_f64), Some(2.0));

    // 2. Resume Phase 1 from step 2 -> 4.
    let p1_out = run_phase1(
        &cfg,
        &Phase1Args {
            shards_dir: shards_dir.clone(),
            val_shards_dir: None,
            ckpt_dir: p1_ckpt_dir.clone(),
            device: "cpu".to_string(),
            grad_checkpointing: "off".to_string(),
            val_batches: 5,
            log_every: 1,
            max_steps: Some(4),
            resume: true,
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert!(p1_out.is_file());
    let state_4 = parse_json(
        &fs::read_to_string(p1_ckpt_dir.join("latest").join("train_state.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(state_4.get("step").and_then(JsonValue::as_f64), Some(4.0));
    let metrics_4 = read_metrics_jsonl(&p1_ckpt_dir.join("metrics.jsonl"));
    assert_eq!(metrics_4.len(), 4);
    assert_eq!(
        metrics_4[2].get("step").and_then(JsonValue::as_f64),
        Some(3.0)
    );
    assert_eq!(
        metrics_4[3].get("step").and_then(JsonValue::as_f64),
        Some(4.0)
    );
    for rec in &metrics_4 {
        let vl = rec.get("val_loss").and_then(JsonValue::as_f64).unwrap();
        assert!(
            vl.is_finite(),
            "expected finite val_loss after resume, got {vl}"
        );
    }

    // Resuming when total_steps == start_step is a safe no-op export.
    let p1_noop = run_phase1(
        &cfg,
        &Phase1Args {
            shards_dir: shards_dir.clone(),
            val_shards_dir: None,
            ckpt_dir: p1_ckpt_dir.clone(),
            device: "cpu".to_string(),
            grad_checkpointing: "off".to_string(),
            val_batches: 5,
            log_every: 1,
            max_steps: Some(4),
            resume: true,
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert!(p1_noop.is_file());

    // 3. Feed reasoner_phase1.safetensors into Phase 2 -> Mono -> Dual.
    let qa_sst_path = dir.join("qa_sst.jbin");
    write_qa_sst_jbin(
        &qa_sst_path,
        &[
            (3, vec![3, 8, 9, 6, 10, 11, 12, 13, 14, 15]),
            (-1, vec![3, 12, 13, 14, 15, 8, 9, 10]),
        ],
    );
    let qa_align_path = dir.join("qa_align.jbin");
    write_qa_align_jbin(
        &qa_align_path,
        &[
            (vec![3, 8, 9, 6], vec![10, 11, 12, 13]),
            (vec![3, 12, 13, 6], vec![14, 15, 8, 9]),
        ],
    );
    let p2_out = run_phase2(
        &cfg,
        &Phase2Args {
            shards_dir: shards_dir.clone(),
            qa_sst_path: Some(qa_sst_path),
            qa_align_path: Some(qa_align_path),
            step_qa_path: None,
            phase1_ckpt: p1_out.clone(),
            ckpt_dir: dir.join("ckpt_p2"),
            device: "cpu".to_string(),
            grad_checkpointing: "off".to_string(),
            log_every: 1,
            resume: false,
            warm_resume_weights: None,
            rewarmup_steps: 0,
            max_steps: Some(2),
            phase2a_steps: Some(1),
            phase2b_steps: Some(1),
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert_eq!(
        p2_out,
        dir.join("ckpt_p2").join("reasoner_phase2.safetensors")
    );
    assert!(p2_out.is_file());

    let mono_probe_path = dir.join("mono_probe.jbin");
    write_mono_probe_jbin(
        &mono_probe_path,
        &[
            (vec![3, 8, 9, 10], vec![11, 12, 13, 14]),
            (vec![3, 12, 13], vec![14, 15]),
        ],
    );
    let mono_out = run_mono(
        &cfg,
        &MonoArgs {
            reasoner_ckpt: p2_out.clone(),
            mono_probe_path,
            ckpt_dir: dir.join("ckpt_mono"),
            device: "cpu".to_string(),
            log_every: 1,
            resume: false,
            max_steps: Some(2),
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert_eq!(
        mono_out,
        dir.join("ckpt_mono").join("mono_talker.safetensors")
    );
    assert!(mono_out.is_file());

    let qa_train_path = dir.join("qa_train.jbin");
    write_qa_dual_jbin(
        &qa_train_path,
        &[
            (
                vec![3, 8, 9, 6],
                vec![3, 8, 9, 10, 11],
                vec![-100, -100, 10, 11, 2],
                3,
            ),
            (
                vec![3, 10, 6],
                vec![3, 10, 12, 13],
                vec![-100, 12, 13, 2],
                2,
            ),
        ],
    );
    let qa_val_path = dir.join("qa_val.jbin");
    write_qa_dual_jbin(
        &qa_val_path,
        &[(vec![3, 8, 6], vec![3, 8, 14, 15], vec![-100, 14, 15, 2], 2)],
    );
    let dual_ckpt_dir = dir.join("ckpt_dual");
    let dual_out = run_dual(
        &cfg,
        &DualArgs {
            shards_dir,
            qa_train_path,
            qa_val_path,
            phase1_ckpt: p1_out,
            reasoner_ckpt: p2_out,
            ckpt_dir: dual_ckpt_dir.clone(),
            stage3a_steps: Some(2),
            stage3b_steps: Some(2),
            eval_every: 1,
            label_smoothing: 0.05,
            grad_checkpointing: "off".to_string(),
            device: "cpu".to_string(),
            log_every: 1,
            resume: false,
            weave_profile_out: None,
            weave_profile_steps: 1,
        },
        &backend,
    )
    .unwrap();
    assert_eq!(dual_out, dual_ckpt_dir.join("dual_talker.safetensors"));
    assert!(dual_out.is_file());
    assert!(dual_ckpt_dir.join("reasoner_adapted.safetensors").is_file());
}
