use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use jepa_rs::backend::CpuBackend;
use jepa_rs::config::{ExperimentConfig, OptimizerKind, parse_config_str};
use jepa_rs::io::json::parse_json;
use jepa_rs::io::qa_pack::{
    JBIN_MAGIC, JBIN_VERSION, KIND_MONO_PROBE, KIND_QA_ALIGN, KIND_QA_DUAL, KIND_QA_SST,
};
use jepa_rs::io::safetensors::{DType, TensorData, read_safetensors};
use jepa_rs::optim::adamw::ParamGroupMeta;
use jepa_rs::optim::muon::{
    HybridOptimizerState, MuonHyperparams, OPT_META_KIND_KEY, ParamOptimKind,
    classify_param_af_muon, finite_cap_lmo_row_cpu,
};
use jepa_rs::train::dual::{DualArgs, run_dual};
use jepa_rs::train::mono::{MonoArgs, run_mono};
use jepa_rs::train::phase1::{Phase1Args, run_phase1};
use jepa_rs::train::phase2::{Phase2Args, run_phase2};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jepa_rs_v03_afm_{prefix}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn read_i64_scalar(tensors: &BTreeMap<String, TensorData>, key: &str) -> i64 {
    let td = tensors.get(key).unwrap_or_else(|| panic!("missing {key}"));
    assert_eq!(td.dtype, DType::I64);
    assert_eq!(td.bytes.len(), 8);
    i64::from_le_bytes(td.bytes[..8].try_into().unwrap())
}

fn write_bin_shard(path: &Path, tokens: &[u16]) {
    let mut bytes = Vec::with_capacity(tokens.len() * 2);
    for &tok in tokens {
        bytes.extend_from_slice(&tok.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

fn write_jbin_header(buf: &mut Vec<u8>, kind: u32, count: u32) {
    buf.extend_from_slice(JBIN_MAGIC);
    buf.extend_from_slice(&JBIN_VERSION.to_le_bytes());
    buf.extend_from_slice(&kind.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
}

fn write_qa_sst_jbin(path: &Path, recs: &[(i16, Vec<u16>)]) {
    let mut buf = Vec::new();
    write_jbin_header(&mut buf, KIND_QA_SST, recs.len() as u32);
    for (lat_pos, ids) in recs {
        buf.extend_from_slice(&(ids.len() as u16).to_le_bytes());
        buf.extend_from_slice(&lat_pos.to_le_bytes());
        for &id in ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

fn write_qa_align_jbin(path: &Path, recs: &[(Vec<u16>, Vec<u16>)]) {
    let mut buf = Vec::new();
    write_jbin_header(&mut buf, KIND_QA_ALIGN, recs.len() as u32);
    for (q, a) in recs {
        buf.extend_from_slice(&(q.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(a.len() as u16).to_le_bytes());
        for &id in q {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &id in a {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

fn write_mono_probe_jbin(path: &Path, recs: &[(Vec<u16>, Vec<u16>)]) {
    let mut buf = Vec::new();
    write_jbin_header(&mut buf, KIND_MONO_PROBE, recs.len() as u32);
    for (q, a) in recs {
        buf.extend_from_slice(&(q.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(a.len() as u16).to_le_bytes());
        for &id in q {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &id in a {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

type QaDualTestRecord = (Vec<u16>, Vec<u16>, Vec<i32>, u16);

fn write_qa_dual_jbin(path: &Path, recs: &[QaDualTestRecord]) {
    let mut buf = Vec::new();
    write_jbin_header(&mut buf, KIND_QA_DUAL, recs.len() as u32);
    for (q, inp, tgt, ans_len) in recs {
        buf.extend_from_slice(&(q.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(inp.len() as u16).to_le_bytes());
        buf.extend_from_slice(&ans_len.to_le_bytes());
        for &id in q {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &id in inp {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &t in tgt {
            buf.extend_from_slice(&t.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

fn tiny_af_muon_config() -> ExperimentConfig {
    let yaml = r#"
model:
  vocab_size: 64
  ctx_len: 16
  d_model: 16
  n_heads: 2
  d_ff: 32
  n_layers: 1
  mono_layers: 1
  dual_enc_layers: 1
  dual_dec_layers: 1
  latent_steps: 2
  tie_embeddings: true
train:
  optimizer: af_muon
  af_muon_cap: 4.0
  af_muon_eps: 1.0e-8
  af_muon_aux_lr_scale: 1.0
  muon_momentum: 0.9
  muon_nesterov: true
  muon_ns_steps: 3
  muon_theta_peak: 0.02
  reg_mode: weak_sigreg
  use_sigreg: true
  lambda_sigreg: 0.1
  sigreg_num_slices: 8
  batch_size: 2
  grad_accum_steps: 1
  lr: 1.0e-3
  weight_decay: 0.05
  warmup_steps: 1
  max_steps: 3
  grad_clip: 1.0
  seed: 42
  bf16: false
  grad_checkpointing: false
  checkpoint_every_steps: 1
  checkpoint_every_minutes: 60
  rollout_k_schedule: [2]
  parallel_sst_frac: 0.5
  qa_align_frac: 0.25
  stage3a_freeze_frac: 0.5
  reasoner_lora_rank: 2
  reasoner_lora_alpha: 4.0
  reasoner_lora_layers: 1
  reasoner_lora_lr_scale: 0.5
"#;
    parse_config_str(yaml).unwrap()
}

#[test]
fn test_classify_param_af_muon_and_config_validation() {
    assert_eq!(
        classify_param_af_muon("tok_emb.weight", &[64, 16]),
        ParamOptimKind::AfVocabLmo
    );
    assert_eq!(
        classify_param_af_muon("lm_head.weight", &[64, 16]),
        ParamOptimKind::AfVocabLmo
    );
    assert_eq!(
        classify_param_af_muon("blocks.0.attn.q_proj.weight", &[16, 16]),
        ParamOptimKind::AsmMuon
    );
    assert_eq!(
        classify_param_af_muon("blocks.0.attn_norm.weight", &[16]),
        ParamOptimKind::AfRms1d
    );
    assert_eq!(
        classify_param_af_muon("latent_in_proj.alpha", &[1]),
        ParamOptimKind::AfRms1d
    );
    assert_eq!(
        classify_param_af_muon("blocks.0.attn.q_proj.lora_a", &[2, 16]),
        ParamOptimKind::AfRms1d
    );

    assert_eq!(
        OptimizerKind::parse("af_muon").unwrap(),
        OptimizerKind::AfMuon
    );
    assert_eq!(OptimizerKind::AfMuon.id(), 2);
    assert_eq!(OptimizerKind::from_id(2).unwrap(), OptimizerKind::AfMuon);

    let bad_cap = "train:\n  optimizer: af_muon\n  af_muon_cap: 0.5\n";
    assert!(parse_config_str(bad_cap).is_err());
    let bad_eps = "train:\n  optimizer: af_muon\n  af_muon_eps: 0.0\n";
    assert!(parse_config_str(bad_eps).is_err());
    let bad_aux = "train:\n  optimizer: af_muon\n  af_muon_aux_lr_scale: -1.0\n";
    assert!(parse_config_str(bad_aux).is_err());
}

#[test]
fn test_finite_cap_lmo_all_five_regimes_kkt() {
    let eps = 1e-8f32;

    // 1. Inactive zero row -> all zeros
    let h_zero = vec![0.0f32; 8];
    let mut u = vec![1.0f32; 8];
    finite_cap_lmo_row_cpu(&h_zero, 4.0, eps, &mut u);
    assert!(u.iter().all(|&v| v == 0.0));

    // 2. Sign endpoint (cap = 1.0) on sparse support
    let h_sign = vec![0.5f32, -3.0, 0.0, 0.1, 0.0, -0.02, 2.0, 0.0];
    finite_cap_lmo_row_cpu(&h_sign, 1.0, eps, &mut u);
    assert_eq!(u, vec![1.0, -1.0, 0.0, 1.0, 0.0, -1.0, 1.0, 0.0]);

    // 3. Uncapped RMS fast path (cap >= sqrt(d))
    let h_rms = vec![1.0f32, -2.0, 0.5, 1.5, -0.25, 0.75, -1.25, 0.25];
    let rms = (h_rms.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 8.0).sqrt();
    finite_cap_lmo_row_cpu(&h_rms, 10.0, eps, &mut u);
    for (oj, &hj) in u.iter().zip(h_rms.iter()) {
        assert!((*oj - (hj as f64 / rms) as f32).abs() < 1e-6);
    }

    // 4. Sparse saturated support (s * cap^2 <= d: 2 * 2^2 = 8 <= 16)
    let mut h_sparse = vec![0.0f32; 16];
    h_sparse[3] = 0.01;
    h_sparse[11] = -5.0;
    let mut u16 = vec![0.0f32; 16];
    finite_cap_lmo_row_cpu(&h_sparse, 2.0, eps, &mut u16);
    assert_eq!(u16[3], 2.0);
    assert_eq!(u16[11], -2.0);
    assert_eq!(u16.iter().filter(|&&v| v != 0.0).count(), 2);

    // 5. Interior finite-cap KKT bisection (cap = 2.0, d = 16, spiky vector)
    let h_int: Vec<f32> = vec![
        10.0, -6.0, 1.2, -0.9, 0.8, 0.7, -0.6, 0.5, 0.4, -0.3, 0.2, 0.1, 0.0, -0.05, 0.03, 0.01,
    ];
    let cap = 2.0f32;
    finite_cap_lmo_row_cpu(&h_int, cap, eps, &mut u16);
    let norm_sq: f64 = u16.iter().map(|&v| (v as f64) * (v as f64)).sum();
    assert!(
        (norm_sq - 16.0).abs() < 1e-4,
        "expected ||u||_2^2 == 16.0, got {norm_sq}"
    );
    assert!(u16.iter().all(|&v| v.abs() <= cap + 1e-6));
    assert!(
        (u16[0] - cap).abs() < 1e-6,
        "largest entry should be capped"
    );
    assert!((u16[1] + cap).abs() < 1e-6, "second entry should be capped");
    assert_eq!(u16[12], 0.0, "zero entry must stay zero");
    // Uncapped positive entries preserve strict monotonicity
    assert!(u16[2] > u16[4] && u16[4] > u16[5] && u16[5] > u16[7]);
}

#[test]
fn test_af_rms1d_scalar_norm_lora_and_zero_grad() {
    let mut p_norm = vec![1.0f32, 1.0, 1.0, 1.0];
    let mut p_scalar = vec![0.5f32];
    let mut p_lora_b = vec![0.0f32; 6];

    let named_shapes = [
        ("blocks.0.attn_norm.weight", &[4usize][..]),
        ("latent_in_proj.alpha", &[1usize][..]),
        ("blocks.0.attn.q_proj.lora_b", &[3usize, 2usize][..]),
    ];
    let meta = vec![
        ParamGroupMeta {
            weight_decay: 0.0,
            lr_scale: 1.0,
        },
        ParamGroupMeta {
            weight_decay: 0.0,
            lr_scale: 1.0,
        },
        ParamGroupMeta {
            weight_decay: 0.0,
            lr_scale: 0.5,
        },
    ];
    let hp = MuonHyperparams {
        momentum: 0.9,
        nesterov: false,
        ns_steps: 3,
        theta_peak: 0.02,
        af_cap: 4.0,
        af_eps: 1e-8,
        af_aux_lr_scale: 1.0,
    };

    let p_refs: [&[f32]; 3] = [&p_norm, &p_scalar, &p_lora_b];
    let mut opt =
        HybridOptimizerState::new(&named_shapes, &p_refs, meta, OptimizerKind::AfMuon, hp);
    assert!(opt.adamw_m.iter().all(Vec::is_empty));
    assert!(opt.adamw_v.iter().all(Vec::is_empty));
    assert!(opt.muon_m.iter().all(Vec::is_empty));

    let mut g_norm = vec![3.0f32, 0.0, 0.0, 0.0];
    let mut g_scalar = vec![-2.5f32];
    let mut g_lora_b = vec![0.0f32; 6];

    {
        let mut ps: [&mut [f32]; 3] = [&mut p_norm, &mut p_scalar, &mut p_lora_b];
        let mut gs: [&mut [f32]; 3] = [&mut g_norm, &mut g_scalar, &mut g_lora_b];
        opt.step_all(&mut ps, &mut gs, 1.0, 0.01, 100.0).unwrap();
    }

    // Scalar n=1 -> update direction = sign(-2.5) = -1 -> p_scalar = 0.5 + 0.01 = 0.51
    assert!((p_scalar[0] - 0.51).abs() < 1e-6);
    // Single nonzero coord in d=4 -> rms = 0.3 / 2 = 0.15, h[0]/rms = 2.0 -> p_norm[0] = 1 - 0.02 = 0.98
    assert!((p_norm[0] - 0.98).abs() < 1e-5);
    assert_eq!(p_norm[1], 1.0);
    // Zero-grad zero-init lora_b remains zero
    assert!(p_lora_b.iter().all(|&v| v == 0.0));
}

#[test]
fn test_af_muon_safetensors_roundtrip_and_mismatch_rejection() {
    let named_shapes = [
        ("tok_emb.weight", &[8usize, 4usize][..]),
        ("blocks.0.attn.q_proj.weight", &[4usize, 4usize][..]),
        ("blocks.0.attn_norm.weight", &[4usize][..]),
    ];
    let names: Vec<&str> = named_shapes.iter().map(|&(n, _)| n).collect();
    let lens = [32usize, 16usize, 4usize];
    let shapes: Vec<&[usize]> = named_shapes.iter().map(|&(_, s)| s).collect();
    let meta = vec![
        ParamGroupMeta {
            weight_decay: 0.0,
            lr_scale: 1.0,
        };
        3
    ];
    let mut p0 = vec![0.1f32; 32];
    let mut p1 = vec![0.2f32; 16];
    let mut p2 = vec![1.0f32; 4];
    let hp = MuonHyperparams::default();

    let mut opt = HybridOptimizerState::new(
        &named_shapes,
        &[&p0, &p1, &p2],
        meta.clone(),
        OptimizerKind::AfMuon,
        hp,
    );
    let mut g0 = vec![0.5f32; 32];
    let mut g1 = vec![0.3f32; 16];
    let mut g2 = vec![-0.1f32; 4];
    {
        let mut ps: [&mut [f32]; 3] = [&mut p0, &mut p1, &mut p2];
        let mut gs: [&mut [f32]; 3] = [&mut g0, &mut g1, &mut g2];
        opt.step_all(&mut ps, &mut gs, 1.0, 1e-3, 10.0).unwrap();
    }

    let tensors = opt.to_safetensors(&names).unwrap();
    assert_eq!(read_i64_scalar(&tensors, OPT_META_KIND_KEY), 2);
    assert!(tensors.contains_key("tok_emb.weight.af_m"));
    assert!(tensors.contains_key("blocks.0.attn.q_proj.weight.muon_m"));
    assert!(tensors.contains_key("blocks.0.attn_norm.weight.af_m"));
    // Strictly zero AdamW state tensors
    assert!(
        tensors
            .keys()
            .all(|k| !k.ends_with(".m") && !k.ends_with(".v"))
    );

    let reloaded = HybridOptimizerState::load_from_safetensors(
        &tensors,
        &names,
        meta.clone(),
        &lens,
        &shapes,
        OptimizerKind::AfMuon,
        hp,
    )
    .unwrap();
    assert_eq!(reloaded.kind, OptimizerKind::AfMuon);
    assert_eq!(reloaded.af_m, opt.af_m);
    assert_eq!(reloaded.muon_m, opt.muon_m);

    // Mismatch against AdamW / AsmMuon rejected
    assert!(
        HybridOptimizerState::load_from_safetensors(
            &tensors,
            &names,
            meta.clone(),
            &lens,
            &shapes,
            OptimizerKind::AdamW,
            hp,
        )
        .is_err()
    );
    assert!(
        HybridOptimizerState::load_from_safetensors(
            &tensors,
            &names,
            meta,
            &lens,
            &shapes,
            OptimizerKind::AsmMuon,
            hp,
        )
        .is_err()
    );
}

#[test]
fn test_phase1_phase2_mono_dual_cpu_smoke_with_af_muon() {
    let dir = make_temp_dir("smoke_all");
    let shards_dir = dir.join("shards");
    fs::create_dir_all(&shards_dir).unwrap();
    let tokens: Vec<u16> = (0..512).map(|i| ((i * 7 + 3) % 60 + 2) as u16).collect();
    write_bin_shard(&shards_dir.join("train_000.bin"), &tokens);

    let qa_sst_path = dir.join("qa_sst.jbin");
    let qa_align_path = dir.join("qa_align.jbin");
    let mono_probe_path = dir.join("mono_probe.jbin");
    let qa_dual_path = dir.join("qa_dual.jbin");

    write_qa_sst_jbin(
        &qa_sst_path,
        &[
            (4, vec![1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]),
            (-1, vec![1, 8, 9, 10, 11, 12, 13, 14, 15, 16]),
        ],
    );
    write_qa_align_jbin(
        &qa_align_path,
        &[
            (vec![1, 5, 6, 7], vec![10, 11, 12, 13, 14]),
            (vec![1, 8, 9, 10], vec![15, 16, 17, 18, 19]),
        ],
    );
    write_mono_probe_jbin(
        &mono_probe_path,
        &[
            (vec![1, 5, 6, 7], vec![8, 9, 10, 11]),
            (vec![1, 12, 13, 14], vec![15, 16, 17, 18]),
        ],
    );
    write_qa_dual_jbin(
        &qa_dual_path,
        &[
            (
                vec![1, 5, 6, 7],
                vec![1, 5, 6, 7, 8, 9],
                vec![-100, -100, -100, 8, 9, 10],
                3,
            ),
            (
                vec![1, 10, 11, 12],
                vec![1, 10, 11, 12, 13, 14],
                vec![-100, -100, -100, 13, 14, 15],
                3,
            ),
        ],
    );

    let cfg = tiny_af_muon_config();
    let backend = CpuBackend;

    let check_ckpt = |ckpt_dir: &Path, expected_step: usize| {
        let state_text = fs::read_to_string(ckpt_dir.join("latest").join("train_state.json"))
            .expect("train_state.json");
        let state = parse_json(&state_text).unwrap();
        let step = state.get("step").unwrap().as_f64().unwrap().round() as usize;
        assert_eq!(step, expected_step);
        let loss = state.get("train_loss").unwrap().as_f64().unwrap();
        assert!(loss.is_finite(), "non-finite train_loss in {ckpt_dir:?}");

        let opt_t = read_safetensors(&ckpt_dir.join("latest").join("optimizer.safetensors"))
            .expect("optimizer.safetensors");
        assert_eq!(read_i64_scalar(&opt_t, OPT_META_KIND_KEY), 2);
        assert!(
            opt_t
                .keys()
                .all(|k| !k.ends_with(".m") && !k.ends_with(".v"))
        );
    };

    // Phase 1: 2 steps + resume to step 3
    let p1_dir = dir.join("p1");
    let p1_args_2 = Phase1Args {
        shards_dir: shards_dir.clone(),
        val_shards_dir: None,
        ckpt_dir: p1_dir.clone(),
        device: "cpu".to_string(),
        grad_checkpointing: "off".to_string(),
        val_batches: 0,
        log_every: 0,
        max_steps: Some(2),
        resume: false,
        weave_profile_out: None,
        weave_profile_steps: 1,
    };
    let _ = run_phase1(&cfg, &p1_args_2, &backend).unwrap();
    check_ckpt(&p1_dir, 2);
    let p1_ckpt = run_phase1(
        &cfg,
        &Phase1Args {
            max_steps: Some(3),
            resume: true,
            ..p1_args_2
        },
        &backend,
    )
    .unwrap();
    check_ckpt(&p1_dir, 3);

    // Phase 2: 2 steps + resume to step 3
    let p2_dir = dir.join("p2");
    let p2_args_2 = Phase2Args {
        shards_dir: shards_dir.clone(),
        qa_sst_path: Some(qa_sst_path),
        qa_align_path: Some(qa_align_path),
        step_qa_path: None,
        phase1_ckpt: p1_ckpt.clone(),
        ckpt_dir: p2_dir.clone(),
        device: "cpu".to_string(),
        grad_checkpointing: "off".to_string(),
        log_every: 0,
        resume: false,
        warm_resume_weights: None,
        rewarmup_steps: 0,
        max_steps: Some(2),
        phase2a_steps: Some(2),
        phase2b_steps: Some(0),
        weave_profile_out: None,
        weave_profile_steps: 1,
    };
    let _ = run_phase2(&cfg, &p2_args_2, &backend).unwrap();
    check_ckpt(&p2_dir, 2);
    let p2_ckpt = run_phase2(
        &cfg,
        &Phase2Args {
            max_steps: Some(3),
            phase2a_steps: Some(2),
            phase2b_steps: Some(1),
            resume: true,
            ..p2_args_2
        },
        &backend,
    )
    .unwrap();
    check_ckpt(&p2_dir, 3);

    // Mono: 2 steps + resume to step 3
    let mono_dir = dir.join("mono");
    let mono_args_2 = MonoArgs {
        reasoner_ckpt: p2_ckpt.clone(),
        mono_probe_path,
        ckpt_dir: mono_dir.clone(),
        device: "cpu".to_string(),
        log_every: 0,
        resume: false,
        max_steps: Some(2),
        weave_profile_out: None,
        weave_profile_steps: 1,
    };
    let _ = run_mono(&cfg, &mono_args_2, &backend).unwrap();
    check_ckpt(&mono_dir, 2);
    let _ = run_mono(
        &cfg,
        &MonoArgs {
            max_steps: Some(3),
            resume: true,
            ..mono_args_2
        },
        &backend,
    )
    .unwrap();
    check_ckpt(&mono_dir, 3);

    // Dual: stage3a=1, stage3b=1 (2 steps) + resume to stage3a=1, stage3b=2 (3 steps)
    let dual_dir = dir.join("dual");
    let dual_args_2 = DualArgs {
        shards_dir,
        qa_train_path: qa_dual_path.clone(),
        qa_val_path: qa_dual_path,
        phase1_ckpt: p1_ckpt,
        reasoner_ckpt: p2_ckpt,
        ckpt_dir: dual_dir.clone(),
        stage3a_steps: Some(1),
        stage3b_steps: Some(1),
        eval_every: 1,
        label_smoothing: 0.0,
        grad_checkpointing: "off".to_string(),
        device: "cpu".to_string(),
        log_every: 0,
        resume: false,
        weave_profile_out: None,
        weave_profile_steps: 1,
    };
    let _ = run_dual(&cfg, &dual_args_2, &backend).unwrap();
    check_ckpt(&dual_dir, 2);
    let _ = run_dual(
        &cfg,
        &DualArgs {
            stage3b_steps: Some(2),
            resume: true,
            ..dual_args_2
        },
        &backend,
    )
    .unwrap();
    check_ckpt(&dual_dir, 3);

    let _ = fs::remove_dir_all(&dir);
}
