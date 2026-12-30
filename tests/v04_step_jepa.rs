use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use jepa_rs::AppError;
use jepa_rs::backend::CpuBackend;
use jepa_rs::config::{
    ExperimentConfig, ModelConfig, OptimizerKind, RegMode, TrainConfig, parse_config_str,
};
use jepa_rs::io::json::{JsonValue, parse_json};
use jepa_rs::io::qa_pack::{
    JBIN_MAGIC, JBIN_VERSION, JBIN_VERSION_V2, KIND_MONO_PROBE, KIND_STEP_QA, STEP_QA_IGNORE_LABEL,
    StepQaRecord, encode_step_qa, load_step_qa, validate_and_filter_step_qa,
};
use jepa_rs::io::safetensors::{read_safetensors, write_safetensors_atomic};
use jepa_rs::losses::step_jepa::{bce_with_logits_masked_fwd_bwd, small_ce_masked_fwd_bwd};
use jepa_rs::model::step_heads::{InvDynLabels, StepHeads, is_v4_step_head_param};
use jepa_rs::model::{DualTalker, JEPAReasoner, ReasonerPhase1};
use jepa_rs::optim::ema::ema_update_backbone;
use jepa_rs::optim::muon::{ParamOptimKind, classify_param_af_muon, classify_param_optimizer};
use jepa_rs::rng::ChaCha20Rng;
use jepa_rs::train::phase2::{
    Phase2Args, load_filtered_step_qa, run_phase2, validate_phase2_step_qa_args,
};
use jepa_rs::train::{build_param_group_meta, is_latent_bridge_param, validate_ema_key_sets};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn write(tag: &str, bytes: &[u8]) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "jepa_rs_v04_{tag}_{}_{id}.jbin",
            std::process::id()
        ));
        fs::write(&path, bytes).expect("write temp jbin");
        Self { path }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn assert_format_err(bytes: &[u8], tag: &str) {
    let tmp = TempFile::write(tag, bytes);
    let err = load_step_qa(&tmp.path).expect_err(&format!("expected Format error for {tag}"));
    assert!(
        matches!(err, AppError::Format(_)),
        "expected AppError::Format for {tag}, got {err:?}"
    );
}

#[test]
fn v04_jepq_v2_roundtrip_and_v1_compat() {
    assert_eq!(JBIN_VERSION, 1);
    assert_eq!(KIND_MONO_PROBE, 4);
    assert_eq!(JBIN_VERSION_V2, 2);
    assert_eq!(KIND_STEP_QA, 5);
    assert_eq!(STEP_QA_IGNORE_LABEL, 0xFFFF);

    let records = vec![
        StepQaRecord {
            q_ids: vec![1, 10, 20, 30],
            domain_id: 2,
            constraint_id: 1,
            action_id: 4,
            step_spans: vec![(0, 3), (3, 2)],
            step_tok_ids: vec![101, 102, 103, 201, 202],
            ans_ids: vec![301, 302, 2],
        },
        StepQaRecord {
            q_ids: vec![1, 42],
            domain_id: STEP_QA_IGNORE_LABEL,
            constraint_id: STEP_QA_IGNORE_LABEL,
            action_id: STEP_QA_IGNORE_LABEL,
            step_spans: vec![(0, 2)],
            step_tok_ids: vec![500, 501],
            ans_ids: vec![],
        },
    ];

    let bytes = encode_step_qa(&records).expect("encode_step_qa");
    assert!(bytes.len() >= 16);
    assert_eq!(&bytes[0..4], JBIN_MAGIC);
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 5);
    assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 2);

    let tmp = TempFile::write("roundtrip", &bytes);
    let loaded = load_step_qa(&tmp.path).expect("load_step_qa");
    assert_eq!(loaded, records);
}

#[test]
fn v04_jepq_v2_rejects_corrupt_header_spans_and_trailing_bytes() {
    let valid = encode_step_qa(&[StepQaRecord {
        q_ids: vec![1, 2],
        domain_id: 0,
        constraint_id: STEP_QA_IGNORE_LABEL,
        action_id: 1,
        step_spans: vec![(0, 2)],
        step_tok_ids: vec![10, 11],
        ans_ids: vec![99],
    }])
    .expect("encode valid record");

    // version=1 with kind=5
    let mut b = valid.clone();
    b[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_format_err(&b, "v1_with_kind5");

    // version=2 with kind=1
    let mut b = valid.clone();
    b[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert_format_err(&b, "v2_with_kind1");

    // reserved != 0 (record header offset 9 -> file offset 16 + 9 = 25)
    let mut b = valid.clone();
    b[25] = 1;
    assert_format_err(&b, "reserved_nonzero");

    // reserved2 != 0 (record header offset 14..16 -> file offset 30..32)
    let mut b = valid.clone();
    b[30..32].copy_from_slice(&1u16.to_le_bytes());
    assert_format_err(&b, "reserved2_nonzero");

    // q_len == 0 (record header offset 0..2 -> file offset 16..18)
    let mut b = valid.clone();
    b[16..18].copy_from_slice(&0u16.to_le_bytes());
    assert_format_err(&b, "q_len_zero");

    // step_count == 0 (record header offset 8 -> file offset 24)
    let mut b = valid.clone();
    b[24] = 0;
    assert_format_err(&b, "step_count_zero");

    // span len == 0 (first span at file offset 32..36, len at 34..36)
    let mut b = valid.clone();
    b[34..36].copy_from_slice(&0u16.to_le_bytes());
    assert_format_err(&b, "span_len_zero");

    // span offset + len > step_tok_len (step_tok_len is 2, set offset=1, len=2)
    let mut b = valid.clone();
    b[32..34].copy_from_slice(&1u16.to_le_bytes());
    b[34..36].copy_from_slice(&2u16.to_le_bytes());
    assert_format_err(&b, "span_oob");

    // num_records overflow
    let mut b = valid.clone();
    b[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_format_err(&b, "num_records_overflow");

    // 1 trailing byte
    let mut b = valid;
    b.push(0x00);
    assert_format_err(&b, "trailing_byte");
}

#[test]
fn v04_step_qa_filter_ignores_disabled_head_labels_and_rejects_enabled_oob() {
    let cfg = ModelConfig {
        ctx_len: 16,
        step_max_k: 4,
        domain_classes: 3,
        constraint_classes: 0,
        action_classes: 0,
        ..ModelConfig::default()
    };

    // Valid records: disabled action_id=7 silently ignored, ignore sentinel accepted,
    // long step span (> ctx_len) clamped to ctx_len.
    let kept_input = vec![
        StepQaRecord {
            q_ids: vec![1, 2, 3],
            domain_id: 2,
            constraint_id: 99, // disabled head
            action_id: 7,      // disabled head
            step_spans: vec![(0, 2)],
            step_tok_ids: vec![10, 11],
            ans_ids: vec![2],
        },
        StepQaRecord {
            q_ids: vec![1, 2],
            domain_id: STEP_QA_IGNORE_LABEL,
            constraint_id: STEP_QA_IGNORE_LABEL,
            action_id: STEP_QA_IGNORE_LABEL,
            step_spans: vec![(0, 20)],
            step_tok_ids: vec![5; 20],
            ans_ids: vec![],
        },
    ];
    let (kept, skipped) = validate_and_filter_step_qa(kept_input, &cfg).expect("valid filter");
    assert_eq!(skipped, 0);
    assert_eq!(kept.len(), 2);
    assert_eq!(kept[0].domain_id, 2);
    assert_eq!(kept[0].action_id, 7);
    assert_eq!(kept[1].step_spans[0], (0, 16));

    // Skip (do not truncate) step_count > step_max_k and q_len + step_count > ctx_len.
    let skip_input = vec![
        StepQaRecord {
            q_ids: vec![1, 2],
            domain_id: 0,
            constraint_id: STEP_QA_IGNORE_LABEL,
            action_id: STEP_QA_IGNORE_LABEL,
            step_spans: vec![(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)], // 5 > step_max_k=4
            step_tok_ids: vec![1, 2, 3, 4, 5],
            ans_ids: vec![],
        },
        StepQaRecord {
            q_ids: vec![1; 15],
            domain_id: 1,
            constraint_id: STEP_QA_IGNORE_LABEL,
            action_id: STEP_QA_IGNORE_LABEL,
            step_spans: vec![(0, 1), (1, 1)], // 15 + 2 = 17 > ctx_len=16
            step_tok_ids: vec![10, 11],
            ans_ids: vec![],
        },
    ];
    let (kept, skipped) = validate_and_filter_step_qa(skip_input, &cfg).expect("skip filter");
    assert!(kept.is_empty());
    assert_eq!(skipped, 2);

    // Enabled head OOB (domain_id == 3 for domain_classes == 3) must fail with AppError::Format.
    let oob_input = vec![StepQaRecord {
        q_ids: vec![1, 2],
        domain_id: 3,
        constraint_id: STEP_QA_IGNORE_LABEL,
        action_id: STEP_QA_IGNORE_LABEL,
        step_spans: vec![(0, 1)],
        step_tok_ids: vec![10],
        ans_ids: vec![],
    }];
    let err = validate_and_filter_step_qa(oob_input, &cfg).expect_err("expected OOB error");
    assert!(
        matches!(err, AppError::Format(_)),
        "expected AppError::Format, got {err:?}"
    );
}

#[test]
fn v04_config_defaults_and_validation_rules() {
    let m_def = ModelConfig::default();
    assert_eq!(m_def.step_max_k, 0);
    assert_eq!(m_def.domain_classes, 0);
    assert_eq!(m_def.constraint_classes, 0);
    assert_eq!(m_def.action_classes, 0);
    assert!(!m_def.has_step_jepa());
    assert!(!m_def.has_inv_dynamics());

    let t_def = TrainConfig::default();
    assert_eq!(t_def.step_qa_frac, 0.0);
    assert_eq!(t_def.lambda_inv, 0.0);
    assert_eq!(t_def.lambda_halt, 0.0);

    let assert_cfg_err = |yaml: &str, label: &str| {
        let err = parse_config_str(yaml).expect_err(&format!("expected Config error for {label}"));
        assert!(
            matches!(err, AppError::Config(_)),
            "expected AppError::Config for {label}, got {err:?}"
        );
    };

    assert_cfg_err("model:\n  step_max_k: 65\n", "step_max_k=65");
    assert_cfg_err(
        "model:\n  step_max_k: 4\n  domain_classes: 1\n",
        "domain_classes=1",
    );
    assert_cfg_err(
        "model:\n  step_max_k: 4\n  action_classes: 1025\n",
        "action_classes=1025",
    );
    assert_cfg_err(
        "model:\n  domain_classes: 2\n",
        "has_inv_dynamics without step_max_k",
    );
    assert_cfg_err("train:\n  step_qa_frac: -0.1\n", "step_qa_frac=-0.1");
    assert_cfg_err("train:\n  step_qa_frac: 1.1\n", "step_qa_frac=1.1");
    assert_cfg_err("train:\n  step_qa_frac: NaN\n", "step_qa_frac=NaN");
    assert_cfg_err("train:\n  lambda_inv: -0.1\n", "lambda_inv=-0.1");
    assert_cfg_err("train:\n  lambda_halt: NaN\n", "lambda_halt=NaN");
    assert_cfg_err(
        "train:\n  lambda_halt: 0.1\n",
        "lambda_halt>0 without step_max_k",
    );
    assert_cfg_err(
        "model:\n  step_max_k: 4\ntrain:\n  lambda_inv: 0.1\n",
        "lambda_inv>0 without classes",
    );

    // Also test direct struct validation for NaN values.
    let mut bad_nan = jepa_rs::ExperimentConfig::default();
    bad_nan.train.step_qa_frac = f64::NAN;
    assert!(matches!(bad_nan.validate(), Err(AppError::Config(_))));
    let mut bad_halt_nan = jepa_rs::ExperimentConfig::default();
    bad_halt_nan.train.lambda_halt = f64::NAN;
    assert!(matches!(bad_halt_nan.validate(), Err(AppError::Config(_))));

    // Valid boundary.
    let boundary_yaml = concat!(
        "model:\n",
        "  step_max_k: 64\n",
        "  domain_classes: 2\n",
        "  constraint_classes: 1024\n",
        "train:\n",
        "  step_qa_frac: 1.0\n",
        "  lambda_inv: 0.5\n",
        "  lambda_halt: 0.2\n",
    );
    let b_cfg = parse_config_str(boundary_yaml).expect("valid boundary config");
    assert_eq!(b_cfg.model.step_max_k, 64);
    assert_eq!(b_cfg.model.domain_classes, 2);
    assert_eq!(b_cfg.model.constraint_classes, 1024);
    assert_eq!(b_cfg.model.action_classes, 0);
    assert!(b_cfg.model.has_step_jepa());
    assert!(b_cfg.model.has_inv_dynamics());
    assert_eq!(b_cfg.train.step_qa_frac, 1.0);
    assert_eq!(b_cfg.train.lambda_inv, 0.5);
    assert_eq!(b_cfg.train.lambda_halt, 0.2);

    // Parse YAML containing all 7 fields.
    let full_yaml = concat!(
        "name: v04_full\n",
        "tier: smoke\n",
        "model:\n",
        "  step_max_k: 8\n",
        "  domain_classes: 4\n",
        "  constraint_classes: 7\n",
        "  action_classes: 12\n",
        "train:\n",
        "  step_qa_frac: 0.25\n",
        "  lambda_inv: 0.4\n",
        "  lambda_halt: 0.15\n",
    );
    let full_cfg = parse_config_str(full_yaml).expect("full v04 yaml");
    assert_eq!(full_cfg.model.step_max_k, 8);
    assert_eq!(full_cfg.model.domain_classes, 4);
    assert_eq!(full_cfg.model.constraint_classes, 7);
    assert_eq!(full_cfg.model.action_classes, 12);
    assert_eq!(full_cfg.train.step_qa_frac, 0.25);
    assert_eq!(full_cfg.train.lambda_inv, 0.4);
    assert_eq!(full_cfg.train.lambda_halt, 0.15);

    // Parse legacy YAML omitting all 7 fields.
    let legacy_yaml = "name: legacy\ntier: smoke\nmodel:\n  vocab_size: 256\n";
    let legacy_cfg = parse_config_str(legacy_yaml).expect("legacy yaml");
    assert_eq!(legacy_cfg.model.step_max_k, 0);
    assert_eq!(legacy_cfg.model.domain_classes, 0);
    assert_eq!(legacy_cfg.model.constraint_classes, 0);
    assert_eq!(legacy_cfg.model.action_classes, 0);
    assert!(!legacy_cfg.model.has_step_jepa());
    assert!(!legacy_cfg.model.has_inv_dynamics());
    assert_eq!(legacy_cfg.train.step_qa_frac, 0.0);
    assert_eq!(legacy_cfg.train.lambda_inv, 0.0);
    assert_eq!(legacy_cfg.train.lambda_halt, 0.0);
}

// --- Task 2: StepJEPA/A2-JEPA losses, StepHeads, DualTalker, EMA, optimizer routing ---

const FD_EPS: f32 = 1e-3;
const FD_TOL: f32 = 5e-3;

fn v4_tiny_cfg() -> ModelConfig {
    ModelConfig {
        vocab_size: 32,
        ctx_len: 16,
        d_model: 8,
        n_heads: 2,
        d_ff: 16,
        n_layers: 2,
        mono_layers: 1,
        dual_enc_layers: 1,
        dual_dec_layers: 1,
        latent_steps: 4,
        rope_theta: 10000.0,
        norm_eps: 1e-6,
        tie_embeddings: true,
        step_max_k: 4,
        domain_classes: 3,
        constraint_classes: 4,
        action_classes: 5,
    }
}

fn check_fd(
    name: &str,
    x: &mut [f32],
    analytic: &[f32],
    eps: f32,
    tol: f32,
    mut loss_fn: impl FnMut(&[f32]) -> f32,
) {
    assert_eq!(x.len(), analytic.len(), "{name}: grad len mismatch");
    for i in 0..x.len() {
        let orig = x[i];
        x[i] = orig + eps;
        let lp = loss_fn(x);
        x[i] = orig - eps;
        let lm = loss_fn(x);
        x[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = analytic[i];
        assert!(
            num.is_finite() && ana.is_finite(),
            "{name}[{i}]: non-finite num={num}, ana={ana}"
        );
        let err = (num - ana).abs();
        assert!(
            err < tol,
            "{name}[{i}]: fd mismatch num={num:.6}, ana={ana:.6}, err={err:.6} >= {tol}"
        );
    }
}

#[test]
fn v04_bce_and_small_ce_finite_diff() {
    // 1. BCE with mask and extreme logits ±40.0 staying finite.
    let logits = vec![-40.0f32, 40.0, -0.7, 1.3, 0.2, -1.9];
    let targets = vec![0.0f32, 1.0, 1.0, 0.0, 1.0, 0.0];
    let mask = [1u8, 1, 1, 0, 1, 1];
    let loss_scale = 0.75f32;
    let (loss, d_logits) =
        bce_with_logits_masked_fwd_bwd(&logits, &targets, Some(&mask), loss_scale);
    assert!(loss.is_finite());
    assert!(d_logits.iter().all(|g| g.is_finite()));
    assert_eq!(d_logits[3], 0.0);

    let mut lx = logits.clone();
    check_fd("bce_masked", &mut lx, &d_logits, FD_EPS, FD_TOL, |buf| {
        bce_with_logits_masked_fwd_bwd(buf, &targets, Some(&mask), loss_scale).0
    });

    // All-masked BCE returns exact 0.0 loss and 0.0 grads.
    let (zloss, zd) = bce_with_logits_masked_fwd_bwd(&logits, &targets, Some(&[0; 6]), loss_scale);
    assert_eq!(zloss, 0.0);
    assert!(zd.iter().all(|&g| g == 0.0));

    // 2. Small CE with mixed valid and STEP_QA_IGNORE_LABEL rows.
    let rows = 4usize;
    let classes = 5usize;
    let ce_logits: Vec<f32> = (0..rows * classes)
        .map(|i| ((i as f32) * 0.37).sin() * 1.4)
        .collect();
    let labels = [2u16, STEP_QA_IGNORE_LABEL, 0, 4];
    let (ce_loss, valid, d_ce) = small_ce_masked_fwd_bwd(
        &ce_logits,
        &labels,
        rows,
        classes,
        STEP_QA_IGNORE_LABEL,
        loss_scale,
    );
    assert_eq!(valid, 3);
    assert!(ce_loss.is_finite());
    assert!(d_ce.iter().all(|g| g.is_finite()));
    for c in 0..classes {
        assert_eq!(d_ce[classes + c], 0.0);
    }

    let mut cx = ce_logits.clone();
    check_fd("small_ce_masked", &mut cx, &d_ce, FD_EPS, FD_TOL, |buf| {
        small_ce_masked_fwd_bwd(
            buf,
            &labels,
            rows,
            classes,
            STEP_QA_IGNORE_LABEL,
            loss_scale,
        )
        .0
    });
}

#[test]
fn v04_inv_dyn_all_ignored_zero_grad() {
    let batch = 3usize;

    // Case A: 1 enabled head, all rows ignored.
    let mut cfg1 = v4_tiny_cfg();
    cfg1.domain_classes = 3;
    cfg1.constraint_classes = 0;
    cfg1.action_classes = 0;
    let mut rng1 = ChaCha20Rng::new(7);
    let mut heads1 = StepHeads::new(&cfg1, &mut rng1).unwrap().unwrap();
    let z_q: Vec<f32> = (0..batch * cfg1.d_model)
        .map(|_| rng1.next_normal_f32() * 0.5)
        .collect();
    let p0: Vec<f32> = (0..batch * cfg1.d_model)
        .map(|_| rng1.next_normal_f32() * 0.5)
        .collect();
    let ignored = [STEP_QA_IGNORE_LABEL; 3];
    let empty: [u16; 0] = [];
    heads1.zero_grad();
    let (loss1, d_zq1, d_p01, _cache1) = heads1.inv_dyn_fwd_bwd(
        &z_q,
        &p0,
        InvDynLabels {
            domain: &ignored,
            constraint: &empty,
            action: &empty,
        },
        batch,
        0.5,
        1.0,
        cfg1.norm_eps as f32,
    );
    assert_eq!(loss1, 0.0);
    assert!(d_zq1.iter().all(|&v| v == 0.0 && v.is_finite()));
    assert!(d_p01.iter().all(|&v| v == 0.0 && v.is_finite()));
    for p in heads1.params() {
        if p.name.starts_with("inv_dynamics.") {
            assert!(
                p.grad.iter().all(|&g| g == 0.0 && g.is_finite()),
                "non-zero grad on {}",
                p.name
            );
        }
    }

    // Case B: all 3 enabled heads, all rows ignored.
    let cfg3 = v4_tiny_cfg();
    let mut rng3 = ChaCha20Rng::new(11);
    let mut heads3 = StepHeads::new(&cfg3, &mut rng3).unwrap().unwrap();
    heads3.zero_grad();
    let (loss3, d_zq3, d_p03, _cache3) = heads3.inv_dyn_fwd_bwd(
        &z_q,
        &p0,
        InvDynLabels {
            domain: &ignored,
            constraint: &ignored,
            action: &ignored,
        },
        batch,
        0.7,
        0.5,
        cfg3.norm_eps as f32,
    );
    assert_eq!(loss3, 0.0);
    assert!(d_zq3.iter().all(|&v| v == 0.0 && v.is_finite()));
    assert!(d_p03.iter().all(|&v| v == 0.0 && v.is_finite()));
    for p in heads3.params() {
        if p.name.starts_with("inv_dynamics.") {
            assert!(
                p.grad.iter().all(|&g| g == 0.0 && g.is_finite()),
                "non-zero grad on {}",
                p.name
            );
        }
    }
}

#[test]
fn v04_step_heads_and_boundary_emb_finite_diff() {
    let cfg = v4_tiny_cfg();
    let d = cfg.d_model;
    let eps = cfg.norm_eps as f32;

    // 1. Halting head finite diff.
    let mut rng = ChaCha20Rng::new(23);
    let mut heads = StepHeads::new(&cfg, &mut rng).unwrap().unwrap();
    let rows = 3usize;
    let p_step: Vec<f32> = (0..rows * d).map(|_| rng.next_normal_f32() * 0.4).collect();
    let halt_targets = [0.0f32, 1.0, 1.0];
    let (logits, _hcache) = heads.halting_fwd(&p_step, rows);
    let (_hl, d_hlogits) = bce_with_logits_masked_fwd_bwd(&logits, &halt_targets, None, 1.0);
    heads.zero_grad();
    let d_p_step = heads.halting_bwd(&p_step, &d_hlogits, rows);
    let hw_grad = heads.halting_weight.grad.clone();
    let hb_grad = heads.halting_bias.grad.clone();

    let halt_loss = |h: &StepHeads, ps: &[f32]| -> f32 {
        let (lg, _) = h.halting_fwd(ps, rows);
        bce_with_logits_masked_fwd_bwd(&lg, &halt_targets, None, 1.0).0
    };
    let mut ps_x = p_step.clone();
    check_fd(
        "halting_p_step",
        &mut ps_x,
        &d_p_step,
        FD_EPS,
        FD_TOL,
        |buf| halt_loss(&heads, buf),
    );
    let mut hw_x = heads.halting_weight.data.clone();
    check_fd(
        "halting_weight",
        &mut hw_x,
        &hw_grad,
        FD_EPS,
        FD_TOL,
        |buf| {
            let mut h = heads.clone();
            h.halting_weight.data = buf.to_vec();
            halt_loss(&h, &p_step)
        },
    );
    let mut hb_x = heads.halting_bias.data.clone();
    check_fd("halting_bias", &mut hb_x, &hb_grad, FD_EPS, FD_TOL, |buf| {
        let mut h = heads.clone();
        h.halting_bias.data = buf.to_vec();
        halt_loss(&h, &p_step)
    });

    // 2. Inverse dynamics head finite diff (d_z_q, d_p0, fc1, norm, all 3 heads).
    let batch = 3usize;
    let z_q: Vec<f32> = (0..batch * d)
        .map(|_| rng.next_normal_f32() * 0.5)
        .collect();
    let p0: Vec<f32> = (0..batch * d)
        .map(|_| rng.next_normal_f32() * 0.5)
        .collect();
    let dom = [0u16, STEP_QA_IGNORE_LABEL, 2];
    let con = [1u16, 3, STEP_QA_IGNORE_LABEL];
    let act = [4u16, 0, 2];
    let lambda_inv = 0.6f32;
    let mut inv_heads = heads.clone();
    inv_heads.zero_grad();
    let (_iloss, d_zq, d_p0, _icache) = inv_heads.inv_dyn_fwd_bwd(
        &z_q,
        &p0,
        InvDynLabels {
            domain: &dom,
            constraint: &con,
            action: &act,
        },
        batch,
        lambda_inv,
        1.0,
        eps,
    );
    let inv_eval = |h: &StepHeads, z: &[f32], p: &[f32]| -> f32 {
        let mut hc = h.clone();
        hc.zero_grad();
        hc.inv_dyn_fwd_bwd(
            z,
            p,
            InvDynLabels {
                domain: &dom,
                constraint: &con,
                action: &act,
            },
            batch,
            lambda_inv,
            1.0,
            eps,
        )
        .0
    };

    let mut z_x = z_q.clone();
    check_fd("inv_d_z_q", &mut z_x, &d_zq, FD_EPS, FD_TOL, |buf| {
        inv_eval(&heads, buf, &p0)
    });
    let mut p_x = p0.clone();
    check_fd("inv_d_p0", &mut p_x, &d_p0, FD_EPS, FD_TOL, |buf| {
        inv_eval(&heads, &z_q, buf)
    });

    let inv_names: Vec<String> = inv_heads
        .params()
        .into_iter()
        .filter(|p| p.name.starts_with("inv_dynamics."))
        .map(|p| p.name.clone())
        .collect();
    for pname in &inv_names {
        let ana = inv_heads
            .params()
            .into_iter()
            .find(|p| &p.name == pname)
            .unwrap()
            .grad
            .clone();
        let mut px = heads
            .params()
            .into_iter()
            .find(|p| &p.name == pname)
            .unwrap()
            .data
            .clone();
        check_fd(pname, &mut px, &ana, FD_EPS, FD_TOL, |buf| {
            let mut h = heads.clone();
            let target = h
                .params_mut()
                .into_iter()
                .find(|p| &p.name == pname)
                .unwrap();
            target.data = buf.to_vec();
            inv_eval(&h, &z_q, &p0)
        });
    }

    // 3. JEPAReasoner step_boundary_emb finite diff via prefill_and_rollout_fwd_cached_step(..., true).
    let backend = CpuBackend;
    let mut r_rng = ChaCha20Rng::new(99);
    let mut reasoner = JEPAReasoner::new_phase2_sst(&cfg, &mut r_rng).unwrap();
    let prefix_ids = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
    let b = 2usize;
    let t_max = 4usize;
    let valid_lens = [4usize, 4];
    let t0s = [3usize, 4];
    let rollout_ks = [3usize, 2];
    let max_k = 3usize;
    let target_w: Vec<f32> = (0..b * max_k * d)
        .map(|_| r_rng.next_normal_f32() * 0.5)
        .collect();

    let (out, cache) = reasoner
        .prefill_and_rollout_fwd_cached_step(
            &backend,
            &prefix_ids,
            b,
            t_max,
            &valid_lens,
            &t0s,
            &rollout_ks,
            false,
            None,
            false,
            None,
            true,
        )
        .unwrap();
    assert_eq!(out.max_steps, max_k);
    reasoner.zero_grad();
    reasoner
        .prefill_and_rollout_bwd(
            &backend,
            &cache,
            None,
            None,
            None,
            Some(&target_w),
            None,
            None,
        )
        .unwrap();
    let emb_grad = reasoner
        .step_heads
        .as_ref()
        .unwrap()
        .step_boundary_emb
        .grad
        .clone();
    assert!(
        emb_grad[..max_k * d].iter().any(|&v| v.abs() > 1e-6),
        "expected non-zero gradient on active step_boundary_emb rows"
    );
    assert!(
        emb_grad[max_k * d..].iter().all(|&v| v == 0.0),
        "expected exact zero gradient on unused step_boundary_emb rows"
    );

    let mut emb_x = reasoner
        .step_heads
        .as_ref()
        .unwrap()
        .step_boundary_emb
        .data
        .clone();
    check_fd(
        "step_boundary_emb",
        &mut emb_x,
        &emb_grad,
        FD_EPS,
        FD_TOL,
        |buf| {
            let mut r = reasoner.clone();
            r.step_heads.as_mut().unwrap().step_boundary_emb.data = buf.to_vec();
            let (o, _) = r
                .prefill_and_rollout_fwd_cached_step(
                    &backend,
                    &prefix_ids,
                    b,
                    t_max,
                    &valid_lens,
                    &t0s,
                    &rollout_ks,
                    false,
                    None,
                    false,
                    None,
                    true,
                )
                .unwrap();
            o.p_rollout
                .iter()
                .zip(target_w.iter())
                .map(|(&p, &w)| (p as f64) * (w as f64))
                .sum::<f64>() as f32
        },
    );
}

#[test]
fn v04_optimizer_routing_and_param_groups() {
    type Entry<'a> = (
        &'a str,
        Vec<usize>,
        ParamOptimKind,
        ParamOptimKind,
        f32,
        f32,
    );
    let entries: Vec<Entry<'_>> = vec![
        (
            "step_boundary_emb.weight",
            vec![4, 8],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfVocabLmo,
            2.0,
            0.0,
        ),
        (
            "step_slot_emb.weight",
            vec![4, 8],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfVocabLmo,
            3.0,
            0.0,
        ),
        (
            "halting_head.weight",
            vec![1, 8],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfRms1d,
            2.0,
            0.1,
        ),
        (
            "halting_head.bias",
            vec![1],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfRms1d,
            2.0,
            0.0,
        ),
        (
            "inv_dynamics.fc1.weight",
            vec![8, 24],
            ParamOptimKind::AsmMuon,
            ParamOptimKind::AsmMuon,
            2.0,
            0.1,
        ),
        (
            "inv_dynamics.norm.weight",
            vec![8],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfRms1d,
            2.0,
            0.0,
        ),
        (
            "inv_dynamics.domain_head.weight",
            vec![3, 8],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfRms1d,
            2.0,
            0.1,
        ),
        (
            "inv_dynamics.domain_head.bias",
            vec![3],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfRms1d,
            2.0,
            0.0,
        ),
        (
            "inv_dynamics.constraint_head.weight",
            vec![4, 8],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfRms1d,
            2.0,
            0.1,
        ),
        (
            "inv_dynamics.constraint_head.bias",
            vec![4],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfRms1d,
            2.0,
            0.0,
        ),
        (
            "inv_dynamics.action_head.weight",
            vec![5, 8],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfRms1d,
            2.0,
            0.1,
        ),
        (
            "inv_dynamics.action_head.bias",
            vec![5],
            ParamOptimKind::AdamW,
            ParamOptimKind::AfRms1d,
            2.0,
            0.0,
        ),
    ];

    let named_shapes: Vec<(&str, &[usize])> = entries
        .iter()
        .map(|(n, s, ..)| (*n, s.as_slice()))
        .collect();
    let meta = build_param_group_meta(&named_shapes, 0.1, 0.5, 2.0, 3.0);

    for (i, (name, shape, exp_opt, exp_af, exp_lr_scale, exp_wd)) in entries.iter().enumerate() {
        assert_eq!(
            classify_param_optimizer(name, shape),
            *exp_opt,
            "classify_param_optimizer({name})"
        );
        assert_eq!(
            classify_param_af_muon(name, shape),
            *exp_af,
            "classify_param_af_muon({name})"
        );
        assert!(
            (meta[i].lr_scale - *exp_lr_scale).abs() < 1e-6,
            "lr_scale({name}): got {} != {}",
            meta[i].lr_scale,
            exp_lr_scale
        );
        assert!(
            (meta[i].weight_decay - *exp_wd).abs() < 1e-6,
            "weight_decay({name}): got {} != {}",
            meta[i].weight_decay,
            exp_wd
        );
    }
}

#[test]
fn v04_ema_excludes_student_only_heads() {
    let cfg = v4_tiny_cfg();
    let mut rng_on = ChaCha20Rng::new(42);
    let mut rng_tg = ChaCha20Rng::new(42);
    let mut online = JEPAReasoner::new_phase2_sst(&cfg, &mut rng_on).unwrap();
    let mut target = JEPAReasoner::new_phase2_target(&cfg, &mut rng_tg).unwrap();

    assert!(online.step_heads.is_some());
    assert!(target.step_heads.is_none());
    assert!(
        online
            .named_params()
            .iter()
            .any(|(n, _)| is_v4_step_head_param(n))
    );
    assert!(
        target
            .named_params()
            .iter()
            .all(|(n, _)| !is_v4_step_head_param(n))
    );

    validate_ema_key_sets(&online.named_params(), &target.named_params()).unwrap();

    // Perturb online backbone and verify EMA updates target backbone without adding V4 keys.
    let before = target.tok_emb.data.clone();
    for v in online.tok_emb.data.iter_mut() {
        *v += 1.0;
    }
    let on_owned: Vec<(String, Vec<f32>)> = online
        .named_params()
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_vec()))
        .collect();
    let on_refs: Vec<(&str, &[f32])> = on_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    let mut tg_refs = target.named_params_mut();
    ema_update_backbone(&on_refs, &mut tg_refs, 0.5);
    drop(tg_refs);

    for (i, (&b, &a)) in before.iter().zip(target.tok_emb.data.iter()).enumerate() {
        assert!(
            ((a - b) - 0.5).abs() < 1e-5,
            "tok_emb[{i}]: expected delta 0.5, got {}",
            a - b
        );
    }
    assert!(
        target
            .named_params()
            .iter()
            .all(|(n, _)| !is_v4_step_head_param(n))
    );

    // Warm-resume from a core-only snapshot succeeds and reports missing V4 keys.
    let core_state: BTreeMap<String, _> = target.to_safetensors().unwrap();
    let mut fresh_online = JEPAReasoner::new_phase2_sst(&cfg, &mut ChaCha20Rng::new(77)).unwrap();
    let missing = fresh_online
        .load_safetensors_warm_resume(&core_state)
        .unwrap();
    assert!(!missing.is_empty());
    assert!(missing.iter().all(|k| is_v4_step_head_param(k)));

    // load_safetensors_ignore_v4_heads loads an online V4 snapshot into target cleanly.
    let online_state = online.to_safetensors().unwrap();
    let mut fresh_target =
        JEPAReasoner::new_phase2_target(&cfg, &mut ChaCha20Rng::new(88)).unwrap();
    fresh_target
        .load_safetensors_ignore_v4_heads(&online_state)
        .unwrap();
    assert_eq!(fresh_target.tok_emb.data, online.tok_emb.data);
}

#[test]
fn v04_dual_talker_step_slot_emb_keys_and_stage3a_bridge() {
    let mut cfg_v3 = v4_tiny_cfg();
    cfg_v3.step_max_k = 0;
    cfg_v3.domain_classes = 0;
    cfg_v3.constraint_classes = 0;
    cfg_v3.action_classes = 0;
    let dt_v3 = DualTalker::new(&cfg_v3, &mut ChaCha20Rng::new(5)).unwrap();
    assert!(dt_v3.step_slot_emb.is_none());
    assert!(
        !dt_v3
            .named_shapes()
            .iter()
            .any(|(n, _)| *n == "step_slot_emb.weight")
    );
    assert!(
        !dt_v3
            .to_safetensors()
            .unwrap()
            .contains_key("step_slot_emb.weight")
    );

    let cfg_v4 = v4_tiny_cfg();
    let dt_v4 = DualTalker::new(&cfg_v4, &mut ChaCha20Rng::new(5)).unwrap();
    assert!(dt_v4.step_slot_emb.is_some());
    let shapes = dt_v4.named_shapes();
    let slot_shape = shapes
        .iter()
        .find(|(n, _)| *n == "step_slot_emb.weight")
        .map(|(_, s)| *s)
        .expect("missing step_slot_emb.weight");
    assert_eq!(slot_shape, &[4, cfg_v4.d_model]);

    let state = dt_v4.to_safetensors().unwrap();
    assert!(state.contains_key("step_slot_emb.weight"));
    let mut dt_reloaded = DualTalker::new(&cfg_v4, &mut ChaCha20Rng::new(999)).unwrap();
    dt_reloaded.load_safetensors(&state).unwrap();
    assert_eq!(
        dt_reloaded.step_slot_emb.as_ref().unwrap().data,
        dt_v4.step_slot_emb.as_ref().unwrap().data
    );

    assert!(is_latent_bridge_param("step_slot_emb.weight"));
}

// --- Task 3: CPU Phase 2 --step-qa loop, CLI guards, telemetry, V3->V4 warm-resume ---

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("jepa_rs_v04_t3_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn v4_phase2_tiny_exp(with_v4: bool) -> ExperimentConfig {
    let mut cfg = ExperimentConfig {
        name: "v04_t3_tiny".to_string(),
        tier: "test".to_string(),
        ..ExperimentConfig::default()
    };
    cfg.model = v4_tiny_cfg();
    if !with_v4 {
        cfg.model.step_max_k = 0;
        cfg.model.domain_classes = 0;
        cfg.model.constraint_classes = 0;
        cfg.model.action_classes = 0;
    }
    cfg.train.batch_size = 2;
    cfg.train.grad_accum_steps = 1;
    cfg.train.lr = 1e-2;
    cfg.train.weight_decay = 0.01;
    cfg.train.warmup_steps = 1;
    cfg.train.max_steps = 4;
    cfg.train.grad_clip = 1.0;
    cfg.train.seed = 2026;
    cfg.train.ema_m_start = 0.5;
    cfg.train.ema_m_end = 0.9;
    cfg.train.cosine_k = 4.0;
    cfg.train.rollout_k_schedule = vec![2, 3];
    cfg.train.parallel_sst_frac = 0.5;
    cfg.train.rollout_loss_weight = 0.5;
    cfg.train.endpoint_loss_weight = 0.2;
    cfg.train.qa_align_frac = 0.0;
    cfg.train.use_vicreg_reg = false;
    cfg.train.use_sigreg = false;
    cfg.train.reg_mode = RegMode::WeakSigreg;
    cfg.train.lambda_sigreg = 0.05;
    cfg.train.sigreg_num_slices = 4;
    cfg.train.optimizer = OptimizerKind::AfMuon;
    cfg.train.checkpoint_every_steps = 1;
    cfg.train.checkpoint_every_minutes = 60;
    if with_v4 {
        cfg.train.step_qa_frac = 1.0;
        cfg.train.lambda_inv = 0.3;
        cfg.train.lambda_halt = 0.2;
    }
    cfg
}

fn write_tiny_shard_and_phase1(dir: &TempDir, cfg: &ExperimentConfig) -> (PathBuf, PathBuf) {
    let shards_dir = dir.path.join("shards");
    fs::create_dir_all(&shards_dir).unwrap();
    let mut tok_bytes = Vec::with_capacity(256 * 2);
    for i in 0..256u16 {
        tok_bytes.extend_from_slice(&(i % (cfg.model.vocab_size as u16)).to_le_bytes());
    }
    fs::write(shards_dir.join("train_000.bin"), tok_bytes).unwrap();

    let p1_path = dir.path.join("phase1.safetensors");
    let p1 = ReasonerPhase1::new(&cfg.model, &mut ChaCha20Rng::new(101)).unwrap();
    write_safetensors_atomic(&p1_path, &p1.to_safetensors().unwrap()).unwrap();
    (shards_dir, p1_path)
}

fn sample_step_qa_records() -> Vec<StepQaRecord> {
    vec![
        StepQaRecord {
            q_ids: vec![1, 5, 6, 7],
            domain_id: 0,
            constraint_id: 1,
            action_id: 2,
            step_spans: vec![(0, 3), (3, 2)],
            step_tok_ids: vec![8, 9, 10, 11, 12],
            ans_ids: vec![20, 2],
        },
        StepQaRecord {
            q_ids: vec![1, 13, 14],
            domain_id: 2,
            constraint_id: STEP_QA_IGNORE_LABEL,
            action_id: 4,
            step_spans: vec![(0, 2), (2, 2), (4, 1)],
            step_tok_ids: vec![15, 16, 17, 18, 19],
            ans_ids: vec![21, 2],
        },
        StepQaRecord {
            q_ids: vec![1, 3],
            domain_id: 1,
            constraint_id: 3,
            action_id: STEP_QA_IGNORE_LABEL,
            step_spans: vec![(0, 4)],
            step_tok_ids: vec![22, 23, 24, 25],
            ans_ids: vec![26],
        },
    ]
}

fn base_phase2_args(shards_dir: PathBuf, p1_path: PathBuf, ckpt_dir: PathBuf) -> Phase2Args {
    Phase2Args {
        shards_dir,
        qa_sst_path: None,
        qa_align_path: None,
        step_qa_path: None,
        phase1_ckpt: p1_path,
        ckpt_dir,
        device: "cpu".to_string(),
        grad_checkpointing: "off".to_string(),
        log_every: 0,
        resume: false,
        warm_resume_weights: None,
        rewarmup_steps: 0,
        max_steps: Some(4),
        phase2a_steps: None,
        phase2b_steps: None,
        weave_profile_out: None,
        weave_profile_steps: 1,
    }
}

#[test]
fn v04_load_filtered_step_qa_skips_overflow_without_truncating_and_errors_if_empty() {
    let cfg = v4_tiny_cfg(); // ctx_len=16, step_max_k=4

    // None returns empty Ok.
    assert!(load_filtered_step_qa(None, &cfg).unwrap().is_empty());

    // Mixed file: 1 valid record + 1 step_count overflow + 1 q_len+step_count overflow.
    let mixed = vec![
        StepQaRecord {
            q_ids: vec![1, 2, 3],
            domain_id: 1,
            constraint_id: 0,
            action_id: 2,
            step_spans: vec![(0, 2), (2, 2)],
            step_tok_ids: vec![4, 5, 6, 7],
            ans_ids: vec![],
        },
        StepQaRecord {
            q_ids: vec![1, 2],
            domain_id: 0,
            constraint_id: 0,
            action_id: 0,
            step_spans: vec![(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)], // 5 > step_max_k=4
            step_tok_ids: vec![1, 2, 3, 4, 5],
            ans_ids: vec![],
        },
        StepQaRecord {
            q_ids: vec![1; 15],
            domain_id: 0,
            constraint_id: 0,
            action_id: 0,
            step_spans: vec![(0, 1), (1, 1)], // 15 + 2 = 17 > ctx_len=16
            step_tok_ids: vec![10, 11],
            ans_ids: vec![],
        },
    ];
    let mixed_bytes = encode_step_qa(&mixed).unwrap();
    let mixed_file = TempFile::write("t3_mixed", &mixed_bytes);
    let kept = load_filtered_step_qa(Some(&mixed_file.path), &cfg).unwrap();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].step_spans.len(), 2);

    // All-overflow file must return Err(AppError::InvalidInput).
    let all_overflow = encode_step_qa(&mixed[1..]).unwrap();
    let overflow_file = TempFile::write("t3_all_overflow", &all_overflow);
    let err = load_filtered_step_qa(Some(&overflow_file.path), &cfg)
        .expect_err("expected InvalidInput when all step_qa records are skipped");
    assert!(
        matches!(err, AppError::InvalidInput(_)),
        "expected AppError::InvalidInput, got {err:?}"
    );
}

#[test]
fn v04_phase2_cli_step_qa_guards_and_zero_overhead_v3_compat() {
    let dummy_path = PathBuf::from("step_qa.jbin");

    // --step-qa with step_qa_frac == 0.0 -> Err(AppError::Config)
    let mut cfg_no_frac = v4_phase2_tiny_exp(true);
    cfg_no_frac.train.step_qa_frac = 0.0;
    let err = validate_phase2_step_qa_args(&cfg_no_frac, Some(&dummy_path))
        .expect_err("expected Config error when step_qa_frac == 0.0");
    assert!(
        matches!(err, AppError::Config(_)),
        "expected AppError::Config, got {err:?}"
    );
    assert!(
        err.to_string().contains("step_qa_frac"),
        "error message should mention step_qa_frac: {err}"
    );

    // --step-qa with step_max_k == 0 -> Err(AppError::Config)
    let mut cfg_no_k = v4_phase2_tiny_exp(false);
    cfg_no_k.train.step_qa_frac = 0.5;
    let err = validate_phase2_step_qa_args(&cfg_no_k, Some(&dummy_path))
        .expect_err("expected Config error when step_max_k == 0");
    assert!(
        matches!(err, AppError::Config(_)),
        "expected AppError::Config, got {err:?}"
    );
    assert!(
        err.to_string().contains("step_max_k"),
        "error message should mention step_max_k: {err}"
    );

    // step_qa_frac > 0.0 without --step-qa warns once and returns Ok.
    let cfg_warn = v4_phase2_tiny_exp(true);
    validate_phase2_step_qa_args(&cfg_warn, None).expect("warn-only when step_qa_path is None");

    // Default V3.1 JEPAReasoner has 0 V4 keys.
    let cfg_v3 = v4_phase2_tiny_exp(false);
    let r_v3 = JEPAReasoner::new_phase2_sst(&cfg_v3.model, &mut ChaCha20Rng::new(1)).unwrap();
    assert!(r_v3.step_heads.is_none());
    assert!(
        r_v3.to_safetensors()
            .unwrap()
            .keys()
            .all(|k| !is_v4_step_head_param(k))
    );
}

#[test]
fn v04_phase2_cpu_step_qa_e2e_and_telemetry() {
    let dir = TempDir::new("e2e");
    let cfg = v4_phase2_tiny_exp(true);
    let (shards_dir, p1_path) = write_tiny_shard_and_phase1(&dir, &cfg);
    let step_qa_path = dir.path.join("step_qa.jbin");
    fs::write(
        &step_qa_path,
        encode_step_qa(&sample_step_qa_records()).unwrap(),
    )
    .unwrap();

    let ckpt_dir = dir.path.join("ckpt_v4");
    let mut args = base_phase2_args(shards_dir, p1_path, ckpt_dir.clone());
    args.step_qa_path = Some(step_qa_path);
    args.max_steps = Some(4);

    let out_path = run_phase2(&cfg, &args, &CpuBackend).expect("run_phase2 with step_qa");
    assert!(out_path.is_file());

    let state_text = fs::read_to_string(ckpt_dir.join("latest").join("train_state.json")).unwrap();
    let state = parse_json(&state_text).unwrap();
    for key in ["step_jepa_loss", "inv_loss", "halt_loss", "train_loss"] {
        match state.get(key) {
            Some(JsonValue::Number(v)) => {
                assert!(v.is_finite(), "train_state.json {key} is not finite: {v}");
            }
            other => panic!("train_state.json missing numeric {key}, got {other:?}: {state_text}"),
        }
    }

    let metrics_text = fs::read_to_string(ckpt_dir.join("metrics.jsonl")).unwrap();
    assert!(!metrics_text.trim().is_empty());
    for line in metrics_text.lines() {
        let obj = parse_json(line).unwrap();
        for key in ["step_jepa_loss", "inv_loss", "halt_loss"] {
            assert!(
                matches!(obj.get(key), Some(JsonValue::Number(v)) if v.is_finite()),
                "metrics.jsonl line missing finite {key}: {line}"
            );
        }
    }

    let extra_tensors =
        read_safetensors(&ckpt_dir.join("latest").join("extra_tensors.safetensors")).unwrap();
    assert!(
        extra_tensors.keys().all(|k| !is_v4_step_head_param(k)),
        "target extra_tensors.safetensors must have 0 V4 keys"
    );

    let model_tensors =
        read_safetensors(&ckpt_dir.join("latest").join("model.safetensors")).unwrap();
    assert!(
        model_tensors.keys().any(|k| is_v4_step_head_param(k)),
        "online model.safetensors must include V4 head keys"
    );

    // Regression check: grad_accum_steps = 2 must report unscaled per-micro-step means
    // so step_jepa_loss + inv_loss + halt_loss + vicreg_loss + sigreg_loss == train_loss.
    let mut cfg_ga2 = cfg.clone();
    cfg_ga2.train.grad_accum_steps = 2;
    cfg_ga2.train.checkpoint_every_steps = 1;
    let ckpt_ga2 = dir.path.join("ckpt_v4_ga2");
    let mut args_ga2 = base_phase2_args(
        dir.path.join("shards"),
        dir.path.join("phase1.safetensors"),
        ckpt_ga2.clone(),
    );
    args_ga2.step_qa_path = Some(dir.path.join("step_qa.jbin"));
    args_ga2.max_steps = Some(2);
    run_phase2(&cfg_ga2, &args_ga2, &CpuBackend).expect("run_phase2 grad_accum=2");

    let metrics_ga2 = fs::read_to_string(ckpt_ga2.join("metrics.jsonl")).unwrap();
    let mut lines_ga2 = 0usize;
    for line in metrics_ga2.lines() {
        let obj = parse_json(line).unwrap();
        let num = |k: &str| match obj.get(k) {
            Some(JsonValue::Number(v)) if v.is_finite() => *v,
            other => panic!("ga2 metrics missing finite {k}: {other:?} in {line}"),
        };
        let sj = num("step_jepa_loss");
        let il = num("inv_loss");
        let hl = num("halt_loss");
        let vr = num("vicreg_loss");
        let sr = num("sigreg_loss");
        let tl = num("train_loss");
        assert!(
            sj > 0.0 && il > 0.0 && hl > 0.0,
            "expected positive Step-QA losses: {line}"
        );
        let sum = sj + il + hl + vr + sr;
        assert!(
            (sum - tl).abs() < 1e-5,
            "ga2 telemetry mismatch: sum={sum:.8} vs train_loss={tl:.8} (sj={sj}, il={il}, hl={hl}, vr={vr}, sr={sr})"
        );
        lines_ga2 += 1;
    }
    assert_eq!(lines_ga2, 2);
}

#[test]
fn v04_warm_resume_from_v3_and_strict_resume_v4() {
    let dir = TempDir::new("warm_resume");
    let cfg_v3 = v4_phase2_tiny_exp(false);
    let (shards_dir, p1_path) = write_tiny_shard_and_phase1(&dir, &cfg_v3);
    let step_qa_path = dir.path.join("step_qa.jbin");
    fs::write(
        &step_qa_path,
        encode_step_qa(&sample_step_qa_records()).unwrap(),
    )
    .unwrap();

    // 1. Save a V3.1 Phase 2 checkpoint (0 V4 keys).
    let v3_ckpt_dir = dir.path.join("ckpt_v3");
    let mut v3_args = base_phase2_args(shards_dir.clone(), p1_path.clone(), v3_ckpt_dir.clone());
    v3_args.max_steps = Some(2);
    run_phase2(&cfg_v3, &v3_args, &CpuBackend).expect("v3 phase2");
    let v3_latest = v3_ckpt_dir.join("latest");
    let v3_model = read_safetensors(&v3_latest.join("model.safetensors")).unwrap();
    assert!(v3_model.keys().all(|k| !is_v4_step_head_param(k)));

    // 2. Directly verify warm-resume preserves core backbone weights from V3.1 checkpoint.
    let cfg_v4 = v4_phase2_tiny_exp(true);
    let mut v4_probe = JEPAReasoner::new_phase2_sst(&cfg_v4.model, &mut ChaCha20Rng::new(777))
        .expect("v4 probe reasoner");
    let missing_v4 = v4_probe
        .load_safetensors_warm_resume(&v3_model)
        .expect("direct warm-resume v3 -> v4");
    assert!(
        !missing_v4.is_empty(),
        "expected missing V4 head keys when warm-resuming from V3.1"
    );
    let v4_probe_state = v4_probe.to_safetensors().unwrap();
    for key in ["tok_emb.weight", "blocks.0.attn.q_proj.weight"] {
        let src = v3_model
            .get(key)
            .unwrap_or_else(|| panic!("missing {key} in V3.1 model"));
        let dst = v4_probe_state
            .get(key)
            .unwrap_or_else(|| panic!("missing {key} in warm-resumed V4 model"));
        assert_eq!(src.dtype, dst.dtype, "dtype mismatch for {key}");
        assert_eq!(src.shape, dst.shape, "shape mismatch for {key}");
        assert_eq!(src.bytes, dst.bytes, "core weight {key} was not preserved");
    }

    // 3. Warm-resume V3.1 weights into a V4 config and run steps 3..4.
    let v4_ckpt_dir = dir.path.join("ckpt_v4");
    let mut v4_args = base_phase2_args(shards_dir.clone(), p1_path.clone(), v4_ckpt_dir.clone());
    v4_args.step_qa_path = Some(step_qa_path.clone());
    v4_args.warm_resume_weights = Some(v3_latest);
    v4_args.rewarmup_steps = 1;
    v4_args.max_steps = Some(4);
    run_phase2(&cfg_v4, &v4_args, &CpuBackend).expect("warm-resume v3 -> v4");

    let state_text =
        fs::read_to_string(v4_ckpt_dir.join("latest").join("train_state.json")).unwrap();
    let state = parse_json(&state_text).unwrap();
    assert_eq!(state.get("step"), Some(&JsonValue::Number(4.0)));

    // 3. Remove a V4 key from latest/model.safetensors and verify strict --resume fails with Format.
    let v4_model_path = v4_ckpt_dir.join("latest").join("model.safetensors");
    let mut v4_model = read_safetensors(&v4_model_path).unwrap();
    let removed = v4_model.remove("halting_head.weight");
    assert!(
        removed.is_some(),
        "expected halting_head.weight in V4 model"
    );
    write_safetensors_atomic(&v4_model_path, &v4_model).unwrap();

    let mut resume_args = base_phase2_args(shards_dir, p1_path, v4_ckpt_dir);
    resume_args.step_qa_path = Some(step_qa_path);
    resume_args.resume = true;
    resume_args.max_steps = Some(5);
    let err = run_phase2(&cfg_v4, &resume_args, &CpuBackend)
        .expect_err("expected strict --resume to reject missing V4 key");
    assert!(
        matches!(err, AppError::Format(_)),
        "expected AppError::Format, got {err:?}"
    );
}
