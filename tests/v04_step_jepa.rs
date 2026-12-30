use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use jepa_rs::AppError;
use jepa_rs::config::{ModelConfig, TrainConfig, parse_config_str};
use jepa_rs::io::qa_pack::{
    JBIN_MAGIC, JBIN_VERSION, JBIN_VERSION_V2, KIND_MONO_PROBE, KIND_STEP_QA,
    STEP_QA_IGNORE_LABEL, StepQaRecord, encode_step_qa, load_step_qa,
    validate_and_filter_step_qa,
};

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
