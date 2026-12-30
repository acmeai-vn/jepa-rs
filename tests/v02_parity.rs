use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use jepa_rs::config::{ExperimentConfig, ModelConfig, RegMode, TrainConfig};
use jepa_rs::io::json::parse_json;
use jepa_rs::train::parity::{
    DivergenceCategory, ParityArgs, ParityMode, classify_stage, compare_stages,
    compute_stage_metrics, run_parity,
};

fn tmp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jepa_rs_v02_parity_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny_config(
    reg_mode: RegMode,
    endpoint_loss_weight: f64,
    context_dropout_p: f64,
) -> ExperimentConfig {
    ExperimentConfig {
        name: "tiny_parity".to_string(),
        tier: "test".to_string(),
        data: None,
        model: ModelConfig {
            vocab_size: 32,
            ctx_len: 16,
            d_model: 16,
            n_heads: 2,
            d_ff: 32,
            n_layers: 2,
            mono_layers: 1,
            dual_enc_layers: 1,
            dual_dec_layers: 2,
            latent_steps: 4,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        },
        train: TrainConfig {
            use_vicreg_reg: true,
            use_sigreg: true,
            lambda_sigreg: 0.25,
            sigreg_num_slices: 16,
            reg_mode,
            endpoint_loss_weight,
            context_dropout_p,
            batch_size: 2,
            ..TrainConfig::default()
        },
    }
}

fn write_tiny_yaml(path: &std::path::Path, context_dropout_p: f64) {
    let yaml = format!(
        "\
name: tiny_parity_cli
tier: smoke

model:
  vocab_size: 32
  ctx_len: 16
  d_model: 16
  n_heads: 2
  d_ff: 32
  n_layers: 2
  mono_layers: 1
  dual_enc_layers: 1
  dual_dec_layers: 2
  latent_steps: 4
  rope_theta: 10000.0
  norm_eps: 1e-6
  tie_embeddings: true

train:
  ema_m_start: 0.98
  ema_m_end: 0.996
  cosine_k: 4.0
  rollout_k_schedule: [2, 4]
  parallel_sst_frac: 0.40
  rollout_loss_weight: 0.65
  endpoint_loss_weight: 0.15
  qa_align_frac: 0.10
  phase2b_replay_frac: 0.25
  use_vicreg_reg: true
  lambda_var: 0.40
  lambda_cov: 0.02
  lambda_unif: 0.15
  use_sigreg: true
  reg_mode: weak_sigreg
  lambda_sigreg: 0.25
  sigreg_num_slices: 16
  answer_align_weight: 0.50
  use_multilayer_latents: true
  stage3a_freeze_frac: 0.10
  dual_decoder_lr_scale: 1.0
  reasoner_lora_rank: 4
  reasoner_lora_alpha: 8.0
  reasoner_lora_layers: 1
  reasoner_lora_lr_scale: 0.25
  latent_anchor_weight: 0.10
  context_dropout_p: {context_dropout_p}
  batch_size: 2
  grad_accum_steps: 1
  lr: 3e-4
  weight_decay: 0.1
  warmup_steps: 4
  max_steps: 10
  grad_clip: 1.0
  seed: 20261229
  bf16: false
  grad_checkpointing: false
  checkpoint_every_steps: 5
  checkpoint_every_minutes: 10
"
    );
    fs::write(path, yaml).unwrap();
}

#[test]
fn test_parity_detects_first_divergent_stage_and_classifies_root_cause() {
    let base = vec![1.0f32, -2.0, 0.5, 3.0, -1.5, 2.5];

    // Matching vectors -> Ok, passed == true, first_divergent_stage == None.
    let ok_rep = compare_stages(
        "phase2",
        &[
            ("embed", &base, &base),
            ("L0.post_attn", &base, &base),
            ("L1.post_attn", &base, &base),
        ],
        1e-3,
        5e-2,
    );
    assert!(ok_rep.passed);
    assert_eq!(ok_rep.first_divergent_stage, None);
    assert_eq!(ok_rep.first_divergent_category, DivergenceCategory::Ok);

    // NaN injection at L1.post_attn -> NanOrInf, first_divergent_stage == Some("L1.post_attn").
    let mut with_nan = base.clone();
    with_nan[2] = f32::NAN;
    let nan_rep = compare_stages(
        "phase2",
        &[
            ("embed", &base, &base),
            ("L1.post_attn", &base, &with_nan),
            ("logits", &base, &with_nan),
        ],
        1e-3,
        5e-2,
    );
    assert!(!nan_rep.passed);
    assert_eq!(
        nan_rep.first_divergent_stage.as_deref(),
        Some("L1.post_attn")
    );
    assert_eq!(
        nan_rep.first_divergent_category,
        DivergenceCategory::NanOrInf
    );

    // Reversed vector (cos < 0.90) -> LayoutOrIndexing.
    let rev: Vec<f32> = base.iter().copied().rev().collect();
    let rev_m = compute_stage_metrics(&base, &rev);
    assert!(rev_m.cosine_sim < 0.90);
    let (rev_ok, rev_cat) = classify_stage(&rev_m, 1e-3, 5e-2);
    assert!(!rev_ok);
    assert_eq!(rev_cat, DivergenceCategory::LayoutOrIndexing);

    // Scaled vector 1.05 * x (cos == 1.0, rel_l2 == 0.05) -> NormOrScaleMismatch.
    let scaled: Vec<f32> = base.iter().map(|&v| v * 1.05).collect();
    let sc_m = compute_stage_metrics(&base, &scaled);
    assert!((sc_m.cosine_sim - 1.0).abs() < 1e-6);
    assert!((sc_m.rel_l2_err - 0.05).abs() < 1e-5);
    let (sc_ok, sc_cat) = classify_stage(&sc_m, 1e-3, 5e-2);
    assert!(!sc_ok);
    assert_eq!(sc_cat, DivergenceCategory::NormOrScaleMismatch);

    // Small noise exceeding abs_tol (rel_l2 <= 0.02) -> Bf16RoundingDrift.
    let noisy = vec![1.0f32, -2.0, 0.56, 3.0, -1.5, 2.5];
    let n_m = compute_stage_metrics(&base, &noisy);
    assert!(n_m.cosine_sim >= 0.90);
    assert!(n_m.rel_l2_err <= 0.02);
    assert!(n_m.max_abs_err > 5e-2);
    let (n_ok, n_cat) = classify_stage(&n_m, 1e-3, 5e-2);
    assert!(!n_ok);
    assert_eq!(n_cat, DivergenceCategory::Bf16RoundingDrift);
}

#[test]
fn test_parity_cli_all_four_modes_cpu_and_json_out() {
    let dir = tmp_dir("all_modes");
    let cfg_path = dir.join("tiny.yaml");
    write_tiny_yaml(&cfg_path, 0.0);
    let exe = env!("CARGO_BIN_EXE_jepa-rs");

    for mode in ["phase1", "phase2", "mono", "dual"] {
        let json_path = dir.join(format!("{mode}.json"));
        let out = Command::new(exe)
            .args([
                "parity",
                "--config",
                cfg_path.to_str().unwrap(),
                "--mode",
                mode,
                "--device",
                "cpu",
                "--json-out",
                json_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "mode {mode} failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let raw = fs::read_to_string(&json_path).unwrap();
        let parsed = parse_json(&raw).unwrap();
        assert_eq!(parsed.get("passed").and_then(|v| v.as_bool()), Some(true));
        let phases = parsed.get("phases").and_then(|v| v.as_array()).unwrap();
        assert_eq!(phases.len(), 1);
        let stages = phases[0].get("stages").and_then(|v| v.as_array()).unwrap();
        let stage_names: Vec<&str> = stages
            .iter()
            .filter_map(|s| s.get("stage").and_then(|v| v.as_str()))
            .collect();
        assert!(
            stage_names.iter().any(|s| s.starts_with("grad.")),
            "mode {mode} missing grad.* stage: {stage_names:?}"
        );
        assert!(
            stage_names.contains(&"param_grads.all"),
            "mode {mode} missing param_grads.all stage: {stage_names:?}"
        );
        match mode {
            "phase1" => {
                for expected in [
                    "embed",
                    "blocks.0.post_attn",
                    "blocks.0.post_mlp",
                    "norm_f",
                    "logits",
                    "loss",
                ] {
                    assert!(
                        stage_names.contains(&expected),
                        "phase1 missing {expected}: {stage_names:?}"
                    );
                }
            }
            "phase2" => {
                for expected in [
                    "embed",
                    "blocks.0.post_attn",
                    "blocks.0.post_mlp",
                    "norm_f",
                    "predictor",
                    "rollout_step_0",
                    "loss",
                ] {
                    assert!(
                        stage_names.contains(&expected),
                        "phase2 missing {expected}: {stage_names:?}"
                    );
                }
            }
            "mono" => {
                for expected in [
                    "latent_in",
                    "blocks.0.post_attn",
                    "blocks.0.post_mlp",
                    "logits",
                    "loss",
                ] {
                    assert!(
                        stage_names.contains(&expected),
                        "mono missing {expected}: {stage_names:?}"
                    );
                }
            }
            "dual" => {
                for expected in [
                    "enc_out",
                    "dec_blocks.0.post_attn",
                    "dec_blocks.0.post_cross_attn",
                    "dec_blocks.0.post_mlp",
                    "logits",
                    "loss",
                ] {
                    assert!(
                        stage_names.contains(&expected),
                        "dual missing {expected}: {stage_names:?}"
                    );
                }
            }
            _ => unreachable!(),
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_parity_cli_dual_cpu_overrides_dropout_and_writes_json() {
    let dir = tmp_dir("dual_dropout");
    let cfg_path = dir.join("tiny_drop.yaml");
    let json_path = dir.join("dual.json");
    write_tiny_yaml(&cfg_path, 0.35);
    let exe = env!("CARGO_BIN_EXE_jepa-rs");

    let out = Command::new(exe)
        .args([
            "parity",
            "--config",
            cfg_path.to_str().unwrap(),
            "--mode",
            "dual",
            "--device",
            "cpu",
            "--json-out",
            json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "dual parity failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("context_dropout_p=0.0"),
        "expected context_dropout_p=0.0 notice in stdout, got:\n{stdout}"
    );
    let raw = fs::read_to_string(&json_path).unwrap();
    let parsed = parse_json(&raw).unwrap();
    assert_eq!(parsed.get("passed").and_then(|v| v.as_bool()), Some(true));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_parity_phase2_with_weak_sigreg_and_polarreg_and_endpoint() {
    for reg_mode in [RegMode::WeakSigreg, RegMode::PolarReg] {
        let cfg = tiny_config(reg_mode, 0.25, 0.0);
        let args = ParityArgs {
            mode: ParityMode::Phase2,
            device: "cpu".to_string(),
            ckpt_path: None,
            target_ckpt_path: None,
            seed: 20261229,
            cos_tol: 1e-3,
            abs_tol: 5e-2,
            json_out: None,
        };
        let rep = run_parity(&cfg, &args).unwrap();
        assert!(
            rep.passed,
            "phase2 parity failed for reg_mode={reg_mode:?}:\n{}",
            rep.format_table()
        );
        let ph = &rep.phases[0];
        assert!(ph.stages.iter().any(|s| s.stage == "rollout_step_0"));
        assert!(ph.stages.iter().any(|s| s.stage == "loss"));
        assert!(ph.stages.iter().any(|s| s.stage.starts_with("grad.")));
        assert!(ph.stages.iter().any(|s| s.stage == "param_grads.all"));
        assert!(rep.to_json_value().get("passed").and_then(|v| v.as_bool()) == Some(true));
    }
}
