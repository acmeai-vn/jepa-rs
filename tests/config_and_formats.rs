use std::fs;
use std::path::PathBuf;

use jepa_rs::backend::DeviceSpec;
use jepa_rs::config::{DataConfig, parse_config_str};
use jepa_rs::io::memmap::{discover_train_shards, discover_val_shards};

#[test]
fn test_config_allows_omitted_or_partial_data_and_has_no_private_defaults() {
    let minimal = "name: open_test\ntier: small\nmodel:\n  vocab_size: 256\n";
    let cfg = parse_config_str(minimal).unwrap();
    assert!(cfg.data.is_none());

    let partial = "name: open_test\ntier: small\ndata:\n  bg_ratio: 0.5\n";
    let cfg_partial = parse_config_str(partial).unwrap();
    let data = cfg_partial.data.unwrap();
    assert!(data.domain_weights.is_empty());

    let bad_zero = "name: t\ntier: s\ndata:\n  domain_weights:\n    books: 0\n";
    assert!(parse_config_str(bad_zero).is_err());

    let def = DataConfig::default();
    assert!(def.domain_weights.is_empty());
    assert!(def.drive_root.is_empty());
    assert!(def.local_cache_dir.is_empty());
}

#[test]
fn test_device_spec_parses_ordinals_and_rejects_invalid() {
    assert_eq!(DeviceSpec::parse("cpu").unwrap(), DeviceSpec::Cpu);
    assert_eq!(DeviceSpec::parse("cuda").unwrap(), DeviceSpec::Cuda(0));
    assert_eq!(DeviceSpec::parse("cuda:0").unwrap(), DeviceSpec::Cuda(0));
    assert_eq!(DeviceSpec::parse("cuda:3").unwrap(), DeviceSpec::Cuda(3));
    for bad in [
        "", "mps", "cuda:", "cuda:-1", "cuda:+1", "cuda:abc", "cpu:0",
    ] {
        assert!(
            DeviceSpec::parse(bad).is_err(),
            "expected error for {bad:?}"
        );
    }
}

#[test]
fn test_discover_train_and_val_shards_isolates_mixed_directory() {
    let dir = std::env::temp_dir().join(format!("jepa_rs_shards_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for name in [
        "train_001.bin",
        "train_000.bin",
        "val_000.bin",
        "test_000.bin",
        "notes.txt",
    ] {
        fs::write(dir.join(name), [0u8; 16]).unwrap();
    }
    let train: Vec<String> = discover_train_shards(&dir)
        .unwrap()
        .into_iter()
        .map(|p: PathBuf| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(train, vec!["train_000.bin", "train_001.bin"]);

    let val: Vec<String> = discover_val_shards(&dir, None)
        .unwrap()
        .into_iter()
        .map(|p: PathBuf| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(val, vec!["val_000.bin"]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_discover_shards_fallbacks_and_empty_errors() {
    let base = std::env::temp_dir().join(format!("jepa_rs_shards_fb_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let generic = base.join("generic");
    let val_override = base.join("val_override");
    let empty = base.join("empty");
    fs::create_dir_all(&generic).unwrap();
    fs::create_dir_all(&val_override).unwrap();
    fs::create_dir_all(&empty).unwrap();

    for name in ["shard_b.bin", "shard_a.bin"] {
        fs::write(generic.join(name), [0u8; 16]).unwrap();
    }
    let train_fb: Vec<String> = discover_train_shards(&generic)
        .unwrap()
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(train_fb, vec!["shard_a.bin", "shard_b.bin"]);
    assert!(discover_val_shards(&generic, None).unwrap().is_empty());

    for name in ["other.bin", "val_002.bin", "val_001.bin"] {
        fs::write(val_override.join(name), [0u8; 16]).unwrap();
    }
    let val_pref: Vec<String> = discover_val_shards(&generic, Some(&val_override))
        .unwrap()
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(val_pref, vec!["val_001.bin", "val_002.bin"]);

    let val_fb: Vec<String> = discover_val_shards(&empty, Some(&generic))
        .unwrap()
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(val_fb, vec!["shard_a.bin", "shard_b.bin"]);

    assert!(discover_train_shards(&empty).is_err());
    assert!(discover_val_shards(&generic, Some(&empty)).is_err());

    let empty_key = "name: t\ntier: s\ndata:\n  domain_weights:\n    '   ': 2\n";
    assert!(parse_config_str(empty_key).is_err());
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_discover_shards_case_insensitive_and_boundary_safety() {
    let base = std::env::temp_dir().join(format!("jepa_rs_shards_case_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let upper = base.join("upper");
    let eval_only = base.join("eval_only");
    let boundary = base.join("boundary");
    fs::create_dir_all(&upper).unwrap();
    fs::create_dir_all(&eval_only).unwrap();
    fs::create_dir_all(&boundary).unwrap();

    for name in ["TRAIN_000.BIN", "VAL_000.BIN", "TEST_000.BIN"] {
        fs::write(upper.join(name), [0u8; 16]).unwrap();
    }
    let upper_train: Vec<String> = discover_train_shards(&upper)
        .unwrap()
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(upper_train, vec!["TRAIN_000.BIN"]);
    let upper_val: Vec<String> = discover_val_shards(&upper, None)
        .unwrap()
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(upper_val, vec!["VAL_000.BIN"]);

    for name in ["val_000.bin", "VAL_001.BIN", "test_000.bin", "val.bin"] {
        fs::write(eval_only.join(name), [0u8; 16]).unwrap();
    }
    assert!(
        discover_train_shards(&eval_only).is_err(),
        "eval-only directory must be rejected for training"
    );

    for name in ["values_000.bin", "val_000.bin", "test-000.bin", "val.bin"] {
        fs::write(boundary.join(name), [0u8; 16]).unwrap();
    }
    let boundary_train: Vec<String> = discover_train_shards(&boundary)
        .unwrap()
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(boundary_train, vec!["values_000.bin"]);
    let boundary_val: Vec<String> = discover_val_shards(&boundary, None)
        .unwrap()
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(boundary_val, vec!["val.bin", "val_000.bin"]);

    let _ = fs::remove_dir_all(&base);
}

use jepa_rs::cuda_build_spec::{parse_nvcc_list_gpu_code, resolve_cuda_arch_flags};

#[test]
fn test_parse_nvcc_list_gpu_code_handles_suffixes_and_sorts() {
    let sample = "sm_75\nsm_80\nsm_86\nsm_89\nsm_90\nsm_90a\nsm_100\nsm_100a\nsm_120\n";
    assert_eq!(
        parse_nvcc_list_gpu_code(sample),
        vec![75, 80, 86, 89, 90, 100, 120]
    );
}

#[test]
fn test_resolve_cuda_arch_flags_default_native_custom_and_invalid() {
    // Toolkit supporting up to sm_90 -> emits sm_80, sm_86, sm_89, and [sm_90,compute_90]
    let flags_12_4 = resolve_cuda_arch_flags(None, Some(&[75, 80, 86, 89, 90])).unwrap();
    assert_eq!(
        flags_12_4,
        vec![
            "-gencode",
            "arch=compute_80,code=sm_80",
            "-gencode",
            "arch=compute_86,code=sm_86",
            "-gencode",
            "arch=compute_89,code=sm_89",
            "-gencode",
            "arch=compute_90,code=[sm_90,compute_90]",
        ]
    );

    // Native single-GPU fast build
    assert_eq!(
        resolve_cuda_arch_flags(Some(" native "), Some(&[80, 89])).unwrap(),
        vec!["-arch=native"]
    );

    // Messy user list with sm_ prefix, whitespace, duplicates
    let custom = resolve_cuda_arch_flags(Some(" sm_89 , 86, sm_86 "), None).unwrap();
    assert_eq!(
        custom,
        vec![
            "-gencode",
            "arch=compute_86,code=sm_86",
            "-gencode",
            "arch=compute_89,code=[sm_89,compute_89]",
        ]
    );

    // Supports Turing sm_75 (FP16 Tensor Core) and rejects pre-Turing (< 75) or malformed entries
    assert_eq!(
        resolve_cuda_arch_flags(Some("75"), None).unwrap(),
        vec!["-gencode", "arch=compute_75,code=[sm_75,compute_75]"]
    );
    for bad in ["", "   ", "70", "sm_60", "80,70", "80,abc", "80,"] {
        assert!(
            resolve_cuda_arch_flags(Some(bad), None).is_err(),
            "expected error for JEPA_CUDA_ARCHS={bad:?}"
        );
    }
}

use jepa_rs::backend::plan_sigreg_smem;

#[test]
fn test_plan_sigreg_smem_adapts_to_sm86_99kb_and_sm80_163kb_caps() {
    let sm86_cap: u32 = 99 * 1024;
    let sm80_cap: u32 = 163 * 1024;

    // Small batch (n_samples = 1024, knots = 17): (32 + 34 + 1024) * 8 = 8720 B -> cached on sm_86
    let (cached, bytes) = plan_sigreg_smem(1024, 17, sm86_cap).unwrap();
    assert!(cached);
    assert_eq!(bytes, ((32 + 34 + 1024) * 8) as u32);

    // Constrained opt-in smem (e.g. 16 KB cap with n_samples = 3000): falls back to uncached (528 B)
    let (cached_tight, bytes_tight) = plan_sigreg_smem(3000, 17, 16 * 1024).unwrap();
    assert!(!cached_tight);
    assert_eq!(bytes_tight, ((32 + 34) * 8) as u32);

    // > 4096 samples never caches s_u even on A100
    let (cached_large, bytes_large) = plan_sigreg_smem(8192, 17, sm80_cap).unwrap();
    assert!(!cached_large);
    assert_eq!(bytes_large, ((32 + 34) * 8) as u32);

    // Pathological num_knots exceeding device opt-in smem errors cleanly
    assert!(plan_sigreg_smem(64, 10_000, sm86_cap).is_err());
}

use jepa_rs::backend::{GradCheckpointMode, estimate_dual_checkpointing};
use jepa_rs::config::ModelConfig;

#[test]
fn test_estimate_dual_checkpointing_enables_on_16gb_and_disables_on_80gb() {
    let m = ModelConfig {
        dual_enc_layers: 4,
        dual_dec_layers: 12,
        ..ModelConfig::default()
    };

    // 16 GiB free (e.g., Colab L4 / RTX 4080) with B=16, T=1024, 12L DualTalker -> Auto turns ON
    let (dec_16g, est_16g) = estimate_dual_checkpointing(
        GradCheckpointMode::Auto,
        16 * 1024 * 1024 * 1024,
        16 * 1024 * 1024 * 1024,
        &m,
        16,
        32,
    )
    .unwrap();
    assert!(
        dec_16g.prefill_checkpoint,
        "expected checkpointing ON for 16 GiB: {est_16g:?}"
    );
    assert!(!dec_16g.rollout_checkpoint);

    // 80 GiB free (e.g., A100-80GB / H100) -> Auto stays OFF for maximum speed
    let (dec_80g, est_80g) = estimate_dual_checkpointing(
        GradCheckpointMode::Auto,
        80 * 1024 * 1024 * 1024,
        80 * 1024 * 1024 * 1024,
        &m,
        16,
        32,
    )
    .unwrap();
    assert!(
        !dec_80g.prefill_checkpoint,
        "expected checkpointing OFF for 80 GiB: {est_80g:?}"
    );
    assert!(!dec_80g.rollout_checkpoint);

    // Explicit overrides always win
    let (forced_on, _) = estimate_dual_checkpointing(
        GradCheckpointMode::On,
        80 * 1024 * 1024 * 1024,
        80 * 1024 * 1024 * 1024,
        &m,
        16,
        32,
    )
    .unwrap();
    assert!(forced_on.prefill_checkpoint);
    assert!(!forced_on.rollout_checkpoint);

    let (forced_off, _) = estimate_dual_checkpointing(
        GradCheckpointMode::Off,
        16 * 1024 * 1024 * 1024,
        16 * 1024 * 1024 * 1024,
        &m,
        16,
        32,
    )
    .unwrap();
    assert!(!forced_off.prefill_checkpoint);
    assert!(!forced_off.rollout_checkpoint);
}

use jepa_rs::config::load_config;
use std::path::Path;
use std::process::Command;

#[test]
fn test_shipped_preset_configs_load_without_data_block() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("configs");
    for name in ["tiny_cpu.yaml", "small_16gb_gpu.yaml", "base_40gb_gpu.yaml"] {
        let cfg = load_config(&root.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            cfg.data.is_none(),
            "{name} should omit domain-specific data block"
        );
    }
}

#[test]
fn test_cli_help_and_rejection_of_removed_or_bad_device_flags() {
    let exe = env!("CARGO_BIN_EXE_jepa-rs");
    let help = Command::new(exe).arg("--help").output().unwrap();
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    for cmd in [
        "jepa-rs phase1",
        "jepa-rs phase2",
        "jepa-rs mono",
        "jepa-rs dual",
        "jepa-rs self-test",
        "jepa-rs parity",
    ] {
        assert!(help_txt.contains(cmd), "missing {cmd} in --help");
    }
    assert!(!help_txt.contains("parity-dump"));

    for sub in ["phase1", "phase2", "mono", "dual", "self-test", "parity"] {
        for flag in ["--help", "-h"] {
            let sub_help = Command::new(exe).args([sub, flag]).output().unwrap();
            assert!(
                sub_help.status.success(),
                "expected success for {sub} {flag}: {:?}",
                sub_help.status
            );
            let sub_txt = String::from_utf8_lossy(&sub_help.stdout);
            assert!(
                sub_txt.contains(&format!("jepa-rs {sub}")),
                "missing 'jepa-rs {sub}' in `{sub} {flag}` output"
            );
        }
    }

    let removed = Command::new(exe).arg("parity-dump").output().unwrap();
    assert!(!removed.status.success());

    let bad_dev = Command::new(exe)
        .args(["self-test", "--device", "cuda:-1"])
        .output()
        .unwrap();
    assert!(!bad_dev.status.success());

    let weave_no_feat = Command::new(exe)
        .args([
            "self-test",
            "--device",
            "cuda",
            "--weave-profile-out",
            "trace.json",
        ])
        .output()
        .unwrap();
    assert!(!weave_no_feat.status.success());
    let stderr = String::from_utf8_lossy(&weave_no_feat.stderr);
    assert!(
        stderr.contains("--features cuda,weave-profile"),
        "expected rebuild hint, got: {stderr}"
    );
}
