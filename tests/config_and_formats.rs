use std::fs;
use std::path::PathBuf;

use jepa_rs::backend::DeviceSpec;
use jepa_rs::config::{parse_config_str, DataConfig};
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
    for bad in ["", "mps", "cuda:", "cuda:-1", "cuda:+1", "cuda:abc", "cpu:0"] {
        assert!(DeviceSpec::parse(bad).is_err(), "expected error for {bad:?}");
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
