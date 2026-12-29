use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use jepa_rs::AppError;
use jepa_rs::io::json::{JsonValue, parse_json, to_json_string};
use jepa_rs::io::memmap::MemmapShardDataset;
use jepa_rs::io::qa_pack::{load_mono_probe, load_qa_align, load_qa_dual, load_qa_sst};
use jepa_rs::io::safetensors::{
    DType, TensorData, read_safetensors, restore_tied_tok_emb, write_safetensors_atomic,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(prefix: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jepa_io_test_{prefix}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn push_jbin_header(buf: &mut Vec<u8>, magic: &[u8; 4], version: u32, kind: u32, count: u32) {
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&kind.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
}

fn write_u16_shard(path: &Path, tokens: &[u16]) {
    let mut bytes = Vec::with_capacity(tokens.len() * 2);
    for &t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn test_json_roundtrip_unicode_and_floats() {
    let mut inner = BTreeMap::new();
    inner.insert(
        "note".to_string(),
        JsonValue::String("Xin chào thế giới\n\"hòa bình\"\\x\t✨".to_string()),
    );
    inner.insert("tiny".to_string(), JsonValue::Number(1.25e-6));
    inner.insert("neg_sci".to_string(), JsonValue::Number(-3.5e10));
    inner.insert("flag_true".to_string(), JsonValue::Bool(true));
    inner.insert("flag_false".to_string(), JsonValue::Bool(false));
    inner.insert("empty".to_string(), JsonValue::Null);
    inner.insert(
        "arr".to_string(),
        JsonValue::Array(vec![
            JsonValue::Number(0.0),
            JsonValue::Number(42.0),
            JsonValue::String("tài liệu".to_string()),
        ]),
    );
    let root = JsonValue::Object(inner);

    let encoded = to_json_string(&root);
    assert!(encoded.contains("Xin chào thế giới"));
    let decoded = parse_json(&encoded).unwrap();
    assert_eq!(decoded, root);

    // Surrogate pair escape handling (U+1F600 😀 = \uD83D\uDE00)
    let emoji = parse_json(r#""\uD83D\uDE00""#).unwrap();
    assert_eq!(emoji, JsonValue::String("😀".to_string()));

    // Invalid JSON rejected (including non-ASCII inside \u escape)
    for bad in [
        "",
        "{",
        "{\"a\":1,}",
        "01",
        "NaN",
        "{\"a\":1} extra",
        "[1,2] x",
        "\"\\x\"",
        "\"\\uéa\"",
        "\"\\uD83D\"",
        "{\"a\":1,\"a\":2}",
    ] {
        assert!(
            matches!(parse_json(bad), Err(AppError::Format(_))),
            "expected Format error for {bad:?}"
        );
    }
}

#[test]
fn test_safetensors_atomic_roundtrip_f32_bf16_and_dedup() {
    let dir = TempDirGuard(make_temp_dir("safetensors"));
    let path = dir.0.join("weights.safetensors");

    let f32_vals = vec![0.0f32, 1.5, -2.25, std::f32::consts::PI, 1e-4, -42.0];
    let bf16_vals = vec![0.0f32, 1.0, -0.5, 2.75, 0.125, -3.5];
    let f16_vals = vec![0.5f32, -1.25, 2.0, 0.0];

    let mut tensors = BTreeMap::new();
    tensors.insert(
        "norm_f.weight".to_string(),
        TensorData::from_f32(vec![2, 3], &f32_vals, DType::F32).unwrap(),
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        TensorData::from_f32(vec![3, 2], &bf16_vals, DType::BF16).unwrap(),
    );
    tensors.insert(
        "half_buf".to_string(),
        TensorData::from_f32(vec![4], &f16_vals, DType::F16).unwrap(),
    );
    assert!(matches!(
        TensorData::from_f32(vec![2], &[1.0, 2.0], DType::I32),
        Err(AppError::InvalidInput(_))
    ));

    write_safetensors_atomic(&path, &tensors).unwrap();

    // No temp files remain after atomic rename
    let entries: Vec<_> = fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["weights.safetensors".to_string()]);

    let loaded = read_safetensors(&path).unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded["norm_f.weight"].dtype, DType::F32);
    assert_eq!(loaded["norm_f.weight"].shape, vec![2, 3]);
    assert_eq!(loaded["norm_f.weight"].to_f32_vec().unwrap(), f32_vals);

    assert_eq!(loaded["lm_head.weight"].dtype, DType::BF16);
    let bf16_roundtrip = loaded["lm_head.weight"].to_f32_vec().unwrap();
    assert_eq!(bf16_roundtrip.len(), bf16_vals.len());
    for (a, b) in bf16_roundtrip.iter().zip(bf16_vals.iter()) {
        assert!((a - b).abs() < 1e-2, "bf16 mismatch: {a} vs {b}");
    }

    assert_eq!(loaded["half_buf"].dtype, DType::F16);
    assert_eq!(loaded["half_buf"].to_f32_vec().unwrap(), f16_vals);

    // Verify __metadata__ entry is skipped cleanly when reading safetensors
    let meta_path = dir.0.join("with_meta.safetensors");
    let hdr =
        r#"{"__metadata__":{"format":"pt"},"x":{"dtype":"I32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut raw = Vec::new();
    raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    raw.extend_from_slice(hdr.as_bytes());
    raw.extend_from_slice(&7i32.to_le_bytes());
    raw.extend_from_slice(&(-9i32).to_le_bytes());
    fs::write(&meta_path, raw).unwrap();
    let meta_loaded = read_safetensors(&meta_path).unwrap();
    assert_eq!(meta_loaded.len(), 1);
    assert_eq!(meta_loaded["x"].dtype, DType::I32);
    assert!(matches!(
        meta_loaded["x"].to_f32_vec(),
        Err(AppError::Format(_))
    ));

    // Overwriting existing file succeeds atomically
    let f32_vals_2 = vec![9.0f32, -8.0, 7.0, -6.0, 5.0, -4.0];
    let mut overwrite = BTreeMap::new();
    overwrite.insert(
        "lm_head.weight".to_string(),
        TensorData::from_f32(vec![3, 2], &f32_vals_2, DType::F32).unwrap(),
    );
    write_safetensors_atomic(&path, &overwrite).unwrap();
    let mut loaded2 = read_safetensors(&path).unwrap();
    assert!(!loaded2.contains_key("tok_emb.weight"));
    assert!(loaded2.contains_key("lm_head.weight"));

    // Tied-weight deduplication recovery (Review Focus #1)
    restore_tied_tok_emb(&mut loaded2);
    assert!(loaded2.contains_key("tok_emb.weight"));
    assert_eq!(
        loaded2["tok_emb.weight"].to_f32_vec().unwrap(),
        loaded2["lm_head.weight"].to_f32_vec().unwrap()
    );

    // No temp files remain after overwrite
    let mut entries2: Vec<_> = fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    entries2.sort();
    assert_eq!(
        entries2,
        vec![
            "weights.safetensors".to_string(),
            "with_meta.safetensors".to_string()
        ]
    );
}

#[test]
fn test_memmap_dataset_window_alignment() {
    let dir = TempDirGuard(make_temp_dir("memmap"));
    let shard0 = dir.0.join("train_000.bin");
    let shard1 = dir.0.join("train_001.bin");
    // Shard 0: 10 tokens -> with ctx_len=4, stride=4: starts at 0, 4 -> 2 windows (end idx 4, 8 <= 9)
    write_u16_shard(&shard0, &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    // Shard 1: 6 tokens -> with ctx_len=4, stride=4: starts at 0 -> 1 window
    write_u16_shard(&shard1, &[100, 101, 102, 103, 104, 105]);

    let ds = MemmapShardDataset::open(&[shard0.clone(), shard1.clone()], 4, None).unwrap();
    assert_eq!(ds.len(), 3);

    let mut x = vec![0u32; 4];
    let mut y = vec![0u32; 4];

    ds.get_window(0, &mut x, &mut y).unwrap();
    assert_eq!(x, vec![10, 11, 12, 13]);
    assert_eq!(y, vec![11, 12, 13, 14]);

    ds.get_window(1, &mut x, &mut y).unwrap();
    assert_eq!(x, vec![14, 15, 16, 17]);
    assert_eq!(y, vec![15, 16, 17, 18]);

    ds.get_window(2, &mut x, &mut y).unwrap();
    assert_eq!(x, vec![100, 101, 102, 103]);
    assert_eq!(y, vec![101, 102, 103, 104]);

    assert!(ds.get_window(3, &mut x, &mut y).is_err());

    // Stride = 2 on shard1 (6 tokens, ctx_len=4): start=0 only (start=2 needs 7 tokens)
    let ds_strided = MemmapShardDataset::open(&[shard0], 4, Some(2)).unwrap();
    // 10 tokens, ctx_len=4, stride=2: (10 - 4 - 1)/2 + 1 = 3 windows (starts 0, 2, 4)
    assert_eq!(ds_strided.len(), 3);
    ds_strided.get_window(1, &mut x, &mut y).unwrap();
    assert_eq!(x, vec![12, 13, 14, 15]);
    assert_eq!(y, vec![13, 14, 15, 16]);

    // Reject odd byte-length shard
    let odd_shard = dir.0.join("odd.bin");
    fs::write(&odd_shard, vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]).unwrap();
    assert!(matches!(
        MemmapShardDataset::open(&[odd_shard], 4, None),
        Err(AppError::Format(_))
    ));

    // Reject shard with fewer than ctx_len + 1 tokens
    let short_shard = dir.0.join("short.bin");
    write_u16_shard(&short_shard, &[1, 2, 3, 4]);
    assert!(matches!(
        MemmapShardDataset::open(&[short_shard], 4, None),
        Err(AppError::Format(_))
    ));
}

#[test]
fn test_jbin_readers_reject_bad_magic_and_kind() {
    let dir = TempDirGuard(make_temp_dir("jbin"));

    // 1. qa_sst (kind = 1)
    let sst_path = dir.0.join("qa_sst.jbin");
    let mut sst = Vec::new();
    push_jbin_header(&mut sst, b"JEPQ", 1, 1, 2);
    // Record 0: len=4, lat_pos=2, ids=[3, 10, 6, 20]
    sst.extend_from_slice(&4u16.to_le_bytes());
    sst.extend_from_slice(&2i16.to_le_bytes());
    for id in [3u16, 10, 6, 20] {
        sst.extend_from_slice(&id.to_le_bytes());
    }
    // Record 1: len=2, lat_pos=-1, ids=[3, 11]
    sst.extend_from_slice(&2u16.to_le_bytes());
    sst.extend_from_slice(&(-1i16).to_le_bytes());
    for id in [3u16, 11] {
        sst.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(&sst_path, &sst).unwrap();

    let loaded_sst = load_qa_sst(&sst_path).unwrap();
    assert_eq!(loaded_sst.len(), 2);
    assert_eq!(loaded_sst[0].lat_pos, Some(2));
    assert_eq!(loaded_sst[0].ids, vec![3, 10, 6, 20]);
    assert_eq!(loaded_sst[1].lat_pos, None);
    assert_eq!(loaded_sst[1].ids, vec![3, 11]);

    // 2. qa_align (kind = 2)
    let align_path = dir.0.join("qa_align.jbin");
    let mut align = Vec::new();
    push_jbin_header(&mut align, b"JEPQ", 1, 2, 1);
    align.extend_from_slice(&3u16.to_le_bytes());
    align.extend_from_slice(&2u16.to_le_bytes());
    for id in [3u16, 9, 6, 15, 16] {
        align.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(&align_path, &align).unwrap();

    let loaded_align = load_qa_align(&align_path).unwrap();
    assert_eq!(loaded_align.len(), 1);
    assert_eq!(loaded_align[0].p_ids, vec![3, 9, 6]);
    assert_eq!(loaded_align[0].a_ids, vec![15, 16]);

    // 3. qa_dual (kind = 3)
    let dual_path = dir.0.join("qa_dual.jbin");
    let mut dual = Vec::new();
    push_jbin_header(&mut dual, b"JEPQ", 1, 3, 1);
    dual.extend_from_slice(&3u16.to_le_bytes()); // rp_len
    dual.extend_from_slice(&4u16.to_le_bytes()); // seq_len
    dual.extend_from_slice(&2u16.to_le_bytes()); // prompt_len
    for id in [3u16, 9, 6] {
        dual.extend_from_slice(&id.to_le_bytes());
    }
    for id in [3u16, 9, 20, 21] {
        dual.extend_from_slice(&id.to_le_bytes());
    }
    for t in [-100i32, 20, 21, 2] {
        dual.extend_from_slice(&t.to_le_bytes());
    }
    fs::write(&dual_path, &dual).unwrap();

    let loaded_dual = load_qa_dual(&dual_path).unwrap();
    assert_eq!(loaded_dual.len(), 1);
    assert_eq!(loaded_dual[0].rp_ids, vec![3, 9, 6]);
    assert_eq!(loaded_dual[0].ctx_ids, vec![3, 9, 20, 21]);
    assert_eq!(loaded_dual[0].tgt_ids, vec![-100, 20, 21, 2]);
    assert_eq!(loaded_dual[0].prompt_len, 2);

    // 4. mono_probe (kind = 4)
    let mono_path = dir.0.join("mono_probe.jbin");
    let mut mono = Vec::new();
    push_jbin_header(&mut mono, b"JEPQ", 1, 4, 1);
    mono.extend_from_slice(&2u16.to_le_bytes());
    mono.extend_from_slice(&3u16.to_le_bytes());
    for id in [8u16, 6, 12, 13, 14] {
        mono.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(&mono_path, &mono).unwrap();

    let loaded_mono = load_mono_probe(&mono_path).unwrap();
    assert_eq!(loaded_mono.len(), 1);
    assert_eq!(loaded_mono[0].p_ids, vec![8, 6]);
    assert_eq!(loaded_mono[0].t_ids, vec![12, 13, 14]);

    // Reject wrong kind
    assert!(matches!(load_qa_align(&sst_path), Err(AppError::Format(_))));
    assert!(matches!(load_qa_sst(&dual_path), Err(AppError::Format(_))));
    assert!(matches!(
        load_mono_probe(&align_path),
        Err(AppError::Format(_))
    ));
    assert!(matches!(load_qa_dual(&mono_path), Err(AppError::Format(_))));

    // Reject bad magic
    let bad_magic = dir.0.join("bad_magic.jbin");
    let mut bm = sst.clone();
    bm[0] = b'X';
    fs::write(&bad_magic, &bm).unwrap();
    assert!(matches!(load_qa_sst(&bad_magic), Err(AppError::Format(_))));

    // Reject bad version
    let bad_ver = dir.0.join("bad_ver.jbin");
    let mut bv = sst.clone();
    bv[4..8].copy_from_slice(&2u32.to_le_bytes());
    fs::write(&bad_ver, &bv).unwrap();
    assert!(matches!(load_qa_sst(&bad_ver), Err(AppError::Format(_))));

    // Reject truncated payload
    let trunc = dir.0.join("trunc.jbin");
    fs::write(&trunc, &sst[..sst.len() - 2]).unwrap();
    assert!(matches!(load_qa_sst(&trunc), Err(AppError::Format(_))));

    // Reject trailing bytes
    let trailing = dir.0.join("trailing.jbin");
    let mut tr = mono.clone();
    tr.push(0xAA);
    fs::write(&trailing, &tr).unwrap();
    assert!(matches!(
        load_mono_probe(&trailing),
        Err(AppError::Format(_))
    ));

    // Reject out-of-range prompt_len > seq_len
    let bad_plen = dir.0.join("bad_plen.jbin");
    let mut bp = dual.clone();
    bp[20..22].copy_from_slice(&5u16.to_le_bytes());
    fs::write(&bad_plen, &bp).unwrap();
    assert!(matches!(load_qa_dual(&bad_plen), Err(AppError::Format(_))));

    // Reject out-of-range lat_pos
    let bad_lat = dir.0.join("bad_lat.jbin");
    let mut bl = sst.clone();
    bl[18..20].copy_from_slice(&4i16.to_le_bytes()); // equals len=4
    fs::write(&bad_lat, &bl).unwrap();
    assert!(matches!(load_qa_sst(&bad_lat), Err(AppError::Format(_))));

    // Reject absurd num_records without OOM
    let oom_hdr = dir.0.join("oom.jbin");
    let mut oh = Vec::new();
    push_jbin_header(&mut oh, b"JEPQ", 1, 1, u32::MAX);
    fs::write(&oom_hdr, &oh).unwrap();
    assert!(matches!(load_qa_sst(&oom_hdr), Err(AppError::Format(_))));
}
