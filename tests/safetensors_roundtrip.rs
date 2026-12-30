use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use jepa_rs::backend::CpuBackend;
use jepa_rs::io::safetensors::{DType, TensorData, read_safetensors, write_safetensors_atomic};
use jepa_rs::model::{DualTalker, JEPAReasoner, LoRAAdapter, MonoTalker};
use jepa_rs::{ChaCha20Rng, ModelConfig};

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "jepa_rust_t5_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("failed to create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn tiny_cfg(tie_embeddings: bool) -> ModelConfig {
    ModelConfig {
        vocab_size: 64,
        ctx_len: 32,
        d_model: 32,
        n_heads: 4,
        d_ff: 64,
        n_layers: 4,
        mono_layers: 2,
        dual_enc_layers: 2,
        dual_dec_layers: 2,
        latent_steps: 4,
        rope_theta: 10000.0,
        norm_eps: 1e-6,
        tie_embeddings,
        ..ModelConfig::default()
    }
}

fn make_dedup_phase1_state(
    cfg: &ModelConfig,
    rng: &mut ChaCha20Rng,
) -> BTreeMap<String, TensorData> {
    let mut state = BTreeMap::new();
    let mut rand_tensor = |shape: Vec<usize>, std: f32| -> TensorData {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| rng.next_normal_f32() * std).collect();
        TensorData::from_f32(shape, &vals, DType::F32).expect("valid tensor")
    };

    // Intentionally omit tok_emb.weight and store only lm_head.weight to mirror
    // safetensors.torch.save_model alphabetical deduplication of tied embeddings.
    state.insert(
        "lm_head.weight".to_string(),
        rand_tensor(vec![cfg.vocab_size, cfg.d_model], 0.05),
    );
    for i in 0..cfg.n_layers {
        state.insert(
            format!("blocks.{i}.attn_norm.weight"),
            TensorData::from_f32(vec![cfg.d_model], &vec![1.1; cfg.d_model], DType::F32).unwrap(),
        );
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            state.insert(
                format!("blocks.{i}.attn.{proj}.weight"),
                rand_tensor(vec![cfg.d_model, cfg.d_model], 0.02),
            );
        }
        state.insert(
            format!("blocks.{i}.mlp_norm.weight"),
            TensorData::from_f32(vec![cfg.d_model], &vec![0.9; cfg.d_model], DType::F32).unwrap(),
        );
        state.insert(
            format!("blocks.{i}.mlp.gate_proj.weight"),
            rand_tensor(vec![cfg.d_ff, cfg.d_model], 0.02),
        );
        state.insert(
            format!("blocks.{i}.mlp.up_proj.weight"),
            rand_tensor(vec![cfg.d_ff, cfg.d_model], 0.02),
        );
        state.insert(
            format!("blocks.{i}.mlp.down_proj.weight"),
            rand_tensor(vec![cfg.d_model, cfg.d_ff], 0.02),
        );
    }
    state.insert(
        "norm_f.weight".to_string(),
        TensorData::from_f32(vec![cfg.d_model], &vec![1.25; cfg.d_model], DType::F32).unwrap(),
    );
    state
}

#[test]
fn test_safetensors_roundtrip_all_models_and_lora() {
    let dir = TempDirGuard::new("roundtrip");
    let cfg = tiny_cfg(true);
    let mut rng = ChaCha20Rng::new(20261229);

    let reasoner = JEPAReasoner::new_phase2_sst(&cfg, &mut rng).expect("reasoner init");
    let reasoner_path = dir.path().join("reasoner_phase2.safetensors");
    let reasoner_sd = reasoner.to_safetensors().expect("reasoner to_safetensors");
    assert!(reasoner_sd.contains_key("tok_emb.weight"));
    assert!(reasoner_sd.contains_key("norm_f.rms_norm.weight"));
    assert!(reasoner_sd.contains_key("latent_in_proj.alpha"));
    assert!(!reasoner_sd.contains_key("lm_head.weight"));
    write_safetensors_atomic(&reasoner_path, &reasoner_sd).expect("write reasoner");

    let mut lora = LoRAAdapter::inject_top_n(&cfg, 4, 8.0, 2, 0.05, &mut rng).expect("lora init");
    // Fill lora_b with small non-zero values so merge actually modifies weights.
    for (_name, g) in lora.named_params_mut() {
        for (idx, val) in g.iter_mut().enumerate() {
            if *val == 0.0 {
                *val = ((idx % 7) as f32 - 3.0) * 1e-3;
            }
        }
    }
    let lora_sd = lora.extract_state_dict().expect("lora extract");
    assert_eq!(lora_sd.len(), (2 * 4 + 2 + 1) * 2);
    for (k, v) in &lora_sd {
        assert!(
            k.ends_with(".lora_a") || k.ends_with(".lora_b"),
            "unexpected lora key {k}"
        );
        assert_eq!(v.dtype, DType::F32, "lora tensor {k} must be F32");
    }
    let lora_path = dir.path().join("extra_tensors.safetensors");
    write_safetensors_atomic(&lora_path, &lora_sd).expect("write lora");

    let mut adapted = reasoner.clone();
    lora.merge_into_reasoner(&mut adapted).expect("merge lora");
    let adapted_sd = adapted.to_safetensors().expect("adapted to_safetensors");
    for k in adapted_sd.keys() {
        assert!(
            !k.contains("lora_"),
            "merged reasoner must not contain lora key {k}"
        );
    }
    let base_q = reasoner_sd["blocks.3.attn.q_proj.weight"]
        .to_f32_vec()
        .unwrap();
    let merged_q = adapted_sd["blocks.3.attn.q_proj.weight"]
        .to_f32_vec()
        .unwrap();
    let max_delta = base_q
        .iter()
        .zip(merged_q.iter())
        .map(|(a, b)| (b - a).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_delta > 0.0,
        "expected merge_into_reasoner to update blocks.3.attn.q_proj.weight"
    );
    let adapted_path = dir.path().join("reasoner_adapted.safetensors");
    write_safetensors_atomic(&adapted_path, &adapted_sd).expect("write adapted");

    let mono = MonoTalker::new(&cfg, &mut rng).expect("mono init");
    let mono_sd = mono.to_safetensors().expect("mono to_safetensors");
    assert!(!mono_sd.contains_key("tok_emb.weight"));
    assert!(mono_sd.contains_key("lm_head.weight"));
    let mono_path = dir.path().join("mono_talker.safetensors");
    write_safetensors_atomic(&mono_path, &mono_sd).expect("write mono");

    let dual = DualTalker::new(&cfg, &mut rng).expect("dual init");
    let dual_sd = dual.to_safetensors().expect("dual to_safetensors");
    assert!(
        !dual_sd.contains_key("tok_emb.weight"),
        "DualTalker with tie_embeddings=true must omit tok_emb.weight"
    );
    assert!(
        dual_sd.contains_key("lm_head.weight"),
        "DualTalker with tie_embeddings=true must include lm_head.weight"
    );
    let dual_path = dir.path().join("dual_talker.safetensors");
    write_safetensors_atomic(&dual_path, &dual_sd).expect("write dual");

    // Also verify Rust-side load_safetensors round-trip on all 4 models + LoRA.
    let mut reasoner_rt = JEPAReasoner::new_phase2_sst(&cfg, &mut ChaCha20Rng::new(1)).unwrap();
    reasoner_rt
        .load_safetensors(&read_safetensors(&reasoner_path).unwrap())
        .unwrap();
    assert_eq!(reasoner_rt.to_safetensors().unwrap(), reasoner_sd);

    let mut mono_rt = MonoTalker::new(&cfg, &mut ChaCha20Rng::new(2)).unwrap();
    mono_rt
        .load_safetensors(&read_safetensors(&mono_path).unwrap())
        .unwrap();
    assert_eq!(mono_rt.to_safetensors().unwrap(), mono_sd);

    let mut dual_rt = DualTalker::new(&cfg, &mut ChaCha20Rng::new(3)).unwrap();
    dual_rt
        .load_safetensors(&read_safetensors(&dual_path).unwrap())
        .unwrap();
    assert_eq!(dual_rt.to_safetensors().unwrap(), dual_sd);

    let mut lora_rt =
        LoRAAdapter::inject_top_n(&cfg, 4, 8.0, 2, 0.05, &mut ChaCha20Rng::new(4)).unwrap();
    lora_rt
        .load_state_dict(&read_safetensors(&lora_path).unwrap())
        .unwrap();
    assert_eq!(lora_rt.extract_state_dict().unwrap(), lora_sd);

    // Check untied DualTalker emits both tok_emb.weight and lm_head.weight.
    let untied_cfg = tiny_cfg(false);
    let untied_dual = DualTalker::new(&untied_cfg, &mut rng).expect("untied dual init");
    let untied_sd = untied_dual.to_safetensors().expect("untied dual sd");
    assert!(untied_sd.contains_key("tok_emb.weight"));
    assert!(untied_sd.contains_key("lm_head.weight"));

    // Verify raw on-disk safetensors alphabetical dedup rule for tied DualTalker.
    let raw_dual = read_safetensors(&dual_path).expect("read raw dual");
    assert!(
        !raw_dual.contains_key("tok_emb.weight"),
        "on-disk tied DualTalker must omit tok_emb.weight"
    );
    assert!(
        raw_dual.contains_key("lm_head.weight"),
        "on-disk tied DualTalker must store lm_head.weight"
    );

    // Verify on-disk reasoner_adapted has no lora_ keys and matches disk-loaded base + LoRA merge.
    let raw_adapted = read_safetensors(&adapted_path).expect("read raw adapted");
    for k in raw_adapted.keys() {
        assert!(
            !k.contains("lora_"),
            "on-disk merged reasoner must not contain lora key {k}"
        );
    }
    let mut r_from_disk = JEPAReasoner::new_phase2_sst(&cfg, &mut ChaCha20Rng::new(5)).unwrap();
    r_from_disk
        .load_safetensors(&read_safetensors(&reasoner_path).unwrap())
        .unwrap();
    let mut lora_from_disk =
        LoRAAdapter::inject_top_n(&cfg, 4, 8.0, 2, 0.05, &mut ChaCha20Rng::new(6)).unwrap();
    lora_from_disk
        .load_state_dict(&read_safetensors(&lora_path).unwrap())
        .unwrap();
    lora_from_disk
        .merge_into_reasoner(&mut r_from_disk)
        .expect("merge disk lora into disk reasoner");
    let remerged_sd = r_from_disk.to_safetensors().unwrap();
    assert_eq!(remerged_sd.len(), raw_adapted.len());
    for (name, expected) in &raw_adapted {
        let got = remerged_sd
            .get(name)
            .unwrap_or_else(|| panic!("missing key {name} after merge"));
        assert_eq!(got.shape, expected.shape, "shape mismatch for {name}");
        let exp_vals = expected.to_f32_vec().unwrap();
        let got_vals = got.to_f32_vec().unwrap();
        let max_diff = exp_vals
            .iter()
            .zip(got_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "merged weight mismatch for {name}: {max_diff}"
        );
    }
}

#[test]
fn test_phase1_dedup_warm_start() {
    let cfg = tiny_cfg(true);
    let mut rng = ChaCha20Rng::new(77);
    let p1_state = make_dedup_phase1_state(&cfg, &mut rng);
    assert!(!p1_state.contains_key("tok_emb.weight"));
    assert!(p1_state.contains_key("lm_head.weight"));
    let expected_emb = p1_state["lm_head.weight"].to_f32_vec().unwrap();
    let expected_rms = (expected_emb
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        / expected_emb.len() as f64)
        .sqrt()
        .max(1e-6) as f32;

    // 1. JEPAReasoner warm-start from deduplicated Phase-1 dict.
    let mut reasoner = JEPAReasoner::new_phase2_sst(&cfg, &mut rng).expect("reasoner init");
    let orig_fc2 = reasoner.to_safetensors().unwrap()["predictor.fc2.weight"].clone();
    reasoner
        .load_phase1_state_dict(&p1_state)
        .expect("reasoner load_phase1_state_dict");
    let r_sd = reasoner.to_safetensors().unwrap();
    assert_eq!(r_sd["tok_emb.weight"].to_f32_vec().unwrap(), expected_emb);
    assert_eq!(
        r_sd["norm_f.rms_norm.weight"].to_f32_vec().unwrap(),
        p1_state["norm_f.weight"].to_f32_vec().unwrap()
    );
    assert_eq!(
        r_sd["blocks.3.mlp.down_proj.weight"].to_f32_vec().unwrap(),
        p1_state["blocks.3.mlp.down_proj.weight"]
            .to_f32_vec()
            .unwrap()
    );
    let alpha = r_sd["latent_in_proj.alpha"].to_f32_vec().unwrap();
    assert_eq!(alpha.len(), 1);
    assert!(
        (alpha[0] - expected_rms).abs() < 1e-6,
        "alpha {} vs rms {}",
        alpha[0],
        expected_rms
    );
    assert_eq!(r_sd["predictor.fc2.weight"], orig_fc2);

    // 2. DualTalker warm-start from deduplicated Phase-1 dict (tied).
    let mut dual = DualTalker::new(&cfg, &mut rng).expect("dual init");
    let dual_before = dual.to_safetensors().unwrap();
    let (loaded, _skipped) = dual
        .load_warm_start_from_reasoner(&p1_state)
        .expect("dual warm start");
    assert!(loaded.contains(&"lm_head.weight".to_string()));
    assert!(loaded.contains(&"norm_f.weight".to_string()));
    assert!(loaded.contains(&"blocks.0.attn.q_proj.weight".to_string()));
    assert!(loaded.contains(&"blocks.1.mlp.down_proj.weight".to_string()));
    let dual_after = dual.to_safetensors().unwrap();
    assert!(!dual_after.contains_key("tok_emb.weight"));
    assert_eq!(
        dual_after["lm_head.weight"].to_f32_vec().unwrap(),
        expected_emb
    );
    assert_eq!(
        dual_after["norm_f.weight"].to_f32_vec().unwrap(),
        p1_state["norm_f.weight"].to_f32_vec().unwrap()
    );
    assert_eq!(
        dual_after["decoder_blocks.1.self_attn.q_proj.weight"]
            .to_f32_vec()
            .unwrap(),
        p1_state["blocks.1.attn.q_proj.weight"]
            .to_f32_vec()
            .unwrap()
    );
    // cross_attn & latent_encoder stay unchanged.
    assert_eq!(
        dual_after["decoder_blocks.0.cross_attn.o_proj.weight"],
        dual_before["decoder_blocks.0.cross_attn.o_proj.weight"]
    );
    assert_eq!(
        dual_after["latent_encoder.blocks.0.attn.q_proj.weight"],
        dual_before["latent_encoder.blocks.0.attn.q_proj.weight"]
    );

    // Quick sanity check that CpuBackend works on all forward paths with loaded models.
    let backend = CpuBackend;
    let ids = vec![1u32, 2, 3, 4];
    let z = reasoner
        .forward_encode_latents(&backend, &ids, 1, 4)
        .unwrap();
    assert_eq!(z.len(), 4 * cfg.d_model);
    let p = reasoner.predict_next_latent(&backend, &z, 4).unwrap();
    assert_eq!(p.len(), 4 * cfg.d_model);
}

#[test]
fn test_reasoner_phase1_safetensors_ties_lm_head_and_loads_into_phase2_and_dual() {
    use jepa_rs::model::ReasonerPhase1;

    let dir = TempDirGuard::new("phase1_rt");
    let cfg = tiny_cfg(true);
    let mut rng = ChaCha20Rng::new(20261230);
    let p1 = ReasonerPhase1::new(&cfg, &mut rng).expect("ReasonerPhase1 init");
    let p1_sd = p1.to_safetensors().expect("p1 to_safetensors");
    assert!(p1_sd.contains_key("lm_head.weight"));
    assert!(p1_sd.contains_key("norm_f.weight"));
    assert!(
        !p1_sd.contains_key("tok_emb.weight"),
        "tied ReasonerPhase1 must omit tok_emb.weight"
    );

    let p1_path = dir.path().join("reasoner_phase1.safetensors");
    write_safetensors_atomic(&p1_path, &p1_sd).expect("write reasoner_phase1");
    let loaded_sd = read_safetensors(&p1_path).expect("read reasoner_phase1");
    assert!(!loaded_sd.contains_key("tok_emb.weight"));
    assert!(loaded_sd.contains_key("lm_head.weight"));

    // Roundtrip into ReasonerPhase1 from lm_head.weight alias.
    let mut p1_rt = ReasonerPhase1::new(&cfg, &mut ChaCha20Rng::new(11)).expect("p1_rt init");
    p1_rt.load_safetensors(&loaded_sd).expect("p1_rt load");
    assert_eq!(p1_rt.to_safetensors().unwrap(), p1_sd);

    // Also allow restoring tied tok_emb.weight when a dict stores tok_emb.weight instead of lm_head.weight.
    let mut alt_sd = loaded_sd.clone();
    let emb_tensor = alt_sd.remove("lm_head.weight").unwrap();
    alt_sd.insert("tok_emb.weight".to_string(), emb_tensor);
    let mut p1_alt = ReasonerPhase1::new(&cfg, &mut ChaCha20Rng::new(12)).expect("p1_alt init");
    p1_alt
        .load_safetensors(&alt_sd)
        .expect("p1_alt load from tok_emb.weight");
    assert_eq!(p1_alt.to_safetensors().unwrap(), p1_sd);

    // Loads cleanly into JEPAReasoner::load_phase1_state_dict.
    let mut reasoner = JEPAReasoner::new_phase2_sst(&cfg, &mut ChaCha20Rng::new(13)).unwrap();
    reasoner
        .load_phase1_state_dict(&loaded_sd)
        .expect("reasoner load_phase1_state_dict");
    let r_sd = reasoner.to_safetensors().unwrap();
    assert_eq!(
        r_sd["tok_emb.weight"].to_f32_vec().unwrap(),
        loaded_sd["lm_head.weight"].to_f32_vec().unwrap()
    );
    assert_eq!(
        r_sd["norm_f.rms_norm.weight"].to_f32_vec().unwrap(),
        loaded_sd["norm_f.weight"].to_f32_vec().unwrap()
    );

    // Loads cleanly into DualTalker::load_warm_start_from_reasoner.
    let mut dual = DualTalker::new(&cfg, &mut ChaCha20Rng::new(14)).unwrap();
    let (loaded_keys, _skipped) = dual
        .load_warm_start_from_reasoner(&loaded_sd)
        .expect("dual load_warm_start_from_reasoner");
    assert!(loaded_keys.contains(&"lm_head.weight".to_string()));
    assert!(loaded_keys.contains(&"norm_f.weight".to_string()));
    assert!(loaded_keys.contains(&"blocks.0.attn.q_proj.weight".to_string()));
    assert_eq!(
        dual.to_safetensors().unwrap()["lm_head.weight"]
            .to_f32_vec()
            .unwrap(),
        loaded_sd["lm_head.weight"].to_f32_vec().unwrap()
    );

    // Untied ReasonerPhase1 emits both tok_emb.weight and lm_head.weight and roundtrips cleanly.
    let untied_cfg = tiny_cfg(false);
    let untied = ReasonerPhase1::new(&untied_cfg, &mut ChaCha20Rng::new(15)).unwrap();
    let untied_sd = untied.to_safetensors().unwrap();
    assert!(untied_sd.contains_key("tok_emb.weight"));
    assert!(untied_sd.contains_key("lm_head.weight"));
    assert!(untied_sd.contains_key("norm_f.weight"));
    let mut untied_rt = ReasonerPhase1::new(&untied_cfg, &mut ChaCha20Rng::new(16)).unwrap();
    untied_rt.load_safetensors(&untied_sd).unwrap();
    assert_eq!(untied_rt.to_safetensors().unwrap(), untied_sd);
}
