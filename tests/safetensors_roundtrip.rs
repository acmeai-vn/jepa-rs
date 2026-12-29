use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use jepa_rs::backend::CpuBackend;
use jepa_rs::io::safetensors::{
    read_safetensors, write_safetensors_atomic, DType, TensorData,
};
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
    }
}

fn make_dedup_phase1_state(cfg: &ModelConfig, rng: &mut ChaCha20Rng) -> BTreeMap<String, TensorData> {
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
fn test_safetensors_python_strict_roundtrip_all_models_and_lora() {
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

    let mut lora =
        LoRAAdapter::inject_top_n(&cfg, 4, 8.0, 2, 0.05, &mut rng).expect("lora init");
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
        assert!(k.ends_with(".lora_a") || k.ends_with(".lora_b"), "unexpected lora key {k}");
        assert_eq!(v.dtype, DType::F32, "lora tensor {k} must be F32");
    }
    let lora_path = dir.path().join("extra_tensors.safetensors");
    write_safetensors_atomic(&lora_path, &lora_sd).expect("write lora");

    let mut adapted = reasoner.clone();
    lora.merge_into_reasoner(&mut adapted).expect("merge lora");
    let adapted_sd = adapted.to_safetensors().expect("adapted to_safetensors");
    for k in adapted_sd.keys() {
        assert!(!k.contains("lora_"), "merged reasoner must not contain lora key {k}");
    }
    let base_q = reasoner_sd["blocks.3.attn.q_proj.weight"].to_f32_vec().unwrap();
    let merged_q = adapted_sd["blocks.3.attn.q_proj.weight"].to_f32_vec().unwrap();
    let max_delta = base_q
        .iter()
        .zip(merged_q.iter())
        .map(|(a, b)| (b - a).abs())
        .fold(0.0f32, f32::max);
    assert!(max_delta > 0.0, "expected merge_into_reasoner to update blocks.3.attn.q_proj.weight");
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

    let mut lora_rt = LoRAAdapter::inject_top_n(&cfg, 4, 8.0, 2, 0.05, &mut ChaCha20Rng::new(4)).unwrap();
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

    // Verify exact Python safetensors.torch.load_model(..., strict=True) + re_tie_embeddings.
    let python_exe = r"C:\jepa-test-venv\Scripts\python.exe";
    let jepa_src = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("jepa dir")
        .join("src");
    let py_script = r#"
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file, load_model
from jepa_lab.config import ModelConfig
from jepa_lab.model.reasoner import JEPAReasoner
from jepa_lab.model.mono_talker import MonoTalker
from jepa_lab.model.dual_talker import DualTalker
from jepa_lab.model.lora import inject_reasoner_lora, load_lora_state_dict, merge_and_unload_lora
from jepa_lab.train.checkpoint import re_tie_embeddings

d = Path(sys.argv[1])
cfg = ModelConfig(
    vocab_size=64,
    ctx_len=32,
    d_model=32,
    n_heads=4,
    d_ff=64,
    n_layers=4,
    mono_layers=2,
    dual_enc_layers=2,
    dual_dec_layers=2,
    latent_steps=4,
    rope_theta=10000.0,
    norm_eps=1e-6,
    tie_embeddings=True,
)

# 1. reasoner_phase2.safetensors
r_p2 = JEPAReasoner(cfg, mode="phase2_sst")
load_model(r_p2, str(d / "reasoner_phase2.safetensors"), strict=True, device="cpu")
re_tie_embeddings(r_p2)

# 2. reasoner_adapted.safetensors
r_ad = JEPAReasoner(cfg, mode="phase2_sst")
load_model(r_ad, str(d / "reasoner_adapted.safetensors"), strict=True, device="cpu")
re_tie_embeddings(r_ad)

# 3. extra_tensors.safetensors via load_lora_state_dict + merge parity check
r_lora = JEPAReasoner(cfg, mode="phase2_sst")
load_model(r_lora, str(d / "reasoner_phase2.safetensors"), strict=True, device="cpu")
wrapped = inject_reasoner_lora(r_lora, rank=4, alpha=8.0, top_n_layers=2, dropout=0.05)
assert len(wrapped) == 11, f"unexpected wrapped count: {wrapped}"
lora_state = load_file(str(d / "extra_tensors.safetensors"), device="cpu")
load_lora_state_dict(r_lora, lora_state)
merge_and_unload_lora(r_lora)
for name, p_py in r_lora.named_parameters():
    p_rs = dict(r_ad.named_parameters())[name]
    diff = (p_py.detach() - p_rs.detach()).abs().max().item()
    assert diff < 1e-6, f"merged weight mismatch for {name}: {diff}"

# 4. mono_talker.safetensors
mono = MonoTalker(cfg)
load_model(mono, str(d / "mono_talker.safetensors"), strict=True, device="cpu")
re_tie_embeddings(mono)

# 5. dual_talker.safetensors (verify alphabetical dedup key rule)
raw_dual = load_file(str(d / "dual_talker.safetensors"), device="cpu")
assert "tok_emb.weight" not in raw_dual
assert "lm_head.weight" in raw_dual
dual = DualTalker(cfg)
load_model(dual, str(d / "dual_talker.safetensors"), strict=True, device="cpu")
re_tie_embeddings(dual)
assert dual.lm_head.weight is dual.tok_emb.weight

print("PY_ROUNDTRIP_OK")
"#;

    let output = Command::new(python_exe)
        .arg("-c")
        .arg(py_script)
        .arg(dir.path())
        .env("PYTHONPATH", &jepa_src)
        .output()
        .expect("failed to execute python venv");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("PY_ROUNDTRIP_OK"),
        "Python strict roundtrip failed (status {:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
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
        p1_state["blocks.3.mlp.down_proj.weight"].to_f32_vec().unwrap()
    );
    let alpha = r_sd["latent_in_proj.alpha"].to_f32_vec().unwrap();
    assert_eq!(alpha.len(), 1);
    assert!((alpha[0] - expected_rms).abs() < 1e-6, "alpha {} vs rms {}", alpha[0], expected_rms);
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
    assert_eq!(dual_after["lm_head.weight"].to_f32_vec().unwrap(), expected_emb);
    assert_eq!(
        dual_after["norm_f.weight"].to_f32_vec().unwrap(),
        p1_state["norm_f.weight"].to_f32_vec().unwrap()
    );
    assert_eq!(
        dual_after["decoder_blocks.1.self_attn.q_proj.weight"].to_f32_vec().unwrap(),
        p1_state["blocks.1.attn.q_proj.weight"].to_f32_vec().unwrap()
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
    let z = reasoner.forward_encode_latents(&backend, &ids, 1, 4).unwrap();
    assert_eq!(z.len(), 4 * cfg.d_model);
    let p = reasoner.predict_next_latent(&backend, &z, 4).unwrap();
    assert_eq!(p.len(), 4 * cfg.d_model);
}
