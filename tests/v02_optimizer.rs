use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use jepa_rs::backend::CpuBackend;
use jepa_rs::config::{ExperimentConfig, OptimizerKind, RegMode, parse_config_str};
use jepa_rs::io::json::parse_json;
use jepa_rs::io::qa_pack::{
    JBIN_MAGIC, JBIN_VERSION, KIND_MONO_PROBE, KIND_QA_ALIGN, KIND_QA_DUAL, KIND_QA_SST,
};
use jepa_rs::io::safetensors::{DType, TensorData, read_safetensors};
use jepa_rs::optim::adamw::ParamGroupMeta;
use jepa_rs::optim::muon::{
    HybridOptimizerState, MuonHyperparams, OPT_META_KIND_KEY, ParamOptimKind,
    classify_param_optimizer, newton_schulz_bf16_cpu,
};
use jepa_rs::rng::ChaCha20Rng;
use jepa_rs::train::dual::{DualArgs, run_dual};
use jepa_rs::train::mono::{MonoArgs, run_mono};
use jepa_rs::train::phase1::{Phase1Args, run_phase1};
use jepa_rs::train::phase2::{Phase2Args, run_phase2};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jepa_rs_v02_opt_{prefix}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn frob_norm(x: &[f32]) -> f64 {
    x.iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt()
}

/// Pure-f64 cyclic Jacobi eigendecomposition of symmetric n x n matrix -> sorted eigenvalues (desc).
fn symmetric_eigenvalues(mat: &[f64], n: usize) -> Vec<f64> {
    let mut a = mat.to_vec();
    for _ in 0..(50 * n * n).max(200) {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = a[i * n + j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        for i in 0..n {
            if i != p && i != q {
                let aip = a[i * n + p];
                let aiq = a[i * n + q];
                a[i * n + p] = c * aip - s * aiq;
                a[p * n + i] = a[i * n + p];
                a[i * n + q] = s * aip + c * aiq;
                a[q * n + i] = a[i * n + q];
            }
        }
        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
    }
    let mut eigs: Vec<f64> = (0..n).map(|i| a[i * n + i].max(0.0)).collect();
    eigs.sort_by(|x, y| y.total_cmp(x));
    eigs
}

fn singular_values(x: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    let m = rows.min(cols);
    let mut gram = vec![0.0f64; m * m];
    if rows <= cols {
        for i in 0..rows {
            for j in 0..rows {
                let mut sum = 0.0f64;
                for k in 0..cols {
                    sum += (x[i * cols + k] as f64) * (x[j * cols + k] as f64);
                }
                gram[i * m + j] = sum;
            }
        }
    } else {
        for i in 0..cols {
            for j in 0..cols {
                let mut sum = 0.0f64;
                for k in 0..rows {
                    sum += (x[k * cols + i] as f64) * (x[k * cols + j] as f64);
                }
                gram[i * m + j] = sum;
            }
        }
    }
    symmetric_eigenvalues(&gram, m)
        .into_iter()
        .map(f64::sqrt)
        .collect()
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
        buf.extend_from_slice(&(rp_ids.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(ctx_ids.len() as u16).to_le_bytes());
        buf.extend_from_slice(&prompt_len.to_le_bytes());
        for &id in rp_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &id in ctx_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &t in tgt_ids {
            buf.extend_from_slice(&t.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

fn read_i64_scalar(tensors: &BTreeMap<String, TensorData>, key: &str) -> i64 {
    let td = tensors
        .get(key)
        .unwrap_or_else(|| panic!("missing key {key}"));
    assert_eq!(td.dtype, DType::I64);
    assert_eq!(td.shape, vec![1]);
    assert_eq!(td.bytes.len(), 8);
    i64::from_le_bytes(td.bytes[..8].try_into().unwrap())
}

fn tiny_asm_muon_config() -> ExperimentConfig {
    let mut cfg = ExperimentConfig {
        name: "tiny_v02_muon".to_string(),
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

    cfg.train.optimizer = OptimizerKind::AsmMuon;
    cfg.train.muon_momentum = 0.95;
    cfg.train.muon_nesterov = true;
    cfg.train.muon_ns_steps = 5;
    cfg.train.muon_theta_peak = 0.016;
    cfg.train.ema_m_start = 0.5;
    cfg.train.ema_m_end = 0.9;
    cfg.train.cosine_k = 4.0;
    cfg.train.rollout_k_schedule = vec![2, 3];
    cfg.train.parallel_sst_frac = 0.5;
    cfg.train.rollout_loss_weight = 0.65;
    cfg.train.qa_align_frac = 0.5;
    cfg.train.use_vicreg_reg = true;
    cfg.train.use_sigreg = false;
    cfg.train.lambda_sigreg = 0.0;
    cfg.train.batch_size = 2;
    cfg.train.grad_accum_steps = 1;
    cfg.train.lr = 2e-2;
    cfg.train.weight_decay = 0.01;
    cfg.train.warmup_steps = 1;
    cfg.train.max_steps = 3;
    cfg.train.grad_clip = 1.0;
    cfg.train.seed = 20261229;
    cfg.train.bf16 = false;
    cfg.train.grad_checkpointing = false;
    cfg.train.checkpoint_every_steps = 1;
    cfg.train.checkpoint_every_minutes = 60;
    cfg
}

#[test]
fn test_v02_config_reg_mode_and_optimizer_validation() {
    let default_cfg = parse_config_str("name: defaults\n").unwrap();
    assert_eq!(default_cfg.train.optimizer, OptimizerKind::AdamW);
    assert_eq!(default_cfg.train.reg_mode, RegMode::Sigreg);
    assert_eq!(default_cfg.train.endpoint_loss_weight, 0.0);
    assert_eq!(default_cfg.train.muon_momentum, 0.95);
    assert!(default_cfg.train.muon_nesterov);
    assert_eq!(default_cfg.train.muon_ns_steps, 5);
    assert_eq!(default_cfg.train.muon_theta_peak, 0.016);
    assert_eq!(default_cfg.train.active_reg_mode(), None);

    let weak_auto = parse_config_str(concat!(
        "train:\n",
        "  reg_mode: weak_sigreg\n",
        "  lambda_sigreg: 0.1\n",
    ))
    .unwrap();
    assert!(weak_auto.train.use_sigreg);
    assert_eq!(weak_auto.train.active_reg_mode(), Some(RegMode::WeakSigreg));

    let polar_zero_lam = parse_config_str(concat!(
        "train:\n",
        "  reg_mode: polarreg\n",
        "  lambda_sigreg: 0.0\n",
    ));
    assert!(
        polar_zero_lam.is_err(),
        "polarreg without use_sigreg and lambda_sigreg=0.0 must error"
    );

    let weak_explicit_off = parse_config_str(concat!(
        "train:\n",
        "  reg_mode: weak_sigreg\n",
        "  use_sigreg: false\n",
        "  lambda_sigreg: 0.0\n",
    ))
    .unwrap();
    assert!(!weak_explicit_off.train.use_sigreg);
    assert_eq!(weak_explicit_off.train.active_reg_mode(), None);

    let invalid_cases = [
        ("invalid optimizer", "train:\n  optimizer: sgd\n"),
        ("muon_momentum == 1.0", "train:\n  muon_momentum: 1.0\n"),
        ("muon_momentum == 0.0", "train:\n  muon_momentum: 0.0\n"),
        ("muon_ns_steps == 0", "train:\n  muon_ns_steps: 0\n"),
        ("muon_ns_steps == 11", "train:\n  muon_ns_steps: 11\n"),
        ("muon_theta_peak == 0.0", "train:\n  muon_theta_peak: 0.0\n"),
        (
            "endpoint_loss_weight == 1.1",
            "train:\n  endpoint_loss_weight: 1.1\n",
        ),
        (
            "endpoint_loss_weight < 0",
            "train:\n  endpoint_loss_weight: -0.1\n",
        ),
        ("invalid reg_mode", "train:\n  reg_mode: magic_reg\n"),
    ];
    for (label, yaml) in invalid_cases {
        assert!(
            parse_config_str(yaml).is_err(),
            "expected Err for {label}, got Ok"
        );
    }
}

#[test]
fn test_classify_param_optimizer_partition() {
    assert_eq!(
        classify_param_optimizer("blocks.0.attn.q_proj.weight", &[64, 64]),
        ParamOptimKind::AsmMuon
    );
    assert_eq!(
        classify_param_optimizer("blocks.0.mlp.gate_proj.weight", &[128, 64]),
        ParamOptimKind::AsmMuon
    );
    assert_eq!(
        classify_param_optimizer("predictor.fc1.weight", &[128, 64]),
        ParamOptimKind::AsmMuon
    );

    assert_eq!(
        classify_param_optimizer("tok_emb.weight", &[256, 64]),
        ParamOptimKind::AdamW
    );
    assert_eq!(
        classify_param_optimizer("lm_head.weight", &[256, 64]),
        ParamOptimKind::AdamW
    );
    assert_eq!(
        classify_param_optimizer("blocks.0.attn_norm.weight", &[64]),
        ParamOptimKind::AdamW
    );
    assert_eq!(
        classify_param_optimizer("latent_in_proj.alpha", &[1]),
        ParamOptimKind::AdamW
    );
    assert_eq!(
        classify_param_optimizer("lora_a", &[4, 64]),
        ParamOptimKind::AdamW
    );
    assert_eq!(
        classify_param_optimizer("blocks.1.attn.q_proj.lora_b", &[64, 4]),
        ParamOptimKind::AdamW
    );
}

#[test]
fn test_asm_muon_angular_step_ratio_and_ns_orthogonality() {
    let mut rng = ChaCha20Rng::new(42);

    // Wide 16x32 angular step ratio check with weight_decay == 0.0
    let (rows, cols) = (16usize, 32usize);
    let mut w: Vec<f32> = (0..rows * cols)
        .map(|_| rng.next_normal_f32() * 0.02)
        .collect();
    let g: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal_f32()).collect();
    let w_init = w.clone();

    let hp = MuonHyperparams {
        momentum: 0.95,
        nesterov: true,
        ns_steps: 5,
        theta_peak: 0.016,
        ..MuonHyperparams::default()
    };
    let lr_scale = 1.5f32;
    let lr_mult = 0.7f32;
    let meta = vec![ParamGroupMeta {
        lr_scale,
        weight_decay: 0.0,
    }];
    let shapes = [("blocks.0.attn.q_proj.weight", &[rows, cols][..])];
    let mut opt =
        HybridOptimizerState::new(&shapes, &[w.as_slice()], meta, OptimizerKind::AsmMuon, hp);
    let mut g_mut = g.clone();
    {
        let mut ps = [w.as_mut_slice()];
        let mut gs = [g_mut.as_mut_slice()];
        opt.step_all(&mut ps, &mut gs, lr_mult, 3e-4, 100.0)
            .unwrap();
    }
    let delta: Vec<f32> = w.iter().zip(w_init.iter()).map(|(a, b)| a - b).collect();
    let ratio = frob_norm(&delta) / frob_norm(&w_init);
    let expected = (hp.theta_peak as f64) * (lr_mult as f64) * (lr_scale as f64);
    assert!(
        (ratio - expected).abs() < 1e-3,
        "angular step ratio {ratio} != expected {expected}"
    );

    // Tall (32x16) and wide (16x32) Newton-Schulz singular value concentration
    for (r, c) in [(32usize, 16usize), (16usize, 32usize)] {
        let h: Vec<f32> = (0..r * c).map(|_| rng.next_normal_f32()).collect();
        let y = newton_schulz_bf16_cpu(&h, r, c, 5);
        let svs = singular_values(&y, r, c);
        assert_eq!(svs.len(), r.min(c));
        for &s in &svs {
            assert!(
                (0.60..=1.30).contains(&s) && s.is_finite(),
                "shape ({r},{c}) singular value {s} out of expected range near [0.7, 1.2]"
            );
        }
        let mean_sv = svs.iter().sum::<f64>() / (svs.len() as f64);
        assert!(
            (0.70..=1.20).contains(&mean_sv),
            "shape ({r},{c}) mean singular value {mean_sv} out of [0.7, 1.2]"
        );
    }
}

#[test]
fn test_asm_muon_zero_weight_floor_and_mismatch_resume_rejected() {
    let (rows, cols) = (8usize, 8usize);
    let numel = rows * cols;
    let mut w = vec![0.0f32; numel];
    let mut rng = ChaCha20Rng::new(99);
    let mut g: Vec<f32> = (0..numel).map(|_| rng.next_normal_f32()).collect();

    let hp = MuonHyperparams {
        momentum: 0.95,
        nesterov: true,
        ns_steps: 5,
        theta_peak: 0.016,
        ..MuonHyperparams::default()
    };
    let meta = vec![ParamGroupMeta {
        lr_scale: 1.0,
        weight_decay: 0.0,
    }];
    let shapes = [("blocks.0.attn.q_proj.weight", &[rows, cols][..])];
    let names = ["blocks.0.attn.q_proj.weight"];
    let lens = [numel];
    let shape_slices = [&[rows, cols][..]];

    let mut muon_opt = HybridOptimizerState::new(
        &shapes,
        &[w.as_slice()],
        meta.clone(),
        OptimizerKind::AsmMuon,
        hp,
    );
    {
        let mut ps = [w.as_mut_slice()];
        let mut gs = [g.as_mut_slice()];
        muon_opt
            .step_all(&mut ps, &mut gs, 1.0, 3e-4, 100.0)
            .unwrap();
    }
    assert!(w.iter().all(|v| v.is_finite()));
    let w_norm = frob_norm(&w);
    let expected_norm = (hp.theta_peak as f64) * 1e-4 * (numel as f64).sqrt();
    assert!(
        (w_norm - expected_norm).abs() < 1e-3,
        "zero-weight floor norm {w_norm} != expected {expected_norm}"
    );

    // Compare saved tensor bytes for AdamW vs AsmMuon on a 2D internal matrix
    let adamw_opt = HybridOptimizerState::new(
        &shapes,
        &[w.as_slice()],
        meta.clone(),
        OptimizerKind::AdamW,
        hp,
    );
    let adamw_saved = adamw_opt.to_safetensors(&names).unwrap();
    assert!(
        !adamw_saved.contains_key(OPT_META_KIND_KEY),
        "AdamW save must omit __meta__.optimizer_kind for v0.1.0 compatibility"
    );
    assert!(adamw_saved.contains_key("blocks.0.attn.q_proj.weight.m"));
    assert!(adamw_saved.contains_key("blocks.0.attn.q_proj.weight.v"));
    let adamw_state_bytes = adamw_saved["blocks.0.attn.q_proj.weight.m"].bytes.len()
        + adamw_saved["blocks.0.attn.q_proj.weight.v"].bytes.len();

    let muon_saved = muon_opt.to_safetensors(&names).unwrap();
    assert_eq!(read_i64_scalar(&muon_saved, OPT_META_KIND_KEY), 1);
    assert!(muon_saved.contains_key("blocks.0.attn.q_proj.weight.muon_m"));
    assert!(!muon_saved.contains_key("blocks.0.attn.q_proj.weight.m"));
    assert!(!muon_saved.contains_key("blocks.0.attn.q_proj.weight.v"));
    let muon_state_bytes = muon_saved["blocks.0.attn.q_proj.weight.muon_m"].bytes.len();
    assert_eq!(muon_state_bytes * 2, adamw_state_bytes);

    // Legacy AdamW (no __meta__.optimizer_kind) loads as AdamW...
    HybridOptimizerState::load_from_safetensors(
        &adamw_saved,
        &names,
        meta.clone(),
        &lens,
        &shape_slices,
        OptimizerKind::AdamW,
        hp,
    )
    .unwrap();

    // ...and rejects loading as AsmMuon with actionable message.
    let err = HybridOptimizerState::load_from_safetensors(
        &adamw_saved,
        &names,
        meta,
        &lens,
        &shape_slices,
        OptimizerKind::AsmMuon,
        hp,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("asm_muon") && err.contains("--warm-resume-weights"),
        "expected mismatch error mentioning asm_muon and --warm-resume-weights, got: {err}"
    );
}

#[test]
fn test_hybrid_masked_unfreeze_roundtrip() {
    let mut rng = ChaCha20Rng::new(77);
    let (r, c) = (8usize, 8usize);
    let mut p_active: Vec<f32> = (0..r * c).map(|_| rng.next_normal_f32() * 0.1).collect();
    let mut p_frozen: Vec<f32> = (0..r * c).map(|_| rng.next_normal_f32() * 0.1).collect();
    let g_active: Vec<f32> = (0..r * c).map(|_| rng.next_normal_f32()).collect();
    let g_frozen: Vec<f32> = (0..r * c).map(|_| rng.next_normal_f32()).collect();
    let frozen_init = p_frozen.clone();

    let hp = MuonHyperparams {
        momentum: 0.95,
        nesterov: true,
        ns_steps: 5,
        theta_peak: 0.016,
        ..MuonHyperparams::default()
    };
    let meta = vec![
        ParamGroupMeta {
            lr_scale: 1.0,
            weight_decay: 0.05,
        },
        ParamGroupMeta {
            lr_scale: 1.0,
            weight_decay: 0.05,
        },
    ];
    let names = ["bridge.proj.weight", "blocks.0.attn.q_proj.weight"];
    let shapes = [(names[0], &[r, c][..]), (names[1], &[r, c][..])];
    let lens = [r * c, r * c];
    let shape_slices = [&[r, c][..], &[r, c][..]];

    let mut opt = HybridOptimizerState::new(
        &shapes,
        &[p_active.as_slice(), p_frozen.as_slice()],
        meta.clone(),
        OptimizerKind::AsmMuon,
        hp,
    );
    for _ in 0..3 {
        let mut g0 = g_active.clone();
        let mut g1 = g_frozen.clone();
        let mut ps = [p_active.as_mut_slice(), p_frozen.as_mut_slice()];
        let mut gs = [g0.as_mut_slice(), g1.as_mut_slice()];
        opt.step_masked(&mut ps, &mut gs, &[true, false], 1.0, 1e-2, 10.0)
            .unwrap();
    }
    assert_eq!(opt.step, 3);
    assert_eq!(opt.steps, vec![3, 0]);
    assert_eq!(p_frozen, frozen_init);

    let saved = opt.to_safetensors(&names).unwrap();
    let mut reloaded = HybridOptimizerState::load_from_safetensors(
        &saved,
        &names,
        meta.clone(),
        &lens,
        &shape_slices,
        OptimizerKind::AsmMuon,
        hp,
    )
    .unwrap();
    assert_eq!(reloaded.steps, vec![3, 0]);

    // Compare unfrozen step 4 of index 1 against a fresh t=1 AsmMuon step.
    let mut ref_frozen = frozen_init.clone();
    let mut ref_opt = HybridOptimizerState::new(
        &[(names[1], &[r, c][..])],
        &[ref_frozen.as_slice()],
        vec![meta[1]],
        OptimizerKind::AsmMuon,
        hp,
    );
    {
        let mut gf = g_frozen.clone();
        let mut ps = [ref_frozen.as_mut_slice()];
        let mut gs = [gf.as_mut_slice()];
        ref_opt.step_all(&mut ps, &mut gs, 1.0, 1e-2, 10.0).unwrap();
    }
    {
        let mut g0 = g_active.clone();
        let mut g1 = g_frozen.clone();
        let mut ps = [p_active.as_mut_slice(), p_frozen.as_mut_slice()];
        let mut gs = [g0.as_mut_slice(), g1.as_mut_slice()];
        reloaded
            .step_masked(&mut ps, &mut gs, &[true, true], 1.0, 1e-2, 10.0)
            .unwrap();
    }
    assert_eq!(reloaded.step, 4);
    assert_eq!(reloaded.steps, vec![4, 1]);
    assert_eq!(p_frozen, ref_frozen);
}

#[test]
fn test_phase1_phase2_mono_dual_cpu_smoke_with_asm_muon() {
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

    let cfg = tiny_asm_muon_config();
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
        assert_eq!(read_i64_scalar(&opt_t, OPT_META_KIND_KEY), 1);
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
    let p1_args_3 = Phase1Args {
        max_steps: Some(3),
        resume: true,
        ..p1_args_2
    };
    let p1_ckpt = run_phase1(&cfg, &p1_args_3, &backend).unwrap();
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
    let p2_args_3 = Phase2Args {
        max_steps: Some(3),
        phase2a_steps: Some(2),
        phase2b_steps: Some(1),
        resume: true,
        ..p2_args_2
    };
    let p2_ckpt = run_phase2(&cfg, &p2_args_3, &backend).unwrap();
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
    let mono_args_3 = MonoArgs {
        max_steps: Some(3),
        resume: true,
        ..mono_args_2
    };
    let _ = run_mono(&cfg, &mono_args_3, &backend).unwrap();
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
    let dual_args_3 = DualArgs {
        stage3b_steps: Some(2),
        resume: true,
        ..dual_args_2
    };
    let _ = run_dual(&cfg, &dual_args_3, &backend).unwrap();
    check_ckpt(&dual_dir, 3);

    let _ = fs::remove_dir_all(&dir);
}
