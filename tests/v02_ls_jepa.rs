use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use jepa_rs::backend::CpuBackend;
use jepa_rs::backend::Tensor;
use jepa_rs::config::{ExperimentConfig, ModelConfig, TrainConfig};
use jepa_rs::io::json::parse_json;
use jepa_rs::io::safetensors::write_safetensors_atomic;
use jepa_rs::losses::sst::cosine_sst_fwd_bwd;
use jepa_rs::model::JEPAReasoner;
use jepa_rs::rng::ChaCha20Rng;
use jepa_rs::train::collapse::{
    DRIFT_HORIZONS, RolloutDriftMetrics, compute_rollout_drift_from_tensors,
};
use jepa_rs::train::phase2::{Phase2Args, SstStepMetrics, rollout_sst_step_with_dirs, run_phase2};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "jepa_rs_v02_ls_{prefix}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tiny_config() -> ExperimentConfig {
    ExperimentConfig {
        name: "v02_ls_jepa_test".to_string(),
        tier: "unit".to_string(),
        model: ModelConfig {
            vocab_size: 48,
            ctx_len: 12,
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
            ..ModelConfig::default()
        },
        train: TrainConfig {
            cosine_k: 4.0,
            rollout_k_schedule: vec![3, 4],
            parallel_sst_frac: 0.5,
            rollout_loss_weight: 0.65,
            endpoint_loss_weight: 0.0,
            qa_align_frac: 0.0,
            use_vicreg_reg: false,
            use_sigreg: false,
            lambda_sigreg: 0.0,
            sigreg_num_slices: 8,
            batch_size: 2,
            grad_accum_steps: 1,
            lr: 1e-2,
            weight_decay: 0.01,
            warmup_steps: 1,
            max_steps: 2,
            grad_clip: 1.0,
            seed: 20261229,
            checkpoint_every_steps: 2,
            checkpoint_every_minutes: 60,
            ..TrainConfig::default()
        },
        data: None,
    }
}

fn write_bin_shard(path: &Path, tokens: &[u16]) {
    let mut bytes = Vec::with_capacity(tokens.len() * 2);
    for &t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn test_rollout_drift_exact_step_k_semantics() {
    assert_eq!(DRIFT_HORIZONS, [1, 4, 8, 16]);

    // Single batch row, t_max=8, max_steps=4, dim=2, t0=2, k=4.
    // Target vectors at t0 + 1 + s (positions 3, 4, 5, 6) are all [1.0, 0.0].
    let batch_size = 1;
    let t_max = 8;
    let max_steps = 4;
    let dim = 2;
    let t0s = [2usize];
    let ks = [4usize];
    let cosine_k = 4.0f32;

    let mut z_target = vec![0.0f32; batch_size * t_max * dim];
    for pos in 0..t_max {
        z_target[pos * dim] = 1.0;
        z_target[pos * dim + 1] = 0.0;
    }

    // Construct predictions at steps s=0,1,2,3:
    // s=0 (k=1): angle theta0 = 60 deg -> cos = 0.5 -> loss l1 = 4*(1-0.5) = 2.0
    // s=1 (k=2): cos = 1.0 (loss 0.0)
    // s=2 (k=3): cos = 1.0 (loss 0.0)
    // s=3 (k=4): angle theta3 = 90 deg -> cos = 0.0 -> loss l4 = 4*(1-0.0) = 4.0
    // Notice mean(l1..l4) = 1.5 != l4 = 4.0, so cumulative mean would fail loudly.
    let mut p_rollout = vec![0.0f32; batch_size * max_steps * dim];
    // s=0 (k=1)
    p_rollout[0] = 0.5;
    p_rollout[1] = (1.0f32 - 0.25).sqrt();
    // s=1 (k=2)
    p_rollout[2] = 1.0;
    p_rollout[3] = 0.0;
    // s=2 (k=3)
    p_rollout[4] = 1.0;
    p_rollout[5] = 0.0;
    // s=3 (k=4)
    p_rollout[6] = 0.0;
    p_rollout[7] = 1.0;

    let l1_expected = cosine_sst_fwd_bwd(
        &Tensor::from_vec(vec![1, dim], p_rollout[0..2].to_vec()).unwrap(),
        &Tensor::from_vec(vec![1, dim], z_target[6..8].to_vec()).unwrap(),
        None,
        cosine_k,
    )
    .0;
    let l4_expected = cosine_sst_fwd_bwd(
        &Tensor::from_vec(vec![1, dim], p_rollout[6..8].to_vec()).unwrap(),
        &Tensor::from_vec(vec![1, dim], z_target[12..14].to_vec()).unwrap(),
        None,
        cosine_k,
    )
    .0;

    let metrics: RolloutDriftMetrics = compute_rollout_drift_from_tensors(
        &p_rollout, &z_target, batch_size, t_max, max_steps, dim, &t0s, &ks, cosine_k,
    )
    .unwrap()
    .expect("expected drift metrics");

    assert_eq!(metrics.k_max, 4);
    assert_eq!(metrics.loss_by_k.len(), 2);
    assert_eq!(metrics.loss_by_k[0].0, 1);
    assert_eq!(metrics.loss_by_k[1].0, 4);
    assert!(
        (metrics.loss_by_k[0].1 - l1_expected).abs() < 1e-6,
        "k=1 loss mismatch: got {} expected {}",
        metrics.loss_by_k[0].1,
        l1_expected
    );
    assert!(
        (metrics.loss_by_k[1].1 - l4_expected).abs() < 1e-6,
        "k=4 loss mismatch: got {} expected {}",
        metrics.loss_by_k[1].1,
        l4_expected
    );
    let expected_rel = (l4_expected - l1_expected) / l1_expected.max(1e-8) * 100.0;
    assert_eq!(metrics.rel_drift_pct.len(), 1);
    assert_eq!(metrics.rel_drift_pct[0].0, 4);
    assert!(
        (metrics.rel_drift_pct[0].1 - expected_rel).abs() < 1e-4,
        "rel_drift_pct mismatch: got {} expected {}",
        metrics.rel_drift_pct[0].1,
        expected_rel
    );
}

#[test]
fn test_rollout_drift_caps_horizon_on_short_sequences() {
    let dim = 4;
    let cosine_k = 4.0f32;
    let latent_steps = 16usize;

    // valid_len = 6, latent_steps = 16 -> k_max = min(16, 16, 6 - 2) = 4, horizons [1, 4].
    let valid_len = 6usize;
    let k_max = 16usize.min(latent_steps).min(valid_len.saturating_sub(2));
    assert_eq!(k_max, 4);
    let t0 = (valid_len - k_max - 1).max(1);
    assert_eq!(t0, 1);

    let p_rollout = vec![1.0f32; k_max * dim];
    let z_target = vec![1.0f32; valid_len * dim];
    let m = compute_rollout_drift_from_tensors(
        &p_rollout,
        &z_target,
        1,
        valid_len,
        k_max,
        dim,
        &[t0],
        &[k_max],
        cosine_k,
    )
    .unwrap()
    .expect("expected metrics for valid_len=6");
    assert_eq!(m.k_max, 4);
    let ks: Vec<usize> = m.loss_by_k.iter().map(|&(k, _)| k).collect();
    assert_eq!(ks, vec![1, 4]);

    // valid_len = 2 -> k_max = 0 -> Ok(None).
    let short_valid_len = 2usize;
    let short_k = 16usize
        .min(latent_steps)
        .min(short_valid_len.saturating_sub(2));
    assert_eq!(short_k, 0);
    let m_none = compute_rollout_drift_from_tensors(
        &[],
        &vec![1.0f32; short_valid_len * dim],
        1,
        short_valid_len,
        0,
        dim,
        &[1],
        &[0],
        cosine_k,
    )
    .unwrap();
    assert!(m_none.is_none());
}

#[test]
fn test_endpoint_loss_weight_convex_blend_preserves_total_scale() {
    let backend = CpuBackend;
    let base_cfg = tiny_config();
    let mut init_rng = ChaCha20Rng::new(777);
    let online_init = JEPAReasoner::new_phase2_sst(&base_cfg.model, &mut init_rng).unwrap();
    let target = JEPAReasoner::new_phase2_sst(&base_cfg.model, &mut init_rng).unwrap();

    let batch_size = 2;
    let t_max = 10;
    let valid_lens = [10usize, 9usize];
    let t0s = [4usize, 3usize];
    let rollout_ks = [4usize, 3usize];
    let mut data_rng = ChaCha20Rng::new(888);
    let padded_ids: Vec<u32> = (0..batch_size * t_max)
        .map(|_| data_rng.gen_range(base_cfg.model.vocab_size) as u32)
        .collect();

    let run_with_w = |w_end: f64| -> (SstStepMetrics, Vec<(String, Vec<f32>)>) {
        let mut cfg = base_cfg.clone();
        cfg.train.endpoint_loss_weight = w_end;
        let mut online = online_init.clone();
        online.zero_grad();
        let mut rng = ChaCha20Rng::new(999);
        let m = rollout_sst_step_with_dirs(
            &cfg,
            &mut online,
            &target,
            &backend,
            &padded_ids,
            batch_size,
            t_max,
            &valid_lens,
            &t0s,
            &rollout_ks,
            1.0,
            &mut rng,
            None,
            None,
        )
        .unwrap();
        let grads = online
            .named_params_grads_mut()
            .into_iter()
            .map(|(n, _, _, g)| (n.to_string(), g.to_vec()))
            .collect();
        (m, grads)
    };

    let (m0, g0) = run_with_w(0.0);
    let (m05, g05) = run_with_w(0.5);
    let (m1, g1) = run_with_w(1.0);

    let r_w = base_cfg.train.rollout_loss_weight;
    assert_eq!(m0.endpoint, 0.0, "w_end=0.0 must leave endpoint == 0.0");
    assert!(m05.endpoint > 0.0);
    assert!(m1.endpoint > 0.0);

    // Prefix and rollout trajectory losses are independent of w_end.
    assert!((m0.prefix - m05.prefix).abs() < 1e-6);
    assert!((m0.prefix - m1.prefix).abs() < 1e-6);
    assert!((m0.rollout - m05.rollout).abs() < 1e-6);
    assert!((m0.rollout - m1.rollout).abs() < 1e-6);
    assert!((m05.endpoint - m1.endpoint).abs() < 1e-6);

    for (w_end, m) in [(0.0, m0), (0.5, m05), (1.0, m1)] {
        let expected_sst =
            (1.0 - r_w) * m.prefix + r_w * ((1.0 - w_end) * m.rollout + w_end * m.endpoint);
        assert!(
            (m.sst - expected_sst).abs() < 1e-5,
            "w_end={w_end}: sst={} expected={expected_sst}",
            m.sst
        );
    }

    // Gradients must blend linearly as g05 == 0.5 * g0 + 0.5 * g1.
    for ((n0, v0), ((_, v05), (_, v1))) in g0.iter().zip(g05.iter().zip(g1.iter())) {
        for i in 0..v0.len() {
            let expected = 0.5 * v0[i] + 0.5 * v1[i];
            assert!(
                (v05[i] - expected).abs() < 1e-4,
                "grad {n0}[{i}] blend mismatch: got {} expected {expected}",
                v05[i]
            );
        }
    }
}

#[test]
fn test_phase2_cpu_checkpoint_logs_multi_horizon_drift_and_endpoint() {
    let dir = TempDirGuard::new("phase2_logs");
    let shards_dir = dir.path().join("shards");
    fs::create_dir_all(&shards_dir).unwrap();
    let ckpt_dir = dir.path().join("ckpt");
    let p1_path = dir.path().join("backbone.safetensors");

    let mut cfg = tiny_config();
    cfg.train.endpoint_loss_weight = 0.3;
    cfg.train.checkpoint_every_steps = 2;
    cfg.train.max_steps = 2;
    cfg.train.parallel_sst_frac = 0.5;

    let mut tok_rng = ChaCha20Rng::new(12345);
    let tokens: Vec<u16> = (0..1024)
        .map(|_| tok_rng.gen_range(cfg.model.vocab_size) as u16)
        .collect();
    write_bin_shard(&shards_dir.join("train_000.bin"), &tokens);

    let mut model_rng = ChaCha20Rng::new(54321);
    let model = JEPAReasoner::new_phase2_sst(&cfg.model, &mut model_rng).unwrap();
    let all_tensors = model.to_safetensors().unwrap();
    let p1_tensors: BTreeMap<_, _> = all_tensors
        .into_iter()
        .filter(|(k, _)| !k.starts_with("predictor.") && !k.starts_with("latent_in_proj."))
        .collect();
    write_safetensors_atomic(&p1_path, &p1_tensors).unwrap();

    let backend = CpuBackend;
    let args = Phase2Args {
        shards_dir,
        qa_sst_path: None,
        qa_align_path: None,
        step_qa_path: None,
        phase1_ckpt: p1_path,
        ckpt_dir: ckpt_dir.clone(),
        device: "cpu".to_string(),
        grad_checkpointing: "none".to_string(),
        log_every: 1,
        resume: false,
        warm_resume_weights: None,
        rewarmup_steps: 0,
        max_steps: Some(2),
        phase2a_steps: None,
        phase2b_steps: None,
        weave_profile_out: None,
        weave_profile_steps: 1,
    };
    let _out = run_phase2(&cfg, &args, &backend).unwrap();

    let state_text = fs::read_to_string(ckpt_dir.join("latest").join("train_state.json")).unwrap();
    let state = parse_json(&state_text).unwrap();
    assert!(
        state.get("drift_loss_k1").is_some(),
        "train_state.json missing drift_loss_k1: {state_text}"
    );
    assert!(
        state.get("rel_drift_pct").is_some(),
        "train_state.json missing rel_drift_pct: {state_text}"
    );
    assert!(
        state.get("endpoint_loss").is_some(),
        "train_state.json missing endpoint_loss: {state_text}"
    );
    let ep_val = state.get("endpoint_loss").unwrap().as_f64().unwrap();
    assert!(
        ep_val > 0.0,
        "expected positive endpoint_loss on rollout step, got {ep_val}"
    );

    let metrics_text = fs::read_to_string(ckpt_dir.join("metrics.jsonl")).unwrap();
    let last_line = metrics_text.lines().last().expect("metrics.jsonl empty");
    let metrics = parse_json(last_line).unwrap();
    assert!(metrics.get("drift_loss_k1").is_some());
    assert!(metrics.get("rel_drift_pct").is_some());
    assert!(metrics.get("endpoint_loss").is_some());
}
