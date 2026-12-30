use std::collections::{BTreeMap, BTreeSet};

use crate::backend::{Backend, build_rope_tables};
use crate::config::ModelConfig;
use crate::error::{AppError, Result};
use crate::io::safetensors::TensorData;
use crate::model::lora::LoRAAdapter;
use crate::model::step_heads::{StepHeads, is_v4_step_head_param};
use crate::model::{
    BlockPrefillCache, LoRALinearCache, Param, TransformerBlock, add_inplace, check_exact_keys,
    compute_rms, get_rope_tables, linear_lora_bwd, linear_lora_fwd, silu_bwd, silu_fwd,
};
use crate::rng::ChaCha20Rng;

/// Forward outputs of `JEPAReasoner::prefill_and_rollout_fwd_cached`.
#[derive(Debug, Clone)]
pub struct RolloutOutput {
    pub z_enc_prefix: Vec<f32>,
    pub p_prefix: Vec<f32>,
    pub z_enc_rollout: Vec<f32>,
    pub p_rollout: Vec<f32>,
    pub z_mid_rollout: Option<Vec<f32>>,
    pub batch_size: usize,
    pub t_max: usize,
    pub max_steps: usize,
}

#[derive(Debug, Clone)]
struct HybridNormCache {
    x_in: Vec<f32>,
    rms_out: Vec<f32>,
    inv_rms: Vec<f32>,
    l2_norm: Vec<f32>,
}

#[derive(Debug, Clone)]
struct PredictorCache {
    z_in: Vec<f32>,
    norm_out: Vec<f32>,
    inv_rms: Vec<f32>,
    h1: Vec<f32>,
    a1: Vec<f32>,
    sum_zh: Vec<f32>,
    l2_norm: Vec<f32>,
    lora_fc1: Option<LoRALinearCache>,
    lora_fc2: Option<LoRALinearCache>,
}

#[derive(Debug, Clone)]
struct LatentInProjCache {
    z_in: Vec<f32>,
    proj_out: Vec<f32>,
    norm_out: Vec<f32>,
    inv_rms: Vec<f32>,
    lora_proj: Option<LoRALinearCache>,
}

#[derive(Debug, Clone)]
struct StepBlockCache {
    x_in: Vec<f32>,
    attn_norm_out: Vec<f32>,
    attn_inv_rms: Vec<f32>,
    q_step_rot: Vec<f32>,
    attn_out_step: Vec<f32>,
    attn_lse_step: Vec<f32>,
    x_mid: Vec<f32>,
    mlp_norm_out: Vec<f32>,
    mlp_inv_rms: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    swiglu_out: Vec<f32>,
    lora_q: Option<LoRALinearCache>,
    lora_k: Option<LoRALinearCache>,
    lora_v: Option<LoRALinearCache>,
    lora_o: Option<LoRALinearCache>,
}

#[derive(Debug, Clone)]
struct RolloutStepCache {
    active: Vec<bool>,
    pos_offsets: Vec<usize>,
    in_proj: LatentInProjCache,
    blocks: Vec<StepBlockCache>,
    h_mid: Option<Vec<f32>>,
    z_mid_norm: Option<Vec<f32>>,
    norm_f: HybridNormCache,
    predictor: PredictorCache,
}

/// Saved forward state required for `prefill_and_rollout_bwd` (static KV cache, zero snapshots).
#[derive(Debug, Clone)]
pub struct RolloutCache {
    pub batch_size: usize,
    pub t_max: usize,
    pub max_steps: usize,
    pub cache_cap: usize,
    pub return_mid: bool,
    pub used_step_boundary_emb: bool,
    pub mid_idx: usize,
    pub t0s: Vec<usize>,
    pub rollout_ks: Vec<usize>,
    pub prefix_ids: Vec<u32>,
    prefix_blocks: Vec<BlockPrefillCache>,
    prefix_norm_f: HybridNormCache,
    prefix_predictor: PredictorCache,
    k_caches: Vec<Vec<f32>>,
    v_caches: Vec<Vec<f32>>,
    steps: Vec<RolloutStepCache>,
}

impl PredictorCache {
    pub fn l2_norm(&self) -> &[f32] {
        &self.l2_norm
    }
}

impl RolloutCache {
    pub fn prefix_l2_norm(&self) -> &[f32] {
        self.prefix_predictor.l2_norm()
    }

    /// Returns rollout pre-L2 predictor norms in `[batch_size, max_steps]` (`bi * max_steps + s`) layout.
    pub fn rollout_l2_norm(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.batch_size * self.max_steps];
        for (s, sc) in self.steps.iter().enumerate() {
            for bi in 0..self.batch_size {
                if sc.active[bi] {
                    out[bi * self.max_steps + s] = sc.predictor.l2_norm[bi];
                }
            }
        }
        out
    }

    /// Read-only parity trace of the prefix backbone: returns `(embed, per_block(post_attn, post_mlp))`.
    pub fn extract_prefix_trace(&self) -> super::PrefixLayerTrace {
        let embed = self
            .prefix_blocks
            .first()
            .map(|b| b.x_in.clone())
            .unwrap_or_else(|| self.prefix_norm_f.x_in.clone());
        let mut blocks = Vec::with_capacity(self.prefix_blocks.len());
        for (i, bc) in self.prefix_blocks.iter().enumerate() {
            let post_mlp = if i + 1 < self.prefix_blocks.len() {
                self.prefix_blocks[i + 1].x_in.clone()
            } else {
                self.prefix_norm_f.x_in.clone()
            };
            blocks.push((bc.x_mid.clone(), post_mlp));
        }
        (embed, blocks)
    }
}

/// Saved forward state for parallel `forward_encode_latents_with_cache`.
#[derive(Debug, Clone)]
pub struct EncodeCache {
    pub batch_size: usize,
    pub seq_len: usize,
    pub input_ids: Vec<u32>,
    pub valid_lens: Option<Vec<usize>>,
    blocks: Vec<BlockPrefillCache>,
    norm_f: HybridNormCache,
}

/// Saved forward state for `predict_next_latent_with_cache`.
#[derive(Debug, Clone)]
pub struct PredictCache {
    pub rows: usize,
    inner: PredictorCache,
}

impl PredictCache {
    pub fn l2_norm(&self) -> &[f32] {
        self.inner.l2_norm()
    }
}

/// Decoder-only `JEPAReasoner` in `phase2_sst` mode matching `jepa_lab.model.reasoner.JEPAReasoner`.
#[derive(Debug, Clone)]
pub struct JEPAReasoner {
    pub cfg: ModelConfig,
    pub tok_emb: Param,
    pub(crate) blocks: Vec<TransformerBlock>,
    pub norm_f_weight: Param,
    pub latent_in_proj_proj: Param,
    pub latent_in_proj_norm: Param,
    pub latent_in_proj_alpha: Param,
    pub predictor_norm: Param,
    pub predictor_fc1: Param,
    pub predictor_fc2: Param,
    pub step_heads: Option<StepHeads>,
    rope_max_len: usize,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl JEPAReasoner {
    pub fn new_phase2_sst(cfg: &ModelConfig, rng: &mut ChaCha20Rng) -> Result<Self> {
        Self::new_phase2_sst_inner(cfg, rng, true)
    }

    /// Build a `phase2_sst` target/EMA reasoner (identical backbone/predictor, always `step_heads: None`).
    pub fn new_phase2_target(cfg: &ModelConfig, rng: &mut ChaCha20Rng) -> Result<Self> {
        Self::new_phase2_sst_inner(cfg, rng, false)
    }

    fn new_phase2_sst_inner(
        cfg: &ModelConfig,
        rng: &mut ChaCha20Rng,
        with_step_heads: bool,
    ) -> Result<Self> {
        cfg.validate()?;
        let std = 0.02f32;
        let resid_std = std / (2.0f64 * cfg.n_layers as f64).sqrt() as f32;
        let head_dim = cfg.d_model / cfg.n_heads;

        let tok_emb = Param::normal(
            "tok_emb.weight",
            vec![cfg.vocab_size, cfg.d_model],
            std,
            rng,
        )?;
        let init_alpha = compute_rms(&tok_emb.data);

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(TransformerBlock::new(
                &format!("blocks.{i}"),
                cfg.d_model,
                cfg.d_ff,
                resid_std,
                rng,
            )?);
        }

        let norm_f_weight = Param::ones("norm_f.rms_norm.weight", vec![cfg.d_model])?;
        let latent_in_proj_proj = Param::normal(
            "latent_in_proj.proj.weight",
            vec![cfg.d_model, cfg.d_model],
            std,
            rng,
        )?;
        let latent_in_proj_norm = Param::ones("latent_in_proj.norm.weight", vec![cfg.d_model])?;
        let latent_in_proj_alpha = Param::scalar("latent_in_proj.alpha", init_alpha);

        let pred_hidden = cfg
            .d_model
            .checked_mul(2)
            .ok_or_else(|| AppError::InvalidInput("predictor hidden dim overflow".to_string()))?;
        let predictor_norm = Param::ones("predictor.norm.weight", vec![cfg.d_model])?;
        let predictor_fc1 = Param::normal(
            "predictor.fc1.weight",
            vec![pred_hidden, cfg.d_model],
            std,
            rng,
        )?;
        let predictor_fc2 = Param::normal(
            "predictor.fc2.weight",
            vec![cfg.d_model, pred_hidden],
            1e-3,
            rng,
        )?;

        let rope_max_len = cfg.ctx_len.max(cfg.latent_steps);
        let (rope_cos, rope_sin) = build_rope_tables(rope_max_len, head_dim, cfg.rope_theta as f32);
        let step_heads = if with_step_heads {
            StepHeads::new(cfg, rng)?
        } else {
            None
        };

        Ok(Self {
            cfg: cfg.clone(),
            tok_emb,
            blocks,
            norm_f_weight,
            latent_in_proj_proj,
            latent_in_proj_norm,
            latent_in_proj_alpha,
            predictor_norm,
            predictor_fc1,
            predictor_fc2,
            step_heads,
            rope_max_len,
            rope_cos,
            rope_sin,
        })
    }

    pub fn mid_idx(&self) -> usize {
        (self.blocks.len() / 2).saturating_sub(1)
    }

    fn all_params(&self) -> Vec<&Param> {
        let extra = self.step_heads.as_ref().map_or(0, |h| h.params().len());
        let mut out = Vec::with_capacity(1 + self.blocks.len() * 9 + 7 + extra);
        out.push(&self.tok_emb);
        for blk in &self.blocks {
            out.extend_from_slice(&blk.params());
        }
        out.push(&self.norm_f_weight);
        out.push(&self.latent_in_proj_proj);
        out.push(&self.latent_in_proj_norm);
        out.push(&self.latent_in_proj_alpha);
        out.push(&self.predictor_norm);
        out.push(&self.predictor_fc1);
        out.push(&self.predictor_fc2);
        if let Some(ref sh) = self.step_heads {
            out.extend(sh.params());
        }
        out
    }

    fn all_params_mut(&mut self) -> Vec<&mut Param> {
        let extra = self.step_heads.as_ref().map_or(0, |h| h.params().len());
        let mut out = Vec::with_capacity(1 + self.blocks.len() * 9 + 7 + extra);
        out.push(&mut self.tok_emb);
        for blk in &mut self.blocks {
            out.extend(blk.params_mut());
        }
        out.push(&mut self.norm_f_weight);
        out.push(&mut self.latent_in_proj_proj);
        out.push(&mut self.latent_in_proj_norm);
        out.push(&mut self.latent_in_proj_alpha);
        out.push(&mut self.predictor_norm);
        out.push(&mut self.predictor_fc1);
        out.push(&mut self.predictor_fc2);
        if let Some(ref mut sh) = self.step_heads {
            out.extend(sh.params_mut());
        }
        out
    }

    pub fn zero_grad(&mut self) {
        for p in self.all_params_mut() {
            p.zero_grad();
        }
    }

    pub fn named_params(&self) -> Vec<(&str, &[f32])> {
        self.all_params()
            .into_iter()
            .map(|p| (p.name.as_str(), p.data.as_slice()))
            .collect()
    }

    pub fn named_params_mut(&mut self) -> Vec<(&str, &mut [f32])> {
        self.all_params_mut()
            .into_iter()
            .map(|p| (p.name.as_str(), p.data.as_mut_slice()))
            .collect()
    }

    pub fn named_grads(&self) -> Vec<(&str, &[f32])> {
        self.all_params()
            .into_iter()
            .map(|p| (p.name.as_str(), p.grad.as_slice()))
            .collect()
    }

    pub fn named_grads_mut(&mut self) -> Vec<(&str, &mut [f32])> {
        self.all_params_mut()
            .into_iter()
            .map(|p| (p.name.as_str(), p.grad.as_mut_slice()))
            .collect()
    }

    pub fn named_params_grads_mut(&mut self) -> Vec<super::ParamGradRef<'_>> {
        self.all_params_mut()
            .into_iter()
            .map(|p| {
                (
                    p.name.as_str(),
                    p.shape.as_slice(),
                    p.data.as_mut_slice(),
                    p.grad.as_mut_slice(),
                )
            })
            .collect()
    }

    pub fn named_shapes(&self) -> Vec<(&str, &[usize])> {
        self.all_params()
            .into_iter()
            .map(|p| (p.name.as_str(), p.shape.as_slice()))
            .collect()
    }

    pub fn to_safetensors(&self) -> Result<BTreeMap<String, TensorData>> {
        let mut out = BTreeMap::new();
        for p in self.all_params() {
            out.insert(p.name.clone(), p.to_tensor_data()?);
        }
        Ok(out)
    }

    pub fn load_safetensors(&mut self, state: &BTreeMap<String, TensorData>) -> Result<()> {
        let expected: Vec<String> = self
            .all_params()
            .into_iter()
            .map(|p| p.name.clone())
            .collect();
        let expected_refs: Vec<&str> = expected.iter().map(String::as_str).collect();
        check_exact_keys("JEPAReasoner(phase2_sst)", &expected_refs, state)?;
        for p in self.all_params_mut() {
            let td = state
                .get(&p.name)
                .ok_or_else(|| AppError::Format(format!("missing key '{}'", p.name)))?;
            p.load_from_tensor(td)?;
        }
        Ok(())
    }

    /// Warm-resume from a checkpoint that may omit student-only V4 step-head keys.
    ///
    /// Requires all core keys strictly, rejects unexpected extra keys, and leaves any
    /// missing V4 head keys freshly initialized (returning their names).
    pub fn load_safetensors_warm_resume(
        &mut self,
        state: &BTreeMap<String, TensorData>,
    ) -> Result<Vec<String>> {
        let expected: Vec<String> = self
            .all_params()
            .into_iter()
            .map(|p| p.name.clone())
            .collect();
        let expected_set: BTreeSet<&str> = expected.iter().map(String::as_str).collect();

        let unexpected: Vec<&str> = state
            .keys()
            .map(String::as_str)
            .filter(|k| !expected_set.contains(k))
            .collect();
        let mut missing_core = Vec::new();
        let mut missing_v4 = Vec::new();
        for &k in &expected_set {
            if !state.contains_key(k) {
                if is_v4_step_head_param(k) {
                    missing_v4.push(k.to_string());
                } else {
                    missing_core.push(k);
                }
            }
        }
        if !missing_core.is_empty() || !unexpected.is_empty() {
            return Err(AppError::Format(format!(
                "JEPAReasoner::load_safetensors_warm_resume state_dict mismatch: missing_core={missing_core:?}, unexpected={unexpected:?}"
            )));
        }

        for p in self.all_params_mut() {
            if let Some(td) = state.get(&p.name) {
                p.load_from_tensor(td)?;
            }
        }
        Ok(missing_v4)
    }

    /// Load all non-V4 keys into a target reasoner, ignoring any student-only V4 head keys in `state`.
    pub fn load_safetensors_ignore_v4_heads(
        &mut self,
        state: &BTreeMap<String, TensorData>,
    ) -> Result<()> {
        let filtered: BTreeMap<String, TensorData> = state
            .iter()
            .filter(|(k, _)| !is_v4_step_head_param(k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        self.load_safetensors(&filtered)
    }

    /// Warm-start a `phase2_sst` reasoner from a Phase-1 state dict (handles deduplicated `lm_head.weight`).
    pub fn load_phase1_state_dict(&mut self, state: &BTreeMap<String, TensorData>) -> Result<()> {
        let mut remapped: BTreeMap<String, TensorData> = BTreeMap::new();
        let has_tok_emb = state.contains_key("tok_emb.weight");
        for (key, val) in state {
            if key == "lm_head.weight" {
                if !has_tok_emb {
                    remapped.insert("tok_emb.weight".to_string(), val.clone());
                }
                continue;
            }
            if key == "norm_f.weight" {
                remapped.insert("norm_f.rms_norm.weight".to_string(), val.clone());
                continue;
            }
            remapped.insert(key.clone(), val.clone());
        }

        let mut expected_backbone = BTreeSet::new();
        expected_backbone.insert("tok_emb.weight".to_string());
        expected_backbone.insert("norm_f.rms_norm.weight".to_string());
        for blk in &self.blocks {
            for p in blk.params() {
                expected_backbone.insert(p.name.clone());
            }
        }
        let expected_refs: Vec<&str> = expected_backbone.iter().map(String::as_str).collect();
        check_exact_keys(
            "JEPAReasoner::load_phase1_state_dict",
            &expected_refs,
            &remapped,
        )?;

        self.tok_emb.load_from_tensor(
            remapped
                .get("tok_emb.weight")
                .ok_or_else(|| AppError::Format("missing tok_emb.weight".to_string()))?,
        )?;
        for blk in &mut self.blocks {
            for p in blk.params_mut() {
                let td = remapped
                    .get(&p.name)
                    .ok_or_else(|| AppError::Format(format!("missing key '{}'", p.name)))?;
                p.load_from_tensor(td)?;
            }
        }
        self.norm_f_weight.load_from_tensor(
            remapped
                .get("norm_f.rms_norm.weight")
                .ok_or_else(|| AppError::Format("missing norm_f.rms_norm.weight".to_string()))?,
        )?;
        self.latent_in_proj_alpha.data[0] = compute_rms(&self.tok_emb.data);
        self.latent_in_proj_alpha.grad[0] = 0.0;
        Ok(())
    }

    fn hybrid_norm_fwd<B: Backend>(
        &self,
        backend: &B,
        x: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, HybridNormCache)> {
        let d_model = self.cfg.d_model;
        let eps = self.cfg.norm_eps as f32;
        let n = rows * d_model;
        let mut out = vec![0.0f32; n];
        let mut rms_out = vec![0.0f32; n];
        let mut inv_rms = vec![0.0f32; rows];
        let mut l2_norm = vec![0.0f32; rows];
        backend.hybridnorm_fwd(
            x,
            &self.norm_f_weight.data,
            rows,
            d_model,
            eps,
            &mut out,
            &mut rms_out,
            &mut inv_rms,
            &mut l2_norm,
        )?;
        Ok((
            out,
            HybridNormCache {
                x_in: x.to_vec(),
                rms_out,
                inv_rms,
                l2_norm,
            },
        ))
    }

    fn hybrid_norm_bwd<B: Backend>(
        &mut self,
        backend: &B,
        d_out: &[f32],
        cache: &HybridNormCache,
        rows: usize,
        accum_base_grad: bool,
    ) -> Result<Vec<f32>> {
        let d_model = self.cfg.d_model;
        let eps = self.cfg.norm_eps as f32;
        let mut d_x = vec![0.0f32; rows * d_model];
        let mut dummy_dw = if accum_base_grad {
            Vec::new()
        } else {
            vec![0.0f32; d_model]
        };
        let dw = if accum_base_grad {
            &mut self.norm_f_weight.grad
        } else {
            &mut dummy_dw
        };
        backend.hybridnorm_bwd(
            d_out,
            &cache.x_in,
            &self.norm_f_weight.data,
            &cache.rms_out,
            &cache.inv_rms,
            &cache.l2_norm,
            rows,
            d_model,
            eps,
            &mut d_x,
            dw,
        )?;
        Ok(d_x)
    }

    #[allow(clippy::too_many_arguments)]
    fn predictor_fwd<B: Backend>(
        &self,
        backend: &B,
        z: &[f32],
        rows: usize,
        lora: Option<&LoRAAdapter>,
        training: bool,
        mut rng: Option<&mut ChaCha20Rng>,
    ) -> Result<(Vec<f32>, PredictorCache)> {
        let d_model = self.cfg.d_model;
        let hidden = d_model * 2;
        let eps = self.cfg.norm_eps as f32;
        let mut norm_out = vec![0.0f32; rows * d_model];
        let mut inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            z,
            &self.predictor_norm.data,
            rows,
            d_model,
            eps,
            &mut norm_out,
            &mut inv_rms,
        )?;

        let mut h1 = vec![0.0f32; rows * hidden];
        let lora_fc1 = linear_lora_fwd(
            backend,
            &norm_out,
            &self.predictor_fc1,
            rows,
            &mut h1,
            lora.map(|l| &l.predictor_fc1),
            training,
            rng.as_deref_mut(),
        )?;
        let mut a1 = vec![0.0f32; rows * hidden];
        silu_fwd(&h1, &mut a1);

        let mut h2 = vec![0.0f32; rows * d_model];
        let lora_fc2 = linear_lora_fwd(
            backend,
            &a1,
            &self.predictor_fc2,
            rows,
            &mut h2,
            lora.map(|l| &l.predictor_fc2),
            training,
            rng,
        )?;

        let mut sum_zh = z.to_vec();
        add_inplace(&mut sum_zh, &h2);

        let mut out = vec![0.0f32; rows * d_model];
        let mut l2_norm = vec![0.0f32; rows];
        backend.l2_norm_fwd(&sum_zh, rows, d_model, eps, &mut out, &mut l2_norm)?;

        Ok((
            out,
            PredictorCache {
                z_in: z.to_vec(),
                norm_out,
                inv_rms,
                h1,
                a1,
                sum_zh,
                l2_norm,
                lora_fc1,
                lora_fc2,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn predictor_bwd<B: Backend>(
        &mut self,
        backend: &B,
        d_out: &[f32],
        cache: &PredictorCache,
        rows: usize,
        accum_base_grad: bool,
        mut lora: Option<&mut LoRAAdapter>,
        d_l2_norm: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let d_model = self.cfg.d_model;
        let hidden = d_model * 2;
        let eps = self.cfg.norm_eps as f32;

        let mut d_sum = vec![0.0f32; rows * d_model];
        backend.l2_norm_bwd(
            d_out,
            &cache.sum_zh,
            &cache.l2_norm,
            rows,
            d_model,
            eps,
            &mut d_sum,
        )?;
        if let Some(d_rho) = d_l2_norm {
            if d_rho.len() != rows {
                return Err(AppError::ShapeMismatch {
                    name: "JEPAReasoner::predictor_bwd.d_l2_norm".to_string(),
                    expected: vec![rows],
                    got: vec![d_rho.len()],
                });
            }
            for (r, (&dr, &r_norm)) in d_rho.iter().zip(cache.l2_norm.iter()).enumerate() {
                if dr != 0.0 && r_norm > 0.0 {
                    let scale = (dr as f64) / (r_norm as f64);
                    let off = r * d_model;
                    for j in 0..d_model {
                        d_sum[off + j] += ((cache.sum_zh[off + j] as f64) * scale) as f32;
                    }
                }
            }
        }

        let mut d_a1 = vec![0.0f32; rows * hidden];
        let l_fc2 = lora.as_mut().map(|l| &mut l.predictor_fc2);
        linear_lora_bwd(
            backend,
            &d_sum,
            &cache.a1,
            &mut self.predictor_fc2,
            rows,
            &mut d_a1,
            accum_base_grad,
            l_fc2,
            cache.lora_fc2.as_ref(),
        )?;

        let mut d_h1 = vec![0.0f32; rows * hidden];
        silu_bwd(&d_a1, &cache.h1, &mut d_h1);

        let mut d_norm_out = vec![0.0f32; rows * d_model];
        let l_fc1 = lora.as_mut().map(|l| &mut l.predictor_fc1);
        linear_lora_bwd(
            backend,
            &d_h1,
            &cache.norm_out,
            &mut self.predictor_fc1,
            rows,
            &mut d_norm_out,
            accum_base_grad,
            l_fc1,
            cache.lora_fc1.as_ref(),
        )?;

        let mut d_z_norm = vec![0.0f32; rows * d_model];
        let mut dummy_dw = if accum_base_grad {
            Vec::new()
        } else {
            vec![0.0f32; d_model]
        };
        let dw = if accum_base_grad {
            &mut self.predictor_norm.grad
        } else {
            &mut dummy_dw
        };
        backend.rmsnorm_bwd(
            &d_norm_out,
            &cache.z_in,
            &self.predictor_norm.data,
            &cache.inv_rms,
            rows,
            d_model,
            &mut d_z_norm,
            dw,
        )?;
        add_inplace(&mut d_sum, &d_z_norm);
        Ok(d_sum)
    }

    fn latent_in_proj_fwd<B: Backend>(
        &self,
        backend: &B,
        z: &[f32],
        rows: usize,
        lora: Option<&LoRAAdapter>,
        training: bool,
        rng: Option<&mut ChaCha20Rng>,
    ) -> Result<(Vec<f32>, LatentInProjCache)> {
        let d_model = self.cfg.d_model;
        let eps = self.cfg.norm_eps as f32;
        let mut proj_out = vec![0.0f32; rows * d_model];
        let lora_proj = linear_lora_fwd(
            backend,
            z,
            &self.latent_in_proj_proj,
            rows,
            &mut proj_out,
            lora.map(|l| &l.latent_in_proj),
            training,
            rng,
        )?;
        let mut norm_out = vec![0.0f32; rows * d_model];
        let mut inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            &proj_out,
            &self.latent_in_proj_norm.data,
            rows,
            d_model,
            eps,
            &mut norm_out,
            &mut inv_rms,
        )?;
        let alpha = self.latent_in_proj_alpha.data[0];
        let out: Vec<f32> = norm_out.iter().map(|&v| v * alpha).collect();
        Ok((
            out,
            LatentInProjCache {
                z_in: z.to_vec(),
                proj_out,
                norm_out,
                inv_rms,
                lora_proj,
            },
        ))
    }

    fn latent_in_proj_bwd<B: Backend>(
        &mut self,
        backend: &B,
        d_out: &[f32],
        cache: &LatentInProjCache,
        rows: usize,
        accum_base_grad: bool,
        mut lora: Option<&mut LoRAAdapter>,
    ) -> Result<Vec<f32>> {
        let d_model = self.cfg.d_model;
        let alpha = self.latent_in_proj_alpha.data[0];
        if accum_base_grad {
            let mut d_alpha = 0.0f64;
            for (&dy, &nv) in d_out.iter().zip(cache.norm_out.iter()) {
                d_alpha += (dy as f64) * (nv as f64);
            }
            self.latent_in_proj_alpha.grad[0] += d_alpha as f32;
        }
        let d_norm_out: Vec<f32> = d_out.iter().map(|&dy| dy * alpha).collect();

        let mut d_proj_out = vec![0.0f32; rows * d_model];
        let mut dummy_dw = if accum_base_grad {
            Vec::new()
        } else {
            vec![0.0f32; d_model]
        };
        let dw = if accum_base_grad {
            &mut self.latent_in_proj_norm.grad
        } else {
            &mut dummy_dw
        };
        backend.rmsnorm_bwd(
            &d_norm_out,
            &cache.proj_out,
            &self.latent_in_proj_norm.data,
            &cache.inv_rms,
            rows,
            d_model,
            &mut d_proj_out,
            dw,
        )?;

        let mut d_z = vec![0.0f32; rows * d_model];
        let l_proj = lora.as_mut().map(|l| &mut l.latent_in_proj);
        linear_lora_bwd(
            backend,
            &d_proj_out,
            &cache.z_in,
            &mut self.latent_in_proj_proj,
            rows,
            &mut d_z,
            accum_base_grad,
            l_proj,
            cache.lora_proj.as_ref(),
        )?;
        Ok(d_z)
    }

    /// Encode token ids `[B, T]` into unit-hypersphere latents `[B, T, D]`.
    pub fn forward_encode_latents<B: Backend>(
        &self,
        backend: &B,
        input_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        let (out, _) = self.forward_encode_latents_with_cache(
            backend, input_ids, batch_size, seq_len, None, None, false, None,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_encode_latents_with_cache<B: Backend>(
        &self,
        backend: &B,
        input_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        valid_lens: Option<&[usize]>,
        lora: Option<&LoRAAdapter>,
        training: bool,
        mut rng: Option<&mut ChaCha20Rng>,
    ) -> Result<(Vec<f32>, EncodeCache)> {
        let d_model = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let rows = batch_size * seq_len;
        if input_ids.len() != rows {
            return Err(AppError::ShapeMismatch {
                name: "JEPAReasoner::forward_encode_latents.input_ids".to_string(),
                expected: vec![batch_size, seq_len],
                got: vec![input_ids.len()],
            });
        }
        if let Some(l) = lora {
            self.validate_lora(l)?;
        }

        let mut x = vec![0.0f32; rows * d_model];
        backend.embedding_fwd(&self.tok_emb.data, input_ids, d_model, &mut x)?;

        let mut rope_scratch = None;
        let (cos_tab, sin_tab) = get_rope_tables(
            self.rope_max_len,
            &self.rope_cos,
            &self.rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            seq_len,
            &mut rope_scratch,
        );

        let mut block_caches = Vec::with_capacity(self.blocks.len());
        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            let (x_next, bc) = blk.forward_prefill(
                backend,
                &x,
                batch_size,
                seq_len,
                h,
                hd,
                self.cfg.d_ff,
                self.cfg.norm_eps as f32,
                true,
                valid_lens,
                cos_tab,
                sin_tab,
                0,
                None,
                None,
                lora.and_then(|l| l.block_lora(layer_idx)),
                training,
                rng.as_deref_mut(),
            )?;
            x = x_next;
            block_caches.push(bc);
        }

        let (mut z, norm_f) = self.hybrid_norm_fwd(backend, &x, rows)?;
        if let Some(vl) = valid_lens {
            for (bi, &vlen) in vl.iter().enumerate() {
                if vlen < seq_len {
                    z[(bi * seq_len + vlen) * d_model..(bi + 1) * seq_len * d_model].fill(0.0);
                }
            }
        }
        Ok((
            z,
            EncodeCache {
                batch_size,
                seq_len,
                input_ids: input_ids.to_vec(),
                valid_lens: valid_lens.map(<[usize]>::to_vec),
                blocks: block_caches,
                norm_f,
            },
        ))
    }

    pub fn encode_latents_bwd<B: Backend>(
        &mut self,
        backend: &B,
        d_z: &[f32],
        cache: &EncodeCache,
        mut lora: Option<&mut LoRAAdapter>,
    ) -> Result<()> {
        let d_model = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let b = cache.batch_size;
        let t = cache.seq_len;
        let rows = b * t;
        let accum_base = lora.is_none();
        let expected = b * t * d_model;
        if d_z.len() != expected {
            return Err(AppError::ShapeMismatch {
                name: "JEPAReasoner::encode_latents_bwd.d_z".to_string(),
                expected: vec![b, t, d_model],
                got: vec![d_z.len()],
            });
        }

        let mut d_z_masked = d_z.to_vec();
        if let Some(vl) = cache.valid_lens.as_deref() {
            for (bi, &vlen) in vl.iter().enumerate() {
                if vlen < t {
                    d_z_masked[(bi * t + vlen) * d_model..(bi + 1) * t * d_model].fill(0.0);
                }
            }
        }

        let mut d_x =
            self.hybrid_norm_bwd(backend, &d_z_masked, &cache.norm_f, rows, accum_base)?;
        let mut rope_scratch = None;
        let (cos_tab, sin_tab) = get_rope_tables(
            self.rope_max_len,
            &self.rope_cos,
            &self.rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            t,
            &mut rope_scratch,
        );

        for layer_idx in (0..self.blocks.len()).rev() {
            let l_blk = lora.as_mut().and_then(|l| l.block_lora_mut(layer_idx));
            d_x = self.blocks[layer_idx].backward_prefill(
                backend,
                &d_x,
                &cache.blocks[layer_idx],
                b,
                t,
                h,
                hd,
                self.cfg.d_ff,
                true,
                cache.valid_lens.as_deref(),
                cos_tab,
                sin_tab,
                None,
                None,
                accum_base,
                l_blk,
            )?;
        }

        if accum_base {
            for bi in 0..b {
                let vlen = cache.valid_lens.as_deref().map_or(t, |vl| vl[bi]);
                if vlen == 0 {
                    continue;
                }
                let id_start = bi * t;
                let dx_start = id_start * d_model;
                backend.embedding_bwd(
                    &d_x[dx_start..dx_start + vlen * d_model],
                    &cache.input_ids[id_start..id_start + vlen],
                    d_model,
                    &mut self.tok_emb.grad,
                )?;
            }
        }
        Ok(())
    }

    pub fn predict_next_latent<B: Backend>(
        &self,
        backend: &B,
        z: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        let (out, _) = self.predictor_fwd(backend, z, rows, None, false, None)?;
        Ok(out)
    }

    pub fn predict_next_latent_with_cache<B: Backend>(
        &self,
        backend: &B,
        z: &[f32],
        rows: usize,
        lora: Option<&LoRAAdapter>,
        training: bool,
        rng: Option<&mut ChaCha20Rng>,
    ) -> Result<(Vec<f32>, PredictCache)> {
        if let Some(l) = lora {
            self.validate_lora(l)?;
        }
        let (out, inner) = self.predictor_fwd(backend, z, rows, lora, training, rng)?;
        Ok((out, PredictCache { rows, inner }))
    }

    pub fn predict_next_latent_bwd<B: Backend>(
        &mut self,
        backend: &B,
        d_out: &[f32],
        cache: &PredictCache,
        lora: Option<&mut LoRAAdapter>,
    ) -> Result<Vec<f32>> {
        self.predict_next_latent_bwd_with_radial(backend, d_out, cache, lora, None)
    }

    pub fn predict_next_latent_bwd_with_radial<B: Backend>(
        &mut self,
        backend: &B,
        d_out: &[f32],
        cache: &PredictCache,
        lora: Option<&mut LoRAAdapter>,
        d_l2_norm: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let accum_base = lora.is_none();
        self.predictor_bwd(
            backend,
            d_out,
            &cache.inner,
            cache.rows,
            accum_base,
            lora,
            d_l2_norm,
        )
    }

    fn validate_lora(&self, lora: &LoRAAdapter) -> Result<()> {
        if lora.n_layers != self.cfg.n_layers
            || lora.d_model != self.cfg.d_model
            || lora.d_ff != self.cfg.d_ff
        {
            return Err(AppError::ShapeMismatch {
                name: "LoRAAdapter".to_string(),
                expected: vec![self.cfg.n_layers, self.cfg.d_model, self.cfg.d_ff],
                got: vec![lora.n_layers, lora.d_model, lora.d_ff],
            });
        }
        Ok(())
    }

    /// Batched varlen prefill + static-KV-cache autoregressive rollout (with saved cache for BPTT).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_rollout_fwd_cached<B: Backend>(
        &self,
        backend: &B,
        prefix_ids: &[u32],
        batch_size: usize,
        t_max: usize,
        valid_lens: &[usize],
        t0s: &[usize],
        rollout_ks: &[usize],
        return_mid: bool,
        lora: Option<&LoRAAdapter>,
        training: bool,
        rng: Option<&mut ChaCha20Rng>,
    ) -> Result<(RolloutOutput, RolloutCache)> {
        self.prefill_and_rollout_fwd_cached_step(
            backend,
            prefix_ids,
            batch_size,
            t_max,
            valid_lens,
            t0s,
            rollout_ks,
            return_mid,
            lora,
            training,
            rng,
            false,
        )
    }

    /// Batched varlen prefill + static-KV-cache rollout with optional `step_boundary_emb` injection.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_rollout_fwd_cached_step<B: Backend>(
        &self,
        backend: &B,
        prefix_ids: &[u32],
        batch_size: usize,
        t_max: usize,
        valid_lens: &[usize],
        t0s: &[usize],
        rollout_ks: &[usize],
        return_mid: bool,
        lora: Option<&LoRAAdapter>,
        training: bool,
        mut rng: Option<&mut ChaCha20Rng>,
        use_step_boundary_emb: bool,
    ) -> Result<(RolloutOutput, RolloutCache)> {
        let d_model = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let n_layers = self.blocks.len();

        if prefix_ids.len() != batch_size * t_max {
            return Err(AppError::ShapeMismatch {
                name: "prefill_and_rollout.prefix_ids".to_string(),
                expected: vec![batch_size, t_max],
                got: vec![prefix_ids.len()],
            });
        }
        if valid_lens.len() != batch_size
            || t0s.len() != batch_size
            || rollout_ks.len() != batch_size
        {
            return Err(AppError::InvalidInput(
                "valid_lens, t0s, and rollout_ks must each have length batch_size".to_string(),
            ));
        }
        if t_max == 0 {
            return Err(AppError::InvalidInput(
                "prefill_and_rollout requires t_max >= 1".to_string(),
            ));
        }
        if let Some(l) = lora {
            self.validate_lora(l)?;
        }

        let mut max_steps = 0usize;
        let mut cache_cap = t_max;
        for bi in 0..batch_size {
            if t0s[bi] == 0 || t0s[bi] > valid_lens[bi] || valid_lens[bi] > t_max {
                return Err(AppError::InvalidInput(format!(
                    "row {bi}: must satisfy 1 <= t0 ({}) <= valid_len ({}) <= t_max ({t_max})",
                    t0s[bi], valid_lens[bi]
                )));
            }
            max_steps = max_steps.max(rollout_ks[bi]);
            cache_cap = cache_cap.max(t0s[bi] + rollout_ks[bi]);
        }
        if use_step_boundary_emb {
            let sh = self.step_heads.as_ref().ok_or_else(|| {
                AppError::InvalidInput(
                    "use_step_boundary_emb=true requires step_heads (model.step_max_k > 0)"
                        .to_string(),
                )
            })?;
            let cap = sh.step_boundary_emb.shape[0];
            if max_steps > cap {
                return Err(AppError::InvalidInput(format!(
                    "rollout max_steps ({max_steps}) exceeds step_boundary_emb capacity ({cap})"
                )));
            }
        }

        let mut rope_scratch = None;
        let (cos_tab, sin_tab) = get_rope_tables(
            self.rope_max_len,
            &self.rope_cos,
            &self.rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            cache_cap,
            &mut rope_scratch,
        );

        let prefix_rows = batch_size * t_max;
        // Zero out any tokens past t0s[bi] by looking up safely (pad tokens >= t0s are masked).
        let mut safe_ids = prefix_ids.to_vec();
        for bi in 0..batch_size {
            for ti in t0s[bi]..t_max {
                safe_ids[bi * t_max + ti] = 0;
            }
        }
        let mut x = vec![0.0f32; prefix_rows * d_model];
        backend.embedding_fwd(&self.tok_emb.data, &safe_ids, d_model, &mut x)?;
        for bi in 0..batch_size {
            if t0s[bi] < t_max {
                x[(bi * t_max + t0s[bi]) * d_model..(bi + 1) * t_max * d_model].fill(0.0);
            }
        }

        let cache_elems = batch_size * h * cache_cap * hd;
        let mut k_caches = vec![vec![0.0f32; cache_elems]; n_layers];
        let mut v_caches = vec![vec![0.0f32; cache_elems]; n_layers];
        let mut prefix_blocks = Vec::with_capacity(n_layers);

        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            let (x_next, bc) = blk.forward_prefill(
                backend,
                &x,
                batch_size,
                t_max,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                true,
                Some(t0s),
                cos_tab,
                sin_tab,
                cache_cap,
                Some(&mut k_caches[layer_idx]),
                Some(&mut v_caches[layer_idx]),
                lora.and_then(|l| l.block_lora(layer_idx)),
                training,
                rng.as_deref_mut(),
            )?;
            x = x_next;
            prefix_blocks.push(bc);
        }

        let (mut z_enc_prefix, prefix_norm_f) = self.hybrid_norm_fwd(backend, &x, prefix_rows)?;
        let (mut p_prefix, prefix_predictor) = self.predictor_fwd(
            backend,
            &z_enc_prefix,
            prefix_rows,
            lora,
            training,
            rng.as_deref_mut(),
        )?;
        for (bi, &t0) in t0s.iter().enumerate().take(batch_size) {
            if t0 < t_max {
                let start = (bi * t_max + t0) * d_model;
                let end = (bi + 1) * t_max * d_model;
                z_enc_prefix[start..end].fill(0.0);
                p_prefix[start..end].fill(0.0);
            }
        }

        let mut z_enc_rollout = vec![0.0f32; batch_size * max_steps * d_model];
        let mut p_rollout = vec![0.0f32; batch_size * max_steps * d_model];
        let mut z_mid_rollout = if return_mid {
            Some(vec![0.0f32; batch_size * max_steps * d_model])
        } else {
            None
        };
        let mut steps_cache = Vec::with_capacity(max_steps);
        let mid_idx = self.mid_idx();

        let mut z_cur = vec![0.0f32; batch_size * d_model];
        for (bi, &t0) in t0s.iter().enumerate().take(batch_size) {
            let last_off = (bi * t_max + (t0 - 1)) * d_model;
            let dst_off = bi * d_model;
            z_cur[dst_off..dst_off + d_model]
                .copy_from_slice(&p_prefix[last_off..last_off + d_model]);
        }

        for s in 0..max_steps {
            let active: Vec<bool> = (0..batch_size).map(|bi| s < rollout_ks[bi]).collect();
            let pos_offsets: Vec<usize> = (0..batch_size)
                .map(|bi| if active[bi] { t0s[bi] + s } else { 0 })
                .collect();
            for bi in 0..batch_size {
                if !active[bi] {
                    z_cur[bi * d_model..(bi + 1) * d_model].fill(0.0);
                }
            }

            let z_in = if use_step_boundary_emb {
                let sh = self.step_heads.as_ref().expect("step_heads validated above");
                let emb_row = &sh.step_boundary_emb.data[s * d_model..(s + 1) * d_model];
                let mut tmp = z_cur.clone();
                for bi in 0..batch_size {
                    if active[bi] {
                        add_inplace(&mut tmp[bi * d_model..(bi + 1) * d_model], emb_row);
                    }
                }
                tmp
            } else {
                z_cur.clone()
            };

            let (mut h_step, in_proj_cache) = self.latent_in_proj_fwd(
                backend,
                &z_in,
                batch_size,
                lora,
                training,
                rng.as_deref_mut(),
            )?;
            for bi in 0..batch_size {
                if !active[bi] {
                    h_step[bi * d_model..(bi + 1) * d_model].fill(0.0);
                }
            }

            let mut step_blocks = Vec::with_capacity(n_layers);
            let mut h_mid_step: Option<Vec<f32>> = None;

            for (layer_idx, blk) in self.blocks.iter().enumerate() {
                let x_in = h_step.clone();
                let mut attn_norm_out = vec![0.0f32; batch_size * d_model];
                let mut attn_inv_rms = vec![0.0f32; batch_size];
                backend.rmsnorm_fwd(
                    &x_in,
                    &blk.attn_norm.data,
                    batch_size,
                    d_model,
                    eps,
                    &mut attn_norm_out,
                    &mut attn_inv_rms,
                )?;

                let l_blk = lora.and_then(|l| l.block_lora(layer_idx));
                let (lq, lk, lv, lo) = match l_blk {
                    Some((q, k, v, o)) => (Some(q), Some(k), Some(v), Some(o)),
                    None => (None, None, None, None),
                };

                let mut q_step_rot = vec![0.0f32; batch_size * d_model];
                let mut k_step_rot = vec![0.0f32; batch_size * d_model];
                let mut v_step = vec![0.0f32; batch_size * d_model];
                let lora_q = linear_lora_fwd(
                    backend,
                    &attn_norm_out,
                    &blk.q_proj,
                    batch_size,
                    &mut q_step_rot,
                    lq,
                    training,
                    rng.as_deref_mut(),
                )?;
                let lora_k = linear_lora_fwd(
                    backend,
                    &attn_norm_out,
                    &blk.k_proj,
                    batch_size,
                    &mut k_step_rot,
                    lk,
                    training,
                    rng.as_deref_mut(),
                )?;
                let lora_v = linear_lora_fwd(
                    backend,
                    &attn_norm_out,
                    &blk.v_proj,
                    batch_size,
                    &mut v_step,
                    lv,
                    training,
                    rng.as_deref_mut(),
                )?;

                // For t = 1, [B, 1, H * hd] has identical memory layout to [B, H, 1, hd].
                backend.rope_inplace_fwd(
                    &mut q_step_rot,
                    cos_tab,
                    sin_tab,
                    &pos_offsets,
                    batch_size,
                    1,
                    h,
                    hd,
                )?;
                backend.rope_inplace_fwd(
                    &mut k_step_rot,
                    cos_tab,
                    sin_tab,
                    &pos_offsets,
                    batch_size,
                    1,
                    h,
                    hd,
                )?;

                // Append active rows' K/V into static cache at slot pos = t0s[bi] + s.
                for bi in 0..batch_size {
                    if !active[bi] {
                        continue;
                    }
                    let pos = pos_offsets[bi];
                    for hi in 0..h {
                        let bh = bi * h + hi;
                        let src = bh * hd;
                        let dst = (bh * cache_cap + pos) * hd;
                        k_caches[layer_idx][dst..dst + hd]
                            .copy_from_slice(&k_step_rot[src..src + hd]);
                        v_caches[layer_idx][dst..dst + hd].copy_from_slice(&v_step[src..src + hd]);
                    }
                }

                let mut attn_out_step = vec![0.0f32; batch_size * d_model];
                let mut attn_lse_step = vec![0.0f32; batch_size * h];
                backend.attn_step_fwd(
                    &q_step_rot,
                    &k_caches[layer_idx],
                    &v_caches[layer_idx],
                    batch_size,
                    cache_cap,
                    h,
                    hd,
                    &pos_offsets,
                    &mut attn_out_step,
                    &mut attn_lse_step,
                )?;

                let mut o_proj_out = vec![0.0f32; batch_size * d_model];
                let lora_o = linear_lora_fwd(
                    backend,
                    &attn_out_step,
                    &blk.o_proj,
                    batch_size,
                    &mut o_proj_out,
                    lo,
                    training,
                    rng.as_deref_mut(),
                )?;

                let mut x_mid = x_in.clone();
                add_inplace(&mut x_mid, &o_proj_out);

                let mut mlp_norm_out = vec![0.0f32; batch_size * d_model];
                let mut mlp_inv_rms = vec![0.0f32; batch_size];
                backend.rmsnorm_fwd(
                    &x_mid,
                    &blk.mlp_norm.data,
                    batch_size,
                    d_model,
                    eps,
                    &mut mlp_norm_out,
                    &mut mlp_inv_rms,
                )?;

                let mut gate = vec![0.0f32; batch_size * self.cfg.d_ff];
                let mut up = vec![0.0f32; batch_size * self.cfg.d_ff];
                crate::model::linear_fwd(
                    backend,
                    &mlp_norm_out,
                    &blk.gate_proj,
                    batch_size,
                    &mut gate,
                )?;
                crate::model::linear_fwd(
                    backend,
                    &mlp_norm_out,
                    &blk.up_proj,
                    batch_size,
                    &mut up,
                )?;
                let mut swiglu_out = vec![0.0f32; batch_size * self.cfg.d_ff];
                backend.swiglu_fwd(&gate, &up, &mut swiglu_out)?;
                let mut mlp_out = vec![0.0f32; batch_size * d_model];
                crate::model::linear_fwd(
                    backend,
                    &swiglu_out,
                    &blk.down_proj,
                    batch_size,
                    &mut mlp_out,
                )?;

                h_step = x_mid.clone();
                add_inplace(&mut h_step, &mlp_out);
                for bi in 0..batch_size {
                    if !active[bi] {
                        h_step[bi * d_model..(bi + 1) * d_model].fill(0.0);
                    }
                }
                if return_mid && layer_idx == mid_idx {
                    h_mid_step = Some(h_step.clone());
                }

                step_blocks.push(StepBlockCache {
                    x_in,
                    attn_norm_out,
                    attn_inv_rms,
                    q_step_rot,
                    attn_out_step,
                    attn_lse_step,
                    x_mid,
                    mlp_norm_out,
                    mlp_inv_rms,
                    gate,
                    up,
                    swiglu_out,
                    lora_q,
                    lora_k,
                    lora_v,
                    lora_o,
                });
            }

            let mut z_mid_norm = None;
            if return_mid {
                let hm = h_mid_step.as_ref().ok_or_else(|| {
                    AppError::InvalidInput("missing h_mid_step for return_mid".to_string())
                })?;
                let mut zm = vec![0.0f32; batch_size * d_model];
                let mut zm_norm = vec![0.0f32; batch_size];
                backend.l2_norm_fwd(hm, batch_size, d_model, eps, &mut zm, &mut zm_norm)?;
                if let Some(ref mut out_mid) = z_mid_rollout {
                    for bi in 0..batch_size {
                        if active[bi] {
                            let dst = (bi * max_steps + s) * d_model;
                            out_mid[dst..dst + d_model]
                                .copy_from_slice(&zm[bi * d_model..(bi + 1) * d_model]);
                        }
                    }
                }
                z_mid_norm = Some(zm_norm);
            }

            let (z_enc_step, norm_f_cache) = self.hybrid_norm_fwd(backend, &h_step, batch_size)?;
            let (p_step, pred_cache) = self.predictor_fwd(
                backend,
                &z_enc_step,
                batch_size,
                lora,
                training,
                rng.as_deref_mut(),
            )?;

            for bi in 0..batch_size {
                if active[bi] {
                    let dst = (bi * max_steps + s) * d_model;
                    let src = bi * d_model;
                    z_enc_rollout[dst..dst + d_model]
                        .copy_from_slice(&z_enc_step[src..src + d_model]);
                    p_rollout[dst..dst + d_model].copy_from_slice(&p_step[src..src + d_model]);
                    z_cur[src..src + d_model].copy_from_slice(&p_step[src..src + d_model]);
                } else {
                    z_cur[bi * d_model..(bi + 1) * d_model].fill(0.0);
                }
            }

            steps_cache.push(RolloutStepCache {
                active,
                pos_offsets,
                in_proj: in_proj_cache,
                blocks: step_blocks,
                h_mid: h_mid_step,
                z_mid_norm,
                norm_f: norm_f_cache,
                predictor: pred_cache,
            });
        }

        Ok((
            RolloutOutput {
                z_enc_prefix,
                p_prefix,
                z_enc_rollout,
                p_rollout,
                z_mid_rollout,
                batch_size,
                t_max,
                max_steps,
            },
            RolloutCache {
                batch_size,
                t_max,
                max_steps,
                cache_cap,
                return_mid,
                used_step_boundary_emb: use_step_boundary_emb,
                mid_idx,
                t0s: t0s.to_vec(),
                rollout_ks: rollout_ks.to_vec(),
                prefix_ids: safe_ids,
                prefix_blocks,
                prefix_norm_f,
                prefix_predictor,
                k_caches,
                v_caches,
                steps: steps_cache,
            },
        ))
    }

    /// Backpropagate through rollout (static KV cache) and prefill (prefix slice `[0..t0s[b]]`).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_rollout_bwd<B: Backend>(
        &mut self,
        backend: &B,
        cache: &RolloutCache,
        d_z_enc_prefix_ext: Option<&[f32]>,
        d_p_prefix_ext: Option<&[f32]>,
        d_z_enc_rollout_ext: Option<&[f32]>,
        d_p_rollout_ext: Option<&[f32]>,
        d_z_mid_rollout_ext: Option<&[f32]>,
        lora: Option<&mut LoRAAdapter>,
    ) -> Result<()> {
        self.prefill_and_rollout_bwd_with_radial(
            backend,
            cache,
            d_z_enc_prefix_ext,
            d_p_prefix_ext,
            d_z_enc_rollout_ext,
            d_p_rollout_ext,
            d_z_mid_rollout_ext,
            lora,
            None,
            None,
        )
    }

    /// Backpropagate through rollout and prefill with optional pre-L2 predictor radial gradients.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_rollout_bwd_with_radial<B: Backend>(
        &mut self,
        backend: &B,
        cache: &RolloutCache,
        d_z_enc_prefix_ext: Option<&[f32]>,
        d_p_prefix_ext: Option<&[f32]>,
        d_z_enc_rollout_ext: Option<&[f32]>,
        d_p_rollout_ext: Option<&[f32]>,
        d_z_mid_rollout_ext: Option<&[f32]>,
        mut lora: Option<&mut LoRAAdapter>,
        d_prefix_l2_norm: Option<&[f32]>,
        d_rollout_l2_norm: Option<&[f32]>,
    ) -> Result<()> {
        let d_model = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let d_ff = self.cfg.d_ff;
        let eps = self.cfg.norm_eps as f32;
        let b = cache.batch_size;
        let t_max = cache.t_max;
        let max_steps = cache.max_steps;
        let cache_cap = cache.cache_cap;
        let n_layers = self.blocks.len();
        let accum_base = lora.is_none();

        if let Some(ref l) = lora {
            self.validate_lora(l)?;
        }

        let check_ext = |name: &str, ext: Option<&[f32]>, steps: usize| -> Result<()> {
            if let Some(s) = ext {
                let expected = b * steps * d_model;
                if s.len() != expected {
                    return Err(AppError::ShapeMismatch {
                        name: name.to_string(),
                        expected: vec![b, steps, d_model],
                        got: vec![s.len()],
                    });
                }
            }
            Ok(())
        };
        if d_z_mid_rollout_ext.is_some() && !cache.return_mid {
            return Err(AppError::InvalidInput(
                "prefill_and_rollout_bwd: d_z_mid_rollout_ext provided when cache.return_mid is false"
                    .to_string(),
            ));
        }
        check_ext(
            "JEPAReasoner::prefill_and_rollout_bwd.d_z_enc_prefix_ext",
            d_z_enc_prefix_ext,
            t_max,
        )?;
        check_ext(
            "JEPAReasoner::prefill_and_rollout_bwd.d_p_prefix_ext",
            d_p_prefix_ext,
            t_max,
        )?;
        check_ext(
            "JEPAReasoner::prefill_and_rollout_bwd.d_z_enc_rollout_ext",
            d_z_enc_rollout_ext,
            max_steps,
        )?;
        check_ext(
            "JEPAReasoner::prefill_and_rollout_bwd.d_p_rollout_ext",
            d_p_rollout_ext,
            max_steps,
        )?;
        check_ext(
            "JEPAReasoner::prefill_and_rollout_bwd.d_z_mid_rollout_ext",
            d_z_mid_rollout_ext,
            max_steps,
        )?;
        if let Some(s) = d_prefix_l2_norm {
            if s.len() != b * t_max {
                return Err(AppError::ShapeMismatch {
                    name: "JEPAReasoner::prefill_and_rollout_bwd.d_prefix_l2_norm".to_string(),
                    expected: vec![b, t_max],
                    got: vec![s.len()],
                });
            }
        }
        if let Some(s) = d_rollout_l2_norm {
            if s.len() != b * max_steps {
                return Err(AppError::ShapeMismatch {
                    name: "JEPAReasoner::prefill_and_rollout_bwd.d_rollout_l2_norm".to_string(),
                    expected: vec![b, max_steps],
                    got: vec![s.len()],
                });
            }
        }

        let (cos_tab, sin_tab) = if cache_cap <= self.rope_max_len {
            (self.rope_cos.clone(), self.rope_sin.clone())
        } else {
            build_rope_tables(cache_cap, hd, self.cfg.rope_theta as f32)
        };
        let cos_tab = cos_tab.as_slice();
        let sin_tab = sin_tab.as_slice();

        let cache_elems = b * h * cache_cap * hd;
        let mut d_k_caches = vec![vec![0.0f32; cache_elems]; n_layers];
        let mut d_v_caches = vec![vec![0.0f32; cache_elems]; n_layers];

        // 1. Reverse rollout BPTT (max_steps - 1 down to 0)
        let mut d_z_cur_next = vec![0.0f32; b * d_model];
        for s in (0..max_steps).rev() {
            let sc = &cache.steps[s];
            let mut d_p_step = d_z_cur_next;
            if let Some(ext) = d_p_rollout_ext {
                for bi in 0..b {
                    if sc.active[bi] {
                        let src = (bi * max_steps + s) * d_model;
                        add_inplace(
                            &mut d_p_step[bi * d_model..(bi + 1) * d_model],
                            &ext[src..src + d_model],
                        );
                    } else {
                        d_p_step[bi * d_model..(bi + 1) * d_model].fill(0.0);
                    }
                }
            } else {
                for bi in 0..b {
                    if !sc.active[bi] {
                        d_p_step[bi * d_model..(bi + 1) * d_model].fill(0.0);
                    }
                }
            }

            let step_d_rho = d_rollout_l2_norm.map(|ext| {
                let mut v = vec![0.0f32; b];
                for bi in 0..b {
                    if sc.active[bi] {
                        v[bi] = ext[bi * max_steps + s];
                    }
                }
                v
            });
            let mut d_z_enc_step = self.predictor_bwd(
                backend,
                &d_p_step,
                &sc.predictor,
                b,
                accum_base,
                lora.as_deref_mut(),
                step_d_rho.as_deref(),
            )?;
            if let Some(ext) = d_z_enc_rollout_ext {
                for bi in 0..b {
                    if sc.active[bi] {
                        let src = (bi * max_steps + s) * d_model;
                        add_inplace(
                            &mut d_z_enc_step[bi * d_model..(bi + 1) * d_model],
                            &ext[src..src + d_model],
                        );
                    }
                }
            }
            for bi in 0..b {
                if !sc.active[bi] {
                    d_z_enc_step[bi * d_model..(bi + 1) * d_model].fill(0.0);
                }
            }

            let mut d_h =
                self.hybrid_norm_bwd(backend, &d_z_enc_step, &sc.norm_f, b, accum_base)?;
            for bi in 0..b {
                if !sc.active[bi] {
                    d_h[bi * d_model..(bi + 1) * d_model].fill(0.0);
                }
            }

            for layer_idx in (0..n_layers).rev() {
                if cache.return_mid && layer_idx == cache.mid_idx {
                    if let (Some(ext_mid), Some(hm), Some(zm_norm)) = (
                        d_z_mid_rollout_ext,
                        sc.h_mid.as_deref(),
                        sc.z_mid_norm.as_deref(),
                    ) {
                        let mut d_zm = vec![0.0f32; b * d_model];
                        for bi in 0..b {
                            if sc.active[bi] {
                                let src = (bi * max_steps + s) * d_model;
                                d_zm[bi * d_model..(bi + 1) * d_model]
                                    .copy_from_slice(&ext_mid[src..src + d_model]);
                            }
                        }
                        let mut d_h_mid = vec![0.0f32; b * d_model];
                        backend.l2_norm_bwd(&d_zm, hm, zm_norm, b, d_model, eps, &mut d_h_mid)?;
                        for bi in 0..b {
                            if sc.active[bi] {
                                add_inplace(
                                    &mut d_h[bi * d_model..(bi + 1) * d_model],
                                    &d_h_mid[bi * d_model..(bi + 1) * d_model],
                                );
                            }
                        }
                    }
                }

                let bc = &sc.blocks[layer_idx];
                let blk = &mut self.blocks[layer_idx];

                // MLP backward
                let mut d_swiglu = vec![0.0f32; b * d_ff];
                crate::model::linear_bwd(
                    backend,
                    &d_h,
                    &bc.swiglu_out,
                    &mut blk.down_proj,
                    b,
                    &mut d_swiglu,
                    accum_base,
                )?;
                let mut d_gate = vec![0.0f32; b * d_ff];
                let mut d_up = vec![0.0f32; b * d_ff];
                backend.swiglu_bwd(&d_swiglu, &bc.gate, &bc.up, &mut d_gate, &mut d_up)?;

                let mut d_mlp_norm_g = vec![0.0f32; b * d_model];
                let mut d_mlp_norm_u = vec![0.0f32; b * d_model];
                crate::model::linear_bwd(
                    backend,
                    &d_gate,
                    &bc.mlp_norm_out,
                    &mut blk.gate_proj,
                    b,
                    &mut d_mlp_norm_g,
                    accum_base,
                )?;
                crate::model::linear_bwd(
                    backend,
                    &d_up,
                    &bc.mlp_norm_out,
                    &mut blk.up_proj,
                    b,
                    &mut d_mlp_norm_u,
                    accum_base,
                )?;
                add_inplace(&mut d_mlp_norm_g, &d_mlp_norm_u);

                let mut d_x_mid = vec![0.0f32; b * d_model];
                let mut dummy_dw_mlp = if accum_base {
                    Vec::new()
                } else {
                    vec![0.0f32; d_model]
                };
                let dw_mlp = if accum_base {
                    &mut blk.mlp_norm.grad
                } else {
                    &mut dummy_dw_mlp
                };
                backend.rmsnorm_bwd(
                    &d_mlp_norm_g,
                    &bc.x_mid,
                    &blk.mlp_norm.data,
                    &bc.mlp_inv_rms,
                    b,
                    d_model,
                    &mut d_x_mid,
                    dw_mlp,
                )?;
                add_inplace(&mut d_x_mid, &d_h);

                // Attention o_proj backward
                let mut l_blk = lora.as_mut().and_then(|l| l.block_lora_mut(layer_idx));
                let mut d_attn_out_step = vec![0.0f32; b * d_model];
                let lo = l_blk.as_mut().map(|t| &mut *t.3);
                linear_lora_bwd(
                    backend,
                    &d_x_mid,
                    &bc.attn_out_step,
                    &mut blk.o_proj,
                    b,
                    &mut d_attn_out_step,
                    accum_base,
                    lo,
                    bc.lora_o.as_ref(),
                )?;
                for bi in 0..b {
                    if !sc.active[bi] {
                        d_attn_out_step[bi * d_model..(bi + 1) * d_model].fill(0.0);
                    }
                }

                // Single-step KV-cache attention backward (accumulates into d_k_caches/d_v_caches)
                let mut d_q_step = vec![0.0f32; b * d_model];
                backend.attn_step_bwd(
                    &d_attn_out_step,
                    &bc.q_step_rot,
                    &cache.k_caches[layer_idx],
                    &cache.v_caches[layer_idx],
                    &bc.attn_out_step,
                    &bc.attn_lse_step,
                    b,
                    cache_cap,
                    h,
                    hd,
                    &sc.pos_offsets,
                    &mut d_q_step,
                    &mut d_k_caches[layer_idx],
                    &mut d_v_caches[layer_idx],
                )?;

                // Extract this step's K/V grads from slot pos = t0s[bi] + s.
                let mut d_k_step = vec![0.0f32; b * d_model];
                let mut d_v_step = vec![0.0f32; b * d_model];
                for bi in 0..b {
                    if !sc.active[bi] {
                        d_q_step[bi * d_model..(bi + 1) * d_model].fill(0.0);
                        continue;
                    }
                    let pos = sc.pos_offsets[bi];
                    for hi in 0..h {
                        let bh = bi * h + hi;
                        let dst = bh * hd;
                        let src = (bh * cache_cap + pos) * hd;
                        d_k_step[dst..dst + hd]
                            .copy_from_slice(&d_k_caches[layer_idx][src..src + hd]);
                        d_v_step[dst..dst + hd]
                            .copy_from_slice(&d_v_caches[layer_idx][src..src + hd]);
                    }
                }

                backend.rope_inplace_bwd(
                    &mut d_q_step,
                    cos_tab,
                    sin_tab,
                    &sc.pos_offsets,
                    b,
                    1,
                    h,
                    hd,
                )?;
                backend.rope_inplace_bwd(
                    &mut d_k_step,
                    cos_tab,
                    sin_tab,
                    &sc.pos_offsets,
                    b,
                    1,
                    h,
                    hd,
                )?;

                let (lq, lk, lv) = match l_blk.as_mut() {
                    Some((q, k, v, _)) => (Some(&mut **q), Some(&mut **k), Some(&mut **v)),
                    None => (None, None, None),
                };
                let mut d_an_q = vec![0.0f32; b * d_model];
                let mut d_an_k = vec![0.0f32; b * d_model];
                let mut d_an_v = vec![0.0f32; b * d_model];
                linear_lora_bwd(
                    backend,
                    &d_q_step,
                    &bc.attn_norm_out,
                    &mut blk.q_proj,
                    b,
                    &mut d_an_q,
                    accum_base,
                    lq,
                    bc.lora_q.as_ref(),
                )?;
                linear_lora_bwd(
                    backend,
                    &d_k_step,
                    &bc.attn_norm_out,
                    &mut blk.k_proj,
                    b,
                    &mut d_an_k,
                    accum_base,
                    lk,
                    bc.lora_k.as_ref(),
                )?;
                linear_lora_bwd(
                    backend,
                    &d_v_step,
                    &bc.attn_norm_out,
                    &mut blk.v_proj,
                    b,
                    &mut d_an_v,
                    accum_base,
                    lv,
                    bc.lora_v.as_ref(),
                )?;
                add_inplace(&mut d_an_q, &d_an_k);
                add_inplace(&mut d_an_q, &d_an_v);

                let mut d_x_in = vec![0.0f32; b * d_model];
                let mut dummy_dw_attn = if accum_base {
                    Vec::new()
                } else {
                    vec![0.0f32; d_model]
                };
                let dw_attn = if accum_base {
                    &mut blk.attn_norm.grad
                } else {
                    &mut dummy_dw_attn
                };
                backend.rmsnorm_bwd(
                    &d_an_q,
                    &bc.x_in,
                    &blk.attn_norm.data,
                    &bc.attn_inv_rms,
                    b,
                    d_model,
                    &mut d_x_in,
                    dw_attn,
                )?;
                add_inplace(&mut d_x_in, &d_x_mid);
                for bi in 0..b {
                    if !sc.active[bi] {
                        d_x_in[bi * d_model..(bi + 1) * d_model].fill(0.0);
                    }
                }
                d_h = d_x_in;
            }

            d_z_cur_next = self.latent_in_proj_bwd(
                backend,
                &d_h,
                &sc.in_proj,
                b,
                accum_base,
                lora.as_deref_mut(),
            )?;
            for bi in 0..b {
                if !sc.active[bi] {
                    d_z_cur_next[bi * d_model..(bi + 1) * d_model].fill(0.0);
                }
            }
            if cache.used_step_boundary_emb && accum_base {
                if let Some(ref mut sh) = self.step_heads {
                    let emb_grad = &mut sh.step_boundary_emb.grad[s * d_model..(s + 1) * d_model];
                    for bi in 0..b {
                        if sc.active[bi] {
                            add_inplace(emb_grad, &d_z_cur_next[bi * d_model..(bi + 1) * d_model]);
                        }
                    }
                }
            }
        }

        // 2. Prefill backward (combining KV-cache [0..t0s[b]] prefix slices only!)
        let prefix_rows = b * t_max;
        let mut d_p_prefix =
            d_p_prefix_ext.map_or_else(|| vec![0.0f32; prefix_rows * d_model], <[f32]>::to_vec);
        for bi in 0..b {
            if cache.t0s[bi] < t_max {
                d_p_prefix[(bi * t_max + cache.t0s[bi]) * d_model..(bi + 1) * t_max * d_model]
                    .fill(0.0);
            }
            if cache.rollout_ks[bi] > 0 {
                let last_off = (bi * t_max + (cache.t0s[bi] - 1)) * d_model;
                add_inplace(
                    &mut d_p_prefix[last_off..last_off + d_model],
                    &d_z_cur_next[bi * d_model..(bi + 1) * d_model],
                );
            }
        }

        let masked_prefix_l2 = d_prefix_l2_norm.map(|ext| {
            let mut v = ext.to_vec();
            for bi in 0..b {
                if cache.t0s[bi] < t_max {
                    v[bi * t_max + cache.t0s[bi]..(bi + 1) * t_max].fill(0.0);
                }
            }
            v
        });
        let mut d_z_enc_prefix = self.predictor_bwd(
            backend,
            &d_p_prefix,
            &cache.prefix_predictor,
            prefix_rows,
            accum_base,
            lora.as_deref_mut(),
            masked_prefix_l2.as_deref(),
        )?;
        if let Some(ext) = d_z_enc_prefix_ext {
            add_inplace(&mut d_z_enc_prefix, ext);
        }
        for bi in 0..b {
            if cache.t0s[bi] < t_max {
                d_z_enc_prefix[(bi * t_max + cache.t0s[bi]) * d_model..(bi + 1) * t_max * d_model]
                    .fill(0.0);
            }
        }

        let mut d_x = self.hybrid_norm_bwd(
            backend,
            &d_z_enc_prefix,
            &cache.prefix_norm_f,
            prefix_rows,
            accum_base,
        )?;
        for bi in 0..b {
            if cache.t0s[bi] < t_max {
                d_x[(bi * t_max + cache.t0s[bi]) * d_model..(bi + 1) * t_max * d_model].fill(0.0);
            }
        }

        let prefill_bhsd_len = b * h * t_max * hd;
        let mut d_k_prefill = vec![0.0f32; prefill_bhsd_len];
        let mut d_v_prefill = vec![0.0f32; prefill_bhsd_len];
        for layer_idx in (0..n_layers).rev() {
            // Strictly copy only [0..t0s[bi]] so rollout slots >= t0s[bi] never leak into prefill!
            d_k_prefill.fill(0.0);
            d_v_prefill.fill(0.0);
            for bi in 0..b {
                let valid_elems = cache.t0s[bi] * hd;
                for hi in 0..h {
                    let bh = bi * h + hi;
                    let src = bh * cache_cap * hd;
                    let dst = bh * t_max * hd;
                    d_k_prefill[dst..dst + valid_elems]
                        .copy_from_slice(&d_k_caches[layer_idx][src..src + valid_elems]);
                    d_v_prefill[dst..dst + valid_elems]
                        .copy_from_slice(&d_v_caches[layer_idx][src..src + valid_elems]);
                }
            }

            let l_blk = lora.as_mut().and_then(|l| l.block_lora_mut(layer_idx));
            d_x = self.blocks[layer_idx].backward_prefill(
                backend,
                &d_x,
                &cache.prefix_blocks[layer_idx],
                b,
                t_max,
                h,
                hd,
                d_ff,
                true,
                Some(&cache.t0s),
                cos_tab,
                sin_tab,
                Some(&d_k_prefill),
                Some(&d_v_prefill),
                accum_base,
                l_blk,
            )?;
        }

        if accum_base {
            for bi in 0..b {
                let t0 = cache.t0s[bi];
                let id_start = bi * t_max;
                let dx_start = id_start * d_model;
                backend.embedding_bwd(
                    &d_x[dx_start..dx_start + t0 * d_model],
                    &cache.prefix_ids[id_start..id_start + t0],
                    d_model,
                    &mut self.tok_emb.grad,
                )?;
            }
        }
        Ok(())
    }

    /// Convenience helper combining `prefill_and_rollout_fwd_cached` and `prefill_and_rollout_bwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_rollout_with_bwd<B: Backend>(
        &mut self,
        backend: &B,
        prefix_ids: &[u32],
        batch_size: usize,
        t_max: usize,
        valid_lens: &[usize],
        t0s: &[usize],
        rollout_ks: &[usize],
        return_mid: bool,
        lora: Option<&mut LoRAAdapter>,
        training: bool,
        rng: Option<&mut ChaCha20Rng>,
        d_z_enc_prefix: Option<&[f32]>,
        d_p_prefix: Option<&[f32]>,
        d_z_enc_rollout: Option<&[f32]>,
        d_p_rollout: Option<&[f32]>,
        d_z_mid_rollout: Option<&[f32]>,
    ) -> Result<RolloutOutput> {
        let (out, cache) = self.prefill_and_rollout_fwd_cached(
            backend,
            prefix_ids,
            batch_size,
            t_max,
            valid_lens,
            t0s,
            rollout_ks,
            return_mid,
            lora.as_deref(),
            training,
            rng,
        )?;
        self.prefill_and_rollout_bwd(
            backend,
            &cache,
            d_z_enc_prefix,
            d_p_prefix,
            d_z_enc_rollout,
            d_p_rollout,
            d_z_mid_rollout,
            lora,
        )?;
        Ok(out)
    }
}
