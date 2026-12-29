use std::collections::{BTreeMap, BTreeSet};

use crate::config::ModelConfig;
use crate::error::{AppError, Result};
use crate::io::safetensors::TensorData;
use crate::model::Param;
use crate::model::reasoner::JEPAReasoner;
use crate::rng::ChaCha20Rng;

/// Low-rank adapter matching `jepa_lab.model.lora.LoRALinear`.
#[derive(Debug, Clone)]
pub struct LoRALinear {
    pub target_name: String,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
    pub scaling: f32,
    pub dropout: f32,
    pub lora_a: Param,
    pub lora_b: Param,
}

impl LoRALinear {
    pub fn new(
        target_name: impl Into<String>,
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f32,
        dropout: f32,
        rng: &mut ChaCha20Rng,
    ) -> Result<Self> {
        let target_name = target_name.into();
        if rank == 0 {
            return Err(AppError::InvalidInput("LoRA rank must be > 0".to_string()));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(AppError::InvalidInput(format!(
                "LoRA alpha must be finite and > 0, got {alpha}"
            )));
        }
        if !dropout.is_finite() || !(0.0..1.0).contains(&dropout) {
            return Err(AppError::InvalidInput(format!(
                "LoRA dropout must be in [0, 1), got {dropout}"
            )));
        }
        if in_features == 0 || out_features == 0 {
            return Err(AppError::InvalidInput(format!(
                "LoRA dims must be positive, got [{out_features}, {in_features}]"
            )));
        }

        // kaiming_uniform_(a = sqrt(5), mode = "fan_in") == U(-1/sqrt(fan_in), +1/sqrt(fan_in)).
        let bound = 1.0f32 / (in_features as f32).sqrt();
        let a_numel = rank
            .checked_mul(in_features)
            .ok_or_else(|| AppError::InvalidInput("LoRA lora_a shape overflow".to_string()))?;
        let mut a_data = Vec::with_capacity(a_numel);
        for _ in 0..a_numel {
            let u = rng.next_f32() * 2.0 - 1.0;
            a_data.push(u * bound);
        }
        let lora_a = Param {
            name: format!("{target_name}.lora_a"),
            shape: vec![rank, in_features],
            data: a_data,
            grad: vec![0.0; a_numel],
        };
        let lora_b = Param::zeros(format!("{target_name}.lora_b"), vec![out_features, rank])?;
        Ok(Self {
            target_name,
            in_features,
            out_features,
            rank,
            alpha,
            scaling: alpha / (rank as f32),
            dropout,
            lora_a,
            lora_b,
        })
    }

    pub fn merge_into(&self, base_weight: &mut Param) -> Result<()> {
        let (out_f, in_f) = base_weight.linear_dims()?;
        if out_f != self.out_features || in_f != self.in_features {
            return Err(AppError::ShapeMismatch {
                name: base_weight.name.clone(),
                expected: vec![self.out_features, self.in_features],
                got: base_weight.shape.clone(),
            });
        }
        let scale = self.scaling as f64;
        for o in 0..out_f {
            let b_row = o * self.rank;
            let w_row = o * in_f;
            for i in 0..in_f {
                let mut dot = 0.0f64;
                for r in 0..self.rank {
                    dot += (self.lora_b.data[b_row + r] as f64)
                        * (self.lora_a.data[r * in_f + i] as f64);
                }
                base_weight.data[w_row + i] =
                    ((base_weight.data[w_row + i] as f64) + dot * scale) as f32;
            }
        }
        Ok(())
    }
}

/// Collection of LoRA adapters attached to a `JEPAReasoner` (`phase2_sst`).
///
/// Mirrors `jepa_lab.model.lora.inject_reasoner_lora(..., include_predictor=True)`:
/// top `top_n_layers` `blocks.{i}.attn.{q,k,v,o}_proj`, `predictor.{fc1,fc2}`,
/// and `latent_in_proj.proj`.
#[derive(Debug, Clone)]
pub struct LoRAAdapter {
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub start_layer: usize,
    pub rank: usize,
    pub alpha: f32,
    pub dropout: f32,
    /// Per-layer `[q, k, v, o]` adapters for `layer_idx in start_layer..n_layers`.
    pub block_attn: Vec<[LoRALinear; 4]>,
    pub predictor_fc1: LoRALinear,
    pub predictor_fc2: LoRALinear,
    pub latent_in_proj: LoRALinear,
}

impl LoRAAdapter {
    pub fn inject_top_n(
        reasoner_cfg: &ModelConfig,
        rank: usize,
        alpha: f32,
        top_n_layers: usize,
        dropout: f32,
        rng: &mut ChaCha20Rng,
    ) -> Result<Self> {
        reasoner_cfg.validate()?;
        if top_n_layers == 0 {
            return Err(AppError::InvalidInput(
                "LoRA top_n_layers must be >= 1".to_string(),
            ));
        }
        let n_layers = reasoner_cfg.n_layers;
        let d_model = reasoner_cfg.d_model;
        let d_ff = reasoner_cfg.d_ff;
        let start_layer = n_layers.saturating_sub(top_n_layers.min(n_layers));

        let mut block_attn = Vec::with_capacity(n_layers - start_layer);
        for i in start_layer..n_layers {
            let q = LoRALinear::new(
                format!("blocks.{i}.attn.q_proj"),
                d_model,
                d_model,
                rank,
                alpha,
                dropout,
                rng,
            )?;
            let k = LoRALinear::new(
                format!("blocks.{i}.attn.k_proj"),
                d_model,
                d_model,
                rank,
                alpha,
                dropout,
                rng,
            )?;
            let v = LoRALinear::new(
                format!("blocks.{i}.attn.v_proj"),
                d_model,
                d_model,
                rank,
                alpha,
                dropout,
                rng,
            )?;
            let o = LoRALinear::new(
                format!("blocks.{i}.attn.o_proj"),
                d_model,
                d_model,
                rank,
                alpha,
                dropout,
                rng,
            )?;
            block_attn.push([q, k, v, o]);
        }

        let pred_hidden = d_model
            .checked_mul(2)
            .ok_or_else(|| AppError::InvalidInput("predictor hidden dim overflow".to_string()))?;
        let predictor_fc1 = LoRALinear::new(
            "predictor.fc1",
            d_model,
            pred_hidden,
            rank,
            alpha,
            dropout,
            rng,
        )?;
        let predictor_fc2 = LoRALinear::new(
            "predictor.fc2",
            pred_hidden,
            d_model,
            rank,
            alpha,
            dropout,
            rng,
        )?;
        let latent_in_proj = LoRALinear::new(
            "latent_in_proj.proj",
            d_model,
            d_model,
            rank,
            alpha,
            dropout,
            rng,
        )?;

        Ok(Self {
            n_layers,
            d_model,
            d_ff,
            start_layer,
            rank,
            alpha,
            dropout,
            block_attn,
            predictor_fc1,
            predictor_fc2,
            latent_in_proj,
        })
    }

    pub(crate) fn block_lora(
        &self,
        layer_idx: usize,
    ) -> Option<(&LoRALinear, &LoRALinear, &LoRALinear, &LoRALinear)> {
        if layer_idx < self.start_layer {
            return None;
        }
        let slot = &self.block_attn[layer_idx - self.start_layer];
        Some((&slot[0], &slot[1], &slot[2], &slot[3]))
    }

    pub(crate) fn block_lora_mut(
        &mut self,
        layer_idx: usize,
    ) -> Option<(
        &mut LoRALinear,
        &mut LoRALinear,
        &mut LoRALinear,
        &mut LoRALinear,
    )> {
        if layer_idx < self.start_layer {
            return None;
        }
        let slot = &mut self.block_attn[layer_idx - self.start_layer];
        let [q, k, v, o] = slot;
        Some((q, k, v, o))
    }

    fn all_linears(&self) -> Vec<&LoRALinear> {
        let mut out = Vec::with_capacity(self.block_attn.len() * 4 + 3);
        for slot in &self.block_attn {
            for l in slot {
                out.push(l);
            }
        }
        out.push(&self.predictor_fc1);
        out.push(&self.predictor_fc2);
        out.push(&self.latent_in_proj);
        out
    }

    fn all_linears_mut(&mut self) -> Vec<&mut LoRALinear> {
        let mut out = Vec::with_capacity(self.block_attn.len() * 4 + 3);
        for slot in &mut self.block_attn {
            for l in slot {
                out.push(l);
            }
        }
        out.push(&mut self.predictor_fc1);
        out.push(&mut self.predictor_fc2);
        out.push(&mut self.latent_in_proj);
        out
    }

    pub fn zero_grad(&mut self) {
        for l in self.all_linears_mut() {
            l.lora_a.zero_grad();
            l.lora_b.zero_grad();
        }
    }

    pub fn named_params(&self) -> Vec<(&str, &[f32])> {
        let mut out = Vec::new();
        for l in self.all_linears() {
            out.push((l.lora_a.name.as_str(), l.lora_a.data.as_slice()));
            out.push((l.lora_b.name.as_str(), l.lora_b.data.as_slice()));
        }
        out
    }

    pub fn named_params_mut(&mut self) -> Vec<(&str, &mut [f32])> {
        let mut out = Vec::new();
        for l in self.all_linears_mut() {
            out.push((l.lora_a.name.as_str(), l.lora_a.data.as_mut_slice()));
            out.push((l.lora_b.name.as_str(), l.lora_b.data.as_mut_slice()));
        }
        out
    }

    pub fn named_grads(&self) -> Vec<(&str, &[f32])> {
        let mut out = Vec::new();
        for l in self.all_linears() {
            out.push((l.lora_a.name.as_str(), l.lora_a.grad.as_slice()));
            out.push((l.lora_b.name.as_str(), l.lora_b.grad.as_slice()));
        }
        out
    }

    pub fn named_grads_mut(&mut self) -> Vec<(&str, &mut [f32])> {
        let mut out = Vec::new();
        for l in self.all_linears_mut() {
            out.push((l.lora_a.name.as_str(), l.lora_a.grad.as_mut_slice()));
            out.push((l.lora_b.name.as_str(), l.lora_b.grad.as_mut_slice()));
        }
        out
    }

    pub fn named_params_grads_mut(&mut self) -> Vec<super::ParamGradRef<'_>> {
        let mut out = Vec::new();
        for l in self.all_linears_mut() {
            out.push((
                l.lora_a.name.as_str(),
                l.lora_a.shape.as_slice(),
                l.lora_a.data.as_mut_slice(),
                l.lora_a.grad.as_mut_slice(),
            ));
            out.push((
                l.lora_b.name.as_str(),
                l.lora_b.shape.as_slice(),
                l.lora_b.data.as_mut_slice(),
                l.lora_b.grad.as_mut_slice(),
            ));
        }
        out
    }

    pub fn named_shapes(&self) -> Vec<(&str, &[usize])> {
        let mut out = Vec::new();
        for l in self.all_linears() {
            out.push((l.lora_a.name.as_str(), l.lora_a.shape.as_slice()));
            out.push((l.lora_b.name.as_str(), l.lora_b.shape.as_slice()));
        }
        out
    }

    /// Extract detached FP32 `lora_a` and `lora_b` tensors only.
    pub fn extract_state_dict(&self) -> Result<BTreeMap<String, TensorData>> {
        let mut out = BTreeMap::new();
        for l in self.all_linears() {
            out.insert(l.lora_a.name.clone(), l.lora_a.to_tensor_data()?);
            out.insert(l.lora_b.name.clone(), l.lora_b.to_tensor_data()?);
        }
        Ok(out)
    }

    /// Strictly load `lora_a` and `lora_b` tensors (matching `lora.py:load_lora_state_dict`).
    pub fn load_state_dict(&mut self, state: &BTreeMap<String, TensorData>) -> Result<()> {
        let expected: BTreeSet<String> = self
            .all_linears()
            .into_iter()
            .flat_map(|l| [l.lora_a.name.clone(), l.lora_b.name.clone()])
            .collect();
        let provided: BTreeSet<String> = state
            .keys()
            .filter(|k| k.contains("lora_"))
            .cloned()
            .collect();
        let missing: Vec<&String> = expected.difference(&provided).collect();
        let unexpected: Vec<&String> = provided.difference(&expected).collect();
        if !missing.is_empty() || !unexpected.is_empty() {
            return Err(AppError::Format(format!(
                "LoRA state_dict mismatch: missing={missing:?}, unexpected={unexpected:?}"
            )));
        }

        for l in self.all_linears_mut() {
            let td_a = state
                .get(&l.lora_a.name)
                .ok_or_else(|| AppError::Format(format!("missing LoRA key '{}'", l.lora_a.name)))?;
            l.lora_a.load_from_tensor(td_a)?;
            let td_b = state
                .get(&l.lora_b.name)
                .ok_or_else(|| AppError::Format(format!("missing LoRA key '{}'", l.lora_b.name)))?;
            l.lora_b.load_from_tensor(td_b)?;
        }
        Ok(())
    }

    /// Merge `W_base + (B @ A) * (alpha / rank)` into the target `JEPAReasoner`.
    pub fn merge_into_reasoner(&self, reasoner: &mut JEPAReasoner) -> Result<()> {
        if reasoner.cfg.n_layers != self.n_layers || reasoner.cfg.d_model != self.d_model {
            return Err(AppError::ShapeMismatch {
                name: "LoRAAdapter::merge_into_reasoner".to_string(),
                expected: vec![self.n_layers, self.d_model],
                got: vec![reasoner.cfg.n_layers, reasoner.cfg.d_model],
            });
        }
        for (offset, slot) in self.block_attn.iter().enumerate() {
            let blk = &mut reasoner.blocks[self.start_layer + offset];
            slot[0].merge_into(&mut blk.q_proj)?;
            slot[1].merge_into(&mut blk.k_proj)?;
            slot[2].merge_into(&mut blk.v_proj)?;
            slot[3].merge_into(&mut blk.o_proj)?;
        }
        self.predictor_fc1.merge_into(&mut reasoner.predictor_fc1)?;
        self.predictor_fc2.merge_into(&mut reasoner.predictor_fc2)?;
        self.latent_in_proj
            .merge_into(&mut reasoner.latent_in_proj_proj)?;
        Ok(())
    }
}
