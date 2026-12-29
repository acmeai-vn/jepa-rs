use std::collections::BTreeMap;

use crate::backend::{Backend, build_rope_tables};
use crate::config::ModelConfig;
use crate::error::{AppError, Result};
use crate::io::safetensors::TensorData;
use crate::losses::cross_entropy::chunked_cross_entropy_fwd_bwd;
use crate::model::{
    Param, TalkerOutput, TransformerBlock, check_exact_keys, get_rope_tables, linear_bwd,
    linear_fwd,
};
use crate::rng::ChaCha20Rng;

const DEFAULT_CE_CHUNK_TOKENS: usize = 64;

/// Non-embedding single-pass latent-to-token probe matching `jepa_lab.model.mono_talker.MonoTalker`.
#[derive(Debug, Clone)]
pub struct MonoTalker {
    pub cfg: ModelConfig,
    pub(crate) blocks: Vec<TransformerBlock>,
    pub norm_f_weight: Param,
    pub lm_head: Param,
    rope_max_len: usize,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl MonoTalker {
    pub fn new(cfg: &ModelConfig, rng: &mut ChaCha20Rng) -> Result<Self> {
        cfg.validate()?;
        let std = 0.02f32;
        let resid_std = std / (2.0f64 * cfg.mono_layers as f64).sqrt() as f32;
        let head_dim = cfg.d_model / cfg.n_heads;

        let mut blocks = Vec::with_capacity(cfg.mono_layers);
        for i in 0..cfg.mono_layers {
            blocks.push(TransformerBlock::new(
                &format!("blocks.{i}"),
                cfg.d_model,
                cfg.d_ff,
                resid_std,
                rng,
            )?);
        }
        let norm_f_weight = Param::ones("norm_f.weight", vec![cfg.d_model])?;
        let lm_head = Param::normal(
            "lm_head.weight",
            vec![cfg.vocab_size, cfg.d_model],
            std,
            rng,
        )?;

        let rope_max_len = cfg.ctx_len.max(cfg.latent_steps);
        let (rope_cos, rope_sin) = build_rope_tables(rope_max_len, head_dim, cfg.rope_theta as f32);

        Ok(Self {
            cfg: cfg.clone(),
            blocks,
            norm_f_weight,
            lm_head,
            rope_max_len,
            rope_cos,
            rope_sin,
        })
    }

    fn all_params(&self) -> Vec<&Param> {
        let mut out = Vec::with_capacity(self.blocks.len() * 9 + 2);
        for blk in &self.blocks {
            out.extend_from_slice(&blk.params());
        }
        out.push(&self.norm_f_weight);
        out.push(&self.lm_head);
        out
    }

    fn all_params_mut(&mut self) -> Vec<&mut Param> {
        let mut out = Vec::with_capacity(self.blocks.len() * 9 + 2);
        for blk in &mut self.blocks {
            out.extend(blk.params_mut());
        }
        out.push(&mut self.norm_f_weight);
        out.push(&mut self.lm_head);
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
        check_exact_keys("MonoTalker", &expected_refs, state)?;
        for p in self.all_params_mut() {
            let td = state
                .get(&p.name)
                .ok_or_else(|| AppError::Format(format!("missing key '{}'", p.name)))?;
            p.load_from_tensor(td)?;
        }
        Ok(())
    }

    /// Inference-only forward pass mapping `[B, M, D]` latents to `[B, M, V]` logits.
    pub fn forward<B: Backend>(
        &self,
        backend: &B,
        latents: &[f32],
        batch_size: usize,
        m_steps: usize,
    ) -> Result<Vec<f32>> {
        let d_model = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let rows = batch_size * m_steps;
        if latents.len() != rows * d_model {
            return Err(AppError::ShapeMismatch {
                name: "MonoTalker::forward.latents".to_string(),
                expected: vec![batch_size, m_steps, d_model],
                got: vec![latents.len()],
            });
        }
        let mut rope_scratch = None;
        let (cos_tab, sin_tab) = get_rope_tables(
            self.rope_max_len,
            &self.rope_cos,
            &self.rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            m_steps,
            &mut rope_scratch,
        );
        let mut x = latents.to_vec();
        for blk in &self.blocks {
            let (x_next, _) = blk.forward_prefill(
                backend,
                &x,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                self.cfg.norm_eps as f32,
                true,
                None,
                cos_tab,
                sin_tab,
                0,
                None,
                None,
                None,
                false,
                None,
            )?;
            x = x_next;
        }
        let mut norm_out = vec![0.0f32; rows * d_model];
        let mut inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            &x,
            &self.norm_f_weight.data,
            rows,
            d_model,
            self.cfg.norm_eps as f32,
            &mut norm_out,
            &mut inv_rms,
        )?;
        let mut logits = vec![0.0f32; rows * self.cfg.vocab_size];
        linear_fwd(backend, &norm_out, &self.lm_head, rows, &mut logits)?;
        Ok(logits)
    }

    /// Forward + CE backward pass. Supports `targets` of shape `[B, t_tgt]` with `t_tgt <= m_steps`.
    /// When `d_latents_opt` is `Some`, overwrites it with `dL / d(latents)` (`[B, M, D]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_bwd<B: Backend>(
        &mut self,
        backend: &B,
        latents: &[f32],
        batch_size: usize,
        m_steps: usize,
        targets: &[i32],
        t_tgt: usize,
        d_latents_opt: Option<&mut [f32]>,
    ) -> Result<TalkerOutput> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let rows = batch_size * m_steps;
        if latents.len() != rows * d_model {
            return Err(AppError::ShapeMismatch {
                name: "MonoTalker::forward_bwd.latents".to_string(),
                expected: vec![batch_size, m_steps, d_model],
                got: vec![latents.len()],
            });
        }
        if t_tgt > m_steps {
            return Err(AppError::InvalidInput(format!(
                "MonoTalker target length ({t_tgt}) cannot exceed latent steps ({m_steps})"
            )));
        }
        if targets.len() != batch_size * t_tgt {
            return Err(AppError::ShapeMismatch {
                name: "MonoTalker::forward_bwd.targets".to_string(),
                expected: vec![batch_size, t_tgt],
                got: vec![targets.len()],
            });
        }
        if let Some(ref dl) = d_latents_opt {
            if dl.len() != rows * d_model {
                return Err(AppError::ShapeMismatch {
                    name: "MonoTalker::forward_bwd.d_latents".to_string(),
                    expected: vec![batch_size, m_steps, d_model],
                    got: vec![dl.len()],
                });
            }
        }

        let mut rope_scratch = None;
        let (cos_tab, sin_tab) = get_rope_tables(
            self.rope_max_len,
            &self.rope_cos,
            &self.rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            m_steps,
            &mut rope_scratch,
        );

        let mut x = latents.to_vec();
        let mut caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let (x_next, bc) = blk.forward_prefill(
                backend,
                &x,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                self.cfg.norm_eps as f32,
                true,
                None,
                cos_tab,
                sin_tab,
                0,
                None,
                None,
                None,
                true,
                None,
            )?;
            x = x_next;
            caches.push(bc);
        }

        let mut norm_out = vec![0.0f32; rows * d_model];
        let mut inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            &x,
            &self.norm_f_weight.data,
            rows,
            d_model,
            self.cfg.norm_eps as f32,
            &mut norm_out,
            &mut inv_rms,
        )?;
        let mut logits = vec![0.0f32; rows * vocab];
        linear_fwd(backend, &norm_out, &self.lm_head, rows, &mut logits)?;

        let mut logits_slice = Vec::with_capacity(batch_size * t_tgt * vocab);
        for bi in 0..batch_size {
            let start = bi * m_steps * vocab;
            logits_slice.extend_from_slice(&logits[start..start + t_tgt * vocab]);
        }

        let (loss, valid_tokens, d_logits_slice) = chunked_cross_entropy_fwd_bwd(
            &logits_slice,
            targets,
            vocab,
            0.0,
            DEFAULT_CE_CHUNK_TOKENS,
        );

        if valid_tokens == 0 {
            if let Some(dl) = d_latents_opt {
                dl.fill(0.0);
            }
            return Ok(TalkerOutput {
                logits,
                loss: 0.0,
                valid_tokens: 0,
            });
        }

        let mut d_logits = vec![0.0f32; rows * vocab];
        for bi in 0..batch_size {
            let src = bi * t_tgt * vocab;
            let dst = bi * m_steps * vocab;
            d_logits[dst..dst + t_tgt * vocab]
                .copy_from_slice(&d_logits_slice[src..src + t_tgt * vocab]);
        }

        let mut d_norm_out = vec![0.0f32; rows * d_model];
        linear_bwd(
            backend,
            &d_logits,
            &norm_out,
            &mut self.lm_head,
            rows,
            &mut d_norm_out,
            true,
        )?;

        let mut d_x = vec![0.0f32; rows * d_model];
        backend.rmsnorm_bwd(
            &d_norm_out,
            &x,
            &self.norm_f_weight.data,
            &inv_rms,
            rows,
            d_model,
            &mut d_x,
            &mut self.norm_f_weight.grad,
        )?;

        for layer_idx in (0..self.blocks.len()).rev() {
            d_x = self.blocks[layer_idx].backward_prefill(
                backend,
                &d_x,
                &caches[layer_idx],
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                true,
                None,
                cos_tab,
                sin_tab,
                None,
                None,
                true,
                None,
            )?;
        }

        if let Some(dl) = d_latents_opt {
            dl.copy_from_slice(&d_x);
        }

        Ok(TalkerOutput {
            logits,
            loss,
            valid_tokens,
        })
    }

    /// Dedicated read-only parity trace forward+backward pass (zero overhead on `forward_bwd`).
    /// Returns `(stages, TalkerOutput)` with `latent_in`, `blocks.{i}.post_attn`,
    /// `blocks.{i}.post_mlp`, `logits`, `loss`.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_forward_bwd<B: Backend>(
        &mut self,
        backend: &B,
        latents: &[f32],
        batch_size: usize,
        m_steps: usize,
        targets: &[i32],
        t_tgt: usize,
        d_latents_opt: Option<&mut [f32]>,
    ) -> Result<(super::NamedTraceStages, TalkerOutput)> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let rows = batch_size * m_steps;
        let mut stages: Vec<(String, Vec<f32>)> = Vec::with_capacity(3 + self.blocks.len() * 2);
        stages.push(("latent_in".to_string(), latents.to_vec()));

        let mut rope_scratch = None;
        let (cos_tab, sin_tab) = get_rope_tables(
            self.rope_max_len,
            &self.rope_cos,
            &self.rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            m_steps,
            &mut rope_scratch,
        );

        let mut x = latents.to_vec();
        let mut caches = Vec::with_capacity(self.blocks.len());
        for (i, blk) in self.blocks.iter().enumerate() {
            let (x_next, bc) = blk.forward_prefill(
                backend,
                &x,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                self.cfg.norm_eps as f32,
                true,
                None,
                cos_tab,
                sin_tab,
                0,
                None,
                None,
                None,
                true,
                None,
            )?;
            stages.push((format!("blocks.{i}.post_attn"), bc.x_mid.clone()));
            stages.push((format!("blocks.{i}.post_mlp"), x_next.clone()));
            x = x_next;
            caches.push(bc);
        }

        let mut norm_out = vec![0.0f32; rows * d_model];
        let mut inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            &x,
            &self.norm_f_weight.data,
            rows,
            d_model,
            self.cfg.norm_eps as f32,
            &mut norm_out,
            &mut inv_rms,
        )?;
        let mut logits = vec![0.0f32; rows * vocab];
        linear_fwd(backend, &norm_out, &self.lm_head, rows, &mut logits)?;
        stages.push(("logits".to_string(), logits.clone()));

        let mut logits_slice = Vec::with_capacity(batch_size * t_tgt * vocab);
        for bi in 0..batch_size {
            let start = bi * m_steps * vocab;
            logits_slice.extend_from_slice(&logits[start..start + t_tgt * vocab]);
        }

        let (loss, valid_tokens, d_logits_slice) = chunked_cross_entropy_fwd_bwd(
            &logits_slice,
            targets,
            vocab,
            0.0,
            DEFAULT_CE_CHUNK_TOKENS,
        );
        stages.push(("loss".to_string(), vec![loss]));

        if valid_tokens == 0 {
            if let Some(dl) = d_latents_opt {
                dl.fill(0.0);
            }
            return Ok((
                stages,
                TalkerOutput {
                    logits,
                    loss: 0.0,
                    valid_tokens: 0,
                },
            ));
        }

        let mut d_logits = vec![0.0f32; rows * vocab];
        for bi in 0..batch_size {
            let src = bi * t_tgt * vocab;
            let dst = bi * m_steps * vocab;
            d_logits[dst..dst + t_tgt * vocab]
                .copy_from_slice(&d_logits_slice[src..src + t_tgt * vocab]);
        }

        let mut d_norm_out = vec![0.0f32; rows * d_model];
        linear_bwd(
            backend,
            &d_logits,
            &norm_out,
            &mut self.lm_head,
            rows,
            &mut d_norm_out,
            true,
        )?;

        let mut d_x = vec![0.0f32; rows * d_model];
        backend.rmsnorm_bwd(
            &d_norm_out,
            &x,
            &self.norm_f_weight.data,
            &inv_rms,
            rows,
            d_model,
            &mut d_x,
            &mut self.norm_f_weight.grad,
        )?;

        for layer_idx in (0..self.blocks.len()).rev() {
            d_x = self.blocks[layer_idx].backward_prefill(
                backend,
                &d_x,
                &caches[layer_idx],
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                true,
                None,
                cos_tab,
                sin_tab,
                None,
                None,
                true,
                None,
            )?;
        }

        if let Some(dl) = d_latents_opt {
            dl.copy_from_slice(&d_x);
        }

        Ok((
            stages,
            TalkerOutput {
                logits,
                loss,
                valid_tokens,
            },
        ))
    }
}
