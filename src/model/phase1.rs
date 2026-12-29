use std::collections::BTreeMap;

use crate::backend::{Backend, build_rope_tables};
use crate::config::ModelConfig;
use crate::error::{AppError, Result};
use crate::io::safetensors::{TensorData, restore_tied_tok_emb};
use crate::losses::cross_entropy::{IGNORE_INDEX, chunked_cross_entropy_fwd_bwd};
use crate::model::{
    Param, TransformerBlock, check_exact_keys, get_rope_tables, linear_bwd, linear_fwd,
};
use crate::rng::ChaCha20Rng;

const DEFAULT_CE_CHUNK_TOKENS: usize = 64;

/// Causal decoder-only language model for Phase 1 pretraining.
///
/// Mirrors the Phase 1 backbone layout expected by `JEPAReasoner::load_phase1_state_dict`
/// and `DualTalker::load_warm_start_from_reasoner`:
/// - `tok_emb.weight`: `[vocab_size, d_model]`
/// - `blocks.0..n_layers`: causal `TransformerBlock`
/// - `norm_f.weight`: `[d_model]`
/// - `lm_head`: `None` when `cfg.tie_embeddings == true`, else `[vocab_size, d_model]`
///
/// On safetensors export with `tie_embeddings == true`, writes `"lm_head.weight"` and omits
/// `"tok_emb.weight"` (matching alphabetical deduplication).
#[derive(Debug, Clone)]
pub struct ReasonerPhase1 {
    pub cfg: ModelConfig,
    pub tok_emb: Param,
    pub(crate) blocks: Vec<TransformerBlock>,
    pub norm_f_weight: Param,
    /// `None` when `cfg.tie_embeddings == true` (shared directly with `tok_emb`).
    pub lm_head: Option<Param>,
    rope_max_len: usize,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl ReasonerPhase1 {
    pub fn new(cfg: &ModelConfig, rng: &mut ChaCha20Rng) -> Result<Self> {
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

        let norm_f_weight = Param::ones("norm_f.weight", vec![cfg.d_model])?;
        let lm_head = if cfg.tie_embeddings {
            None
        } else {
            Some(Param::normal(
                "lm_head.weight",
                vec![cfg.vocab_size, cfg.d_model],
                std,
                rng,
            )?)
        };

        let rope_max_len = cfg.ctx_len;
        let (rope_cos, rope_sin) = build_rope_tables(rope_max_len, head_dim, cfg.rope_theta as f32);

        Ok(Self {
            cfg: cfg.clone(),
            tok_emb,
            blocks,
            norm_f_weight,
            lm_head,
            rope_max_len,
            rope_cos,
            rope_sin,
        })
    }

    fn all_params(&self) -> Vec<&Param> {
        let mut out = Vec::with_capacity(1 + self.blocks.len() * 9 + 2);
        out.push(&self.tok_emb);
        for blk in &self.blocks {
            out.extend_from_slice(&blk.params());
        }
        out.push(&self.norm_f_weight);
        if let Some(ref lh) = self.lm_head {
            out.push(lh);
        }
        out
    }

    fn all_params_mut(&mut self) -> Vec<&mut Param> {
        let mut out = Vec::with_capacity(1 + self.blocks.len() * 9 + 2);
        out.push(&mut self.tok_emb);
        for blk in &mut self.blocks {
            out.extend(blk.params_mut());
        }
        out.push(&mut self.norm_f_weight);
        if let Some(ref mut lh) = self.lm_head {
            out.push(lh);
        }
        out
    }

    pub fn zero_grad(&mut self) {
        for p in self.all_params_mut() {
            p.zero_grad();
        }
    }

    /// Unique trainable parameters (`tok_emb.weight` appears once when tied).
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

    /// Export safetensors with tied embedding deduplication:
    /// when `tie_embeddings == true`, writes `"lm_head.weight"` and omits `"tok_emb.weight"`.
    pub fn to_safetensors(&self) -> Result<BTreeMap<String, TensorData>> {
        let mut out = BTreeMap::new();
        for p in self.all_params() {
            if self.cfg.tie_embeddings && p.name == "tok_emb.weight" {
                out.insert("lm_head.weight".to_string(), p.to_tensor_data()?);
                continue;
            }
            out.insert(p.name.clone(), p.to_tensor_data()?);
        }
        Ok(out)
    }

    /// Restore parameters from safetensors. When `tie_embeddings == true`, restores
    /// `tok_emb.weight` from either `"tok_emb.weight"` or `"lm_head.weight"`.
    pub fn load_safetensors(&mut self, state: &BTreeMap<String, TensorData>) -> Result<()> {
        let mut normalized = state.clone();
        if self.cfg.tie_embeddings {
            restore_tied_tok_emb(&mut normalized);
            if state.contains_key("lm_head.weight") && !state.contains_key("tok_emb.weight") {
                normalized.remove("lm_head.weight");
            }
        }
        let expected: Vec<String> = self
            .all_params()
            .into_iter()
            .map(|p| p.name.clone())
            .collect();
        let expected_refs: Vec<&str> = expected.iter().map(String::as_str).collect();
        check_exact_keys("ReasonerPhase1", &expected_refs, &normalized)?;
        for p in self.all_params_mut() {
            let td = normalized
                .get(&p.name)
                .ok_or_else(|| AppError::Format(format!("missing key '{}'", p.name)))?;
            p.load_from_tensor(td)?;
        }
        Ok(())
    }

    fn validate_io(
        &self,
        caller: &str,
        input_ids: &[u32],
        targets: &[i32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<usize> {
        let rows = batch_size.checked_mul(seq_len).ok_or_else(|| {
            AppError::InvalidInput(format!("{caller}: batch_size * seq_len overflow"))
        })?;
        if input_ids.len() != rows || targets.len() != rows {
            return Err(AppError::ShapeMismatch {
                name: format!("{caller}.input_ids/targets"),
                expected: vec![batch_size, seq_len],
                got: vec![input_ids.len(), targets.len()],
            });
        }
        let vocab = self.cfg.vocab_size;
        for (i, &tgt) in targets.iter().enumerate() {
            if tgt != IGNORE_INDEX && (tgt < 0 || tgt as usize >= vocab) {
                return Err(AppError::InvalidInput(format!(
                    "{caller}: target[{i}]={tgt} out of bounds for vocab_size={vocab}"
                )));
            }
        }
        Ok(rows)
    }

    /// Chunked forward-only next-token cross-entropy evaluation (`label_smoothing = 0.0`).
    /// Returns `(total_nll_sum, total_valid_tokens)` with zero gradient updates.
    pub fn forward_loss_only<B: Backend>(
        &self,
        backend: &B,
        input_ids: &[u32],
        targets: &[i32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<(f64, usize)> {
        let rows = self.validate_io(
            "ReasonerPhase1::forward_loss_only",
            input_ids,
            targets,
            batch_size,
            seq_len,
        )?;
        let total_valid = targets.iter().filter(|&&t| t != IGNORE_INDEX).count();
        if rows == 0 || total_valid == 0 {
            return Ok((0.0, 0));
        }

        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let n = rows.checked_mul(d_model).ok_or_else(|| {
            AppError::InvalidInput("ReasonerPhase1 activation size overflow".to_string())
        })?;

        let mut x = vec![0.0f32; n];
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
        for blk in &self.blocks {
            let (next, _) = blk.forward_prefill(
                backend,
                &x,
                batch_size,
                seq_len,
                h,
                hd,
                self.cfg.d_ff,
                eps,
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
            x = next;
        }

        let mut norm_out = vec![0.0f32; n];
        let mut inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            &x,
            &self.norm_f_weight.data,
            rows,
            d_model,
            eps,
            &mut norm_out,
            &mut inv_rms,
        )?;

        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        let max_chunk = rows.min(DEFAULT_CE_CHUNK_TOKENS);
        let mut logits_chunk = vec![0.0f32; max_chunk * vocab];
        let mut total_nll = 0.0f64;

        let mut tok_start = 0usize;
        while tok_start < rows {
            let tok_end = (tok_start + DEFAULT_CE_CHUNK_TOKENS).min(rows);
            let c_len = tok_end - tok_start;
            let t_slice = &targets[tok_start..tok_end];
            if !t_slice.iter().any(|&t| t != IGNORE_INDEX) {
                tok_start = tok_end;
                continue;
            }
            let norm_slice = &norm_out[tok_start * d_model..tok_end * d_model];
            let logits = &mut logits_chunk[..c_len * vocab];
            linear_fwd(backend, norm_slice, head_w, c_len, logits)?;

            for (local_t, &tgt) in t_slice.iter().enumerate() {
                if tgt == IGNORE_INDEX {
                    continue;
                }
                let row = &logits[local_t * vocab..(local_t + 1) * vocab];
                let mut max_val = f64::NEG_INFINITY;
                for &v in row {
                    let vf = v as f64;
                    if vf > max_val {
                        max_val = vf;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &v in row {
                    sum_exp += ((v as f64) - max_val).exp();
                }
                total_nll += sum_exp.ln() - ((row[tgt as usize] as f64) - max_val);
            }
            tok_start = tok_end;
        }

        Ok((total_nll, total_valid))
    }

    /// Chunked forward + backward pass for next-token cross-entropy (`label_smoothing = 0.0`).
    /// Accumulates gradients scaled by `loss_scale` and returns `(unscaled_mean_loss, valid_tokens)`.
    pub fn forward_bwd<B: Backend>(
        &mut self,
        backend: &B,
        input_ids: &[u32],
        targets: &[i32],
        batch_size: usize,
        seq_len: usize,
        loss_scale: f32,
    ) -> Result<(f32, usize)> {
        let rows = self.validate_io(
            "ReasonerPhase1::forward_bwd",
            input_ids,
            targets,
            batch_size,
            seq_len,
        )?;
        if !loss_scale.is_finite() {
            return Err(AppError::InvalidInput(format!(
                "ReasonerPhase1::forward_bwd: loss_scale must be finite, got {loss_scale}"
            )));
        }
        let total_valid = targets.iter().filter(|&&t| t != IGNORE_INDEX).count();
        if rows == 0 || total_valid == 0 {
            return Ok((0.0, 0));
        }

        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let n = rows.checked_mul(d_model).ok_or_else(|| {
            AppError::InvalidInput("ReasonerPhase1 activation size overflow".to_string())
        })?;

        let mut x = vec![0.0f32; n];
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
        for blk in &self.blocks {
            let (next, bc) = blk.forward_prefill(
                backend,
                &x,
                batch_size,
                seq_len,
                h,
                hd,
                self.cfg.d_ff,
                eps,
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
            x = next;
            block_caches.push(bc);
        }

        let mut norm_out = vec![0.0f32; n];
        let mut inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            &x,
            &self.norm_f_weight.data,
            rows,
            d_model,
            eps,
            &mut norm_out,
            &mut inv_rms,
        )?;

        let max_chunk = rows.min(DEFAULT_CE_CHUNK_TOKENS);
        let mut logits_chunk = vec![0.0f32; max_chunk * vocab];
        let mut d_norm_out = vec![0.0f32; n];
        let mut total_nll = 0.0f64;

        let mut tok_start = 0usize;
        while tok_start < rows {
            let tok_end = (tok_start + DEFAULT_CE_CHUNK_TOKENS).min(rows);
            let c_len = tok_end - tok_start;
            let t_slice = &targets[tok_start..tok_end];
            let c_valid = t_slice.iter().filter(|&&t| t != IGNORE_INDEX).count();
            if c_valid == 0 {
                tok_start = tok_end;
                continue;
            }

            let norm_slice = &norm_out[tok_start * d_model..tok_end * d_model];
            let d_norm_slice = &mut d_norm_out[tok_start * d_model..tok_end * d_model];
            let logits = &mut logits_chunk[..c_len * vocab];

            {
                let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
                linear_fwd(backend, norm_slice, head_w, c_len, logits)?;
            }
            let (chunk_loss, _, mut d_logits) =
                chunked_cross_entropy_fwd_bwd(logits, t_slice, vocab, 0.0, c_len);
            total_nll += (chunk_loss as f64) * (c_valid as f64);

            let chunk_scale = loss_scale * ((c_valid as f32) / (total_valid as f32));
            if (chunk_scale - 1.0).abs() > f32::EPSILON {
                for g in &mut d_logits {
                    *g *= chunk_scale;
                }
            }

            if let Some(ref mut lh) = self.lm_head {
                linear_bwd(
                    backend,
                    &d_logits,
                    norm_slice,
                    lh,
                    c_len,
                    d_norm_slice,
                    true,
                )?;
            } else {
                linear_bwd(
                    backend,
                    &d_logits,
                    norm_slice,
                    &mut self.tok_emb,
                    c_len,
                    d_norm_slice,
                    true,
                )?;
            }
            tok_start = tok_end;
        }

        let mut d_x = vec![0.0f32; n];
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
                &block_caches[layer_idx],
                batch_size,
                seq_len,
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

        backend.embedding_bwd(&d_x, input_ids, d_model, &mut self.tok_emb.grad)?;

        Ok(((total_nll / (total_valid as f64)) as f32, total_valid))
    }

    /// Dedicated read-only parity trace forward+backward pass (zero overhead on `forward_bwd`).
    /// Returns `(stages, unscaled_mean_loss, valid_tokens)` where `stages` contains
    /// `embed`, `blocks.{i}.post_attn`, `blocks.{i}.post_mlp`, `norm_f`, `logits`, `loss`.
    pub fn trace_forward_bwd<B: Backend>(
        &mut self,
        backend: &B,
        input_ids: &[u32],
        targets: &[i32],
        batch_size: usize,
        seq_len: usize,
        loss_scale: f32,
    ) -> Result<(super::NamedTraceStages, f32, usize)> {
        let rows = self.validate_io(
            "ReasonerPhase1::trace_forward_bwd",
            input_ids,
            targets,
            batch_size,
            seq_len,
        )?;
        let total_valid = targets.iter().filter(|&&t| t != IGNORE_INDEX).count();
        if rows == 0 || total_valid == 0 {
            return Ok((vec![("loss".to_string(), vec![0.0])], 0.0, 0));
        }

        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let n = rows * d_model;
        let mut stages: Vec<(String, Vec<f32>)> = Vec::with_capacity(4 + self.blocks.len() * 2);

        let mut x = vec![0.0f32; n];
        backend.embedding_fwd(&self.tok_emb.data, input_ids, d_model, &mut x)?;
        stages.push(("embed".to_string(), x.clone()));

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
        for (i, blk) in self.blocks.iter().enumerate() {
            let (next, bc) = blk.forward_prefill(
                backend,
                &x,
                batch_size,
                seq_len,
                h,
                hd,
                self.cfg.d_ff,
                eps,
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
            stages.push((format!("blocks.{i}.post_attn"), bc.x_mid.clone()));
            stages.push((format!("blocks.{i}.post_mlp"), next.clone()));
            x = next;
            block_caches.push(bc);
        }

        let mut norm_out = vec![0.0f32; n];
        let mut inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            &x,
            &self.norm_f_weight.data,
            rows,
            d_model,
            eps,
            &mut norm_out,
            &mut inv_rms,
        )?;
        stages.push(("norm_f".to_string(), norm_out.clone()));

        let mut logits_full = vec![0.0f32; rows * vocab];
        {
            let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
            linear_fwd(backend, &norm_out, head_w, rows, &mut logits_full)?;
        }
        stages.push(("logits".to_string(), logits_full.clone()));

        let (loss, _, mut d_logits) =
            chunked_cross_entropy_fwd_bwd(&logits_full, targets, vocab, 0.0, rows);
        stages.push(("loss".to_string(), vec![loss]));

        if (loss_scale - 1.0).abs() > f32::EPSILON {
            for g in &mut d_logits {
                *g *= loss_scale;
            }
        }
        let mut d_norm_out = vec![0.0f32; n];
        if let Some(ref mut lh) = self.lm_head {
            linear_bwd(
                backend,
                &d_logits,
                &norm_out,
                lh,
                rows,
                &mut d_norm_out,
                true,
            )?;
        } else {
            linear_bwd(
                backend,
                &d_logits,
                &norm_out,
                &mut self.tok_emb,
                rows,
                &mut d_norm_out,
                true,
            )?;
        }

        let mut d_x = vec![0.0f32; n];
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
                &block_caches[layer_idx],
                batch_size,
                seq_len,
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

        backend.embedding_bwd(&d_x, input_ids, d_model, &mut self.tok_emb.grad)?;

        Ok((stages, loss, total_valid))
    }
}
