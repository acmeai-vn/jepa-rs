use std::collections::BTreeMap;

use crate::backend::{Backend, build_rope_tables};
use crate::config::ModelConfig;
use crate::error::{AppError, Result};
use crate::io::safetensors::{TensorData, restore_tied_tok_emb};
use crate::losses::cross_entropy::chunked_cross_entropy_fwd_bwd;
use crate::model::{
    Param, TalkerOutput, TransformerBlock, add_inplace, bhsd_to_bshd, bshd_to_bhsd,
    check_exact_keys, get_rope_tables, linear_bwd, linear_fwd,
};
use crate::rng::ChaCha20Rng;

const DEFAULT_CE_CHUNK_TOKENS: usize = 64;

#[derive(Debug, Clone)]
pub(crate) struct CrossDecoderBlock {
    pub self_attn_norm: Param,
    pub self_q_proj: Param,
    pub self_k_proj: Param,
    pub self_v_proj: Param,
    pub self_o_proj: Param,
    pub cross_attn_norm: Param,
    pub cross_q_proj: Param,
    pub cross_k_proj: Param,
    pub cross_v_proj: Param,
    pub cross_o_proj: Param,
    pub mlp_norm: Param,
    pub gate_proj: Param,
    pub up_proj: Param,
    pub down_proj: Param,
}

#[derive(Debug, Clone)]
struct CrossDecoderCache {
    x_in: Vec<f32>,
    self_norm_out: Vec<f32>,
    self_inv_rms: Vec<f32>,
    self_q_rot: Vec<f32>,
    self_k_rot: Vec<f32>,
    self_v_bhsd: Vec<f32>,
    self_attn_bhsd: Vec<f32>,
    self_lse: Vec<f32>,
    self_attn_bshd: Vec<f32>,
    x_after_self: Vec<f32>,
    cross_norm_out: Vec<f32>,
    cross_inv_rms: Vec<f32>,
    cross_q_bhsd: Vec<f32>,
    cross_k_bhsd: Vec<f32>,
    cross_v_bhsd: Vec<f32>,
    cross_attn_bhsd: Vec<f32>,
    cross_lse: Vec<f32>,
    cross_attn_bshd: Vec<f32>,
    x_after_cross: Vec<f32>,
    mlp_norm_out: Vec<f32>,
    mlp_inv_rms: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    swiglu_out: Vec<f32>,
}

impl CrossDecoderBlock {
    fn new(
        idx: usize,
        d_model: usize,
        d_ff: usize,
        resid_std: f32,
        rng: &mut ChaCha20Rng,
    ) -> Result<Self> {
        let std = 0.02f32;
        let cross_out_std = 1e-3f32;
        let p = format!("decoder_blocks.{idx}");
        Ok(Self {
            self_attn_norm: Param::ones(format!("{p}.self_attn_norm.weight"), vec![d_model])?,
            self_q_proj: Param::normal(
                format!("{p}.self_attn.q_proj.weight"),
                vec![d_model, d_model],
                std,
                rng,
            )?,
            self_k_proj: Param::normal(
                format!("{p}.self_attn.k_proj.weight"),
                vec![d_model, d_model],
                std,
                rng,
            )?,
            self_v_proj: Param::normal(
                format!("{p}.self_attn.v_proj.weight"),
                vec![d_model, d_model],
                std,
                rng,
            )?,
            self_o_proj: Param::normal(
                format!("{p}.self_attn.o_proj.weight"),
                vec![d_model, d_model],
                resid_std,
                rng,
            )?,
            cross_attn_norm: Param::ones(format!("{p}.cross_attn_norm.weight"), vec![d_model])?,
            cross_q_proj: Param::normal(
                format!("{p}.cross_attn.q_proj.weight"),
                vec![d_model, d_model],
                std,
                rng,
            )?,
            cross_k_proj: Param::normal(
                format!("{p}.cross_attn.k_proj.weight"),
                vec![d_model, d_model],
                std,
                rng,
            )?,
            cross_v_proj: Param::normal(
                format!("{p}.cross_attn.v_proj.weight"),
                vec![d_model, d_model],
                std,
                rng,
            )?,
            cross_o_proj: Param::normal(
                format!("{p}.cross_attn.o_proj.weight"),
                vec![d_model, d_model],
                cross_out_std,
                rng,
            )?,
            mlp_norm: Param::ones(format!("{p}.mlp_norm.weight"), vec![d_model])?,
            gate_proj: Param::normal(
                format!("{p}.mlp.gate_proj.weight"),
                vec![d_ff, d_model],
                std,
                rng,
            )?,
            up_proj: Param::normal(
                format!("{p}.mlp.up_proj.weight"),
                vec![d_ff, d_model],
                std,
                rng,
            )?,
            down_proj: Param::normal(
                format!("{p}.mlp.down_proj.weight"),
                vec![d_model, d_ff],
                resid_std,
                rng,
            )?,
        })
    }

    fn params(&self) -> [&Param; 14] {
        [
            &self.self_attn_norm,
            &self.self_q_proj,
            &self.self_k_proj,
            &self.self_v_proj,
            &self.self_o_proj,
            &self.cross_attn_norm,
            &self.cross_q_proj,
            &self.cross_k_proj,
            &self.cross_v_proj,
            &self.cross_o_proj,
            &self.mlp_norm,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ]
    }

    fn params_mut(&mut self) -> [&mut Param; 14] {
        [
            &mut self.self_attn_norm,
            &mut self.self_q_proj,
            &mut self.self_k_proj,
            &mut self.self_v_proj,
            &mut self.self_o_proj,
            &mut self.cross_attn_norm,
            &mut self.cross_q_proj,
            &mut self.cross_k_proj,
            &mut self.cross_v_proj,
            &mut self.cross_o_proj,
            &mut self.mlp_norm,
            &mut self.gate_proj,
            &mut self.up_proj,
            &mut self.down_proj,
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn forward<B: Backend>(
        &self,
        backend: &B,
        x_in: &[f32],
        h_lat: &[f32],
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        d_ff: usize,
        eps: f32,
        cos_tab: &[f32],
        sin_tab: &[f32],
    ) -> Result<(Vec<f32>, CrossDecoderCache)> {
        let d_model = h * hd;
        let q_rows = b * t_q;
        let kv_rows = b * m_kv;
        let qn = q_rows * d_model;
        let kvn = kv_rows * d_model;

        // 1. Causal Self-Attention
        let mut self_norm_out = vec![0.0f32; qn];
        let mut self_inv_rms = vec![0.0f32; q_rows];
        backend.rmsnorm_fwd(
            x_in,
            &self.self_attn_norm.data,
            q_rows,
            d_model,
            eps,
            &mut self_norm_out,
            &mut self_inv_rms,
        )?;
        let mut sq = vec![0.0f32; qn];
        let mut sk = vec![0.0f32; qn];
        let mut sv = vec![0.0f32; qn];
        linear_fwd(backend, &self_norm_out, &self.self_q_proj, q_rows, &mut sq)?;
        linear_fwd(backend, &self_norm_out, &self.self_k_proj, q_rows, &mut sk)?;
        linear_fwd(backend, &self_norm_out, &self.self_v_proj, q_rows, &mut sv)?;

        let mut self_q_rot = vec![0.0f32; qn];
        let mut self_k_rot = vec![0.0f32; qn];
        let mut self_v_bhsd = vec![0.0f32; qn];
        bshd_to_bhsd(&sq, b, t_q, h, hd, &mut self_q_rot);
        bshd_to_bhsd(&sk, b, t_q, h, hd, &mut self_k_rot);
        bshd_to_bhsd(&sv, b, t_q, h, hd, &mut self_v_bhsd);
        let pos_offsets = vec![0usize; b];
        backend.rope_inplace_fwd(
            &mut self_q_rot,
            cos_tab,
            sin_tab,
            &pos_offsets,
            b,
            t_q,
            h,
            hd,
        )?;
        backend.rope_inplace_fwd(
            &mut self_k_rot,
            cos_tab,
            sin_tab,
            &pos_offsets,
            b,
            t_q,
            h,
            hd,
        )?;

        let mut self_attn_bhsd = vec![0.0f32; qn];
        let mut self_lse = vec![0.0f32; b * h * t_q];
        backend.attn_prefill_fwd(
            &self_q_rot,
            &self_k_rot,
            &self_v_bhsd,
            b,
            t_q,
            h,
            hd,
            true,
            None,
            0,
            None,
            None,
            &mut self_attn_bhsd,
            &mut self_lse,
        )?;
        let mut self_attn_bshd = vec![0.0f32; qn];
        bhsd_to_bshd(&self_attn_bhsd, b, t_q, h, hd, &mut self_attn_bshd);
        let mut self_o = vec![0.0f32; qn];
        linear_fwd(
            backend,
            &self_attn_bshd,
            &self.self_o_proj,
            q_rows,
            &mut self_o,
        )?;
        let mut x_after_self = x_in.to_vec();
        add_inplace(&mut x_after_self, &self_o);

        // 2. Non-causal Cross-Attention to h_lat
        let mut cross_norm_out = vec![0.0f32; qn];
        let mut cross_inv_rms = vec![0.0f32; q_rows];
        backend.rmsnorm_fwd(
            &x_after_self,
            &self.cross_attn_norm.data,
            q_rows,
            d_model,
            eps,
            &mut cross_norm_out,
            &mut cross_inv_rms,
        )?;
        let mut cq = vec![0.0f32; qn];
        let mut ck = vec![0.0f32; kvn];
        let mut cv = vec![0.0f32; kvn];
        linear_fwd(
            backend,
            &cross_norm_out,
            &self.cross_q_proj,
            q_rows,
            &mut cq,
        )?;
        linear_fwd(backend, h_lat, &self.cross_k_proj, kv_rows, &mut ck)?;
        linear_fwd(backend, h_lat, &self.cross_v_proj, kv_rows, &mut cv)?;

        let mut cross_q_bhsd = vec![0.0f32; qn];
        let mut cross_k_bhsd = vec![0.0f32; kvn];
        let mut cross_v_bhsd = vec![0.0f32; kvn];
        bshd_to_bhsd(&cq, b, t_q, h, hd, &mut cross_q_bhsd);
        bshd_to_bhsd(&ck, b, m_kv, h, hd, &mut cross_k_bhsd);
        bshd_to_bhsd(&cv, b, m_kv, h, hd, &mut cross_v_bhsd);

        let mut cross_attn_bhsd = vec![0.0f32; qn];
        let mut cross_lse = vec![0.0f32; b * h * t_q];
        backend.cross_attn_fwd(
            &cross_q_bhsd,
            &cross_k_bhsd,
            &cross_v_bhsd,
            b,
            t_q,
            m_kv,
            h,
            hd,
            &mut cross_attn_bhsd,
            &mut cross_lse,
        )?;
        let mut cross_attn_bshd = vec![0.0f32; qn];
        bhsd_to_bshd(&cross_attn_bhsd, b, t_q, h, hd, &mut cross_attn_bshd);
        let mut cross_o = vec![0.0f32; qn];
        linear_fwd(
            backend,
            &cross_attn_bshd,
            &self.cross_o_proj,
            q_rows,
            &mut cross_o,
        )?;
        let mut x_after_cross = x_after_self.clone();
        add_inplace(&mut x_after_cross, &cross_o);

        // 3. SwiGLU MLP
        let mut mlp_norm_out = vec![0.0f32; qn];
        let mut mlp_inv_rms = vec![0.0f32; q_rows];
        backend.rmsnorm_fwd(
            &x_after_cross,
            &self.mlp_norm.data,
            q_rows,
            d_model,
            eps,
            &mut mlp_norm_out,
            &mut mlp_inv_rms,
        )?;
        let mut gate = vec![0.0f32; q_rows * d_ff];
        let mut up = vec![0.0f32; q_rows * d_ff];
        linear_fwd(backend, &mlp_norm_out, &self.gate_proj, q_rows, &mut gate)?;
        linear_fwd(backend, &mlp_norm_out, &self.up_proj, q_rows, &mut up)?;
        let mut swiglu_out = vec![0.0f32; q_rows * d_ff];
        backend.swiglu_fwd(&gate, &up, &mut swiglu_out)?;
        let mut mlp_out = vec![0.0f32; qn];
        linear_fwd(backend, &swiglu_out, &self.down_proj, q_rows, &mut mlp_out)?;
        let mut x_out = x_after_cross.clone();
        add_inplace(&mut x_out, &mlp_out);

        Ok((
            x_out,
            CrossDecoderCache {
                x_in: x_in.to_vec(),
                self_norm_out,
                self_inv_rms,
                self_q_rot,
                self_k_rot,
                self_v_bhsd,
                self_attn_bhsd,
                self_lse,
                self_attn_bshd,
                x_after_self,
                cross_norm_out,
                cross_inv_rms,
                cross_q_bhsd,
                cross_k_bhsd,
                cross_v_bhsd,
                cross_attn_bhsd,
                cross_lse,
                cross_attn_bshd,
                x_after_cross,
                mlp_norm_out,
                mlp_inv_rms,
                gate,
                up,
                swiglu_out,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn backward<B: Backend>(
        &mut self,
        backend: &B,
        d_x_out: &[f32],
        h_lat: &[f32],
        cache: &CrossDecoderCache,
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        d_ff: usize,
        cos_tab: &[f32],
        sin_tab: &[f32],
        d_h_lat_accum: &mut [f32],
    ) -> Result<Vec<f32>> {
        let d_model = h * hd;
        let q_rows = b * t_q;
        let kv_rows = b * m_kv;
        let qn = q_rows * d_model;
        let kvn = kv_rows * d_model;

        // 3. MLP backward
        let mut d_swiglu = vec![0.0f32; q_rows * d_ff];
        linear_bwd(
            backend,
            d_x_out,
            &cache.swiglu_out,
            &mut self.down_proj,
            q_rows,
            &mut d_swiglu,
            true,
        )?;
        let mut d_gate = vec![0.0f32; q_rows * d_ff];
        let mut d_up = vec![0.0f32; q_rows * d_ff];
        backend.swiglu_bwd(&d_swiglu, &cache.gate, &cache.up, &mut d_gate, &mut d_up)?;
        let mut d_mlp_norm_g = vec![0.0f32; qn];
        let mut d_mlp_norm_u = vec![0.0f32; qn];
        linear_bwd(
            backend,
            &d_gate,
            &cache.mlp_norm_out,
            &mut self.gate_proj,
            q_rows,
            &mut d_mlp_norm_g,
            true,
        )?;
        linear_bwd(
            backend,
            &d_up,
            &cache.mlp_norm_out,
            &mut self.up_proj,
            q_rows,
            &mut d_mlp_norm_u,
            true,
        )?;
        add_inplace(&mut d_mlp_norm_g, &d_mlp_norm_u);

        let mut d_x_after_cross = vec![0.0f32; qn];
        backend.rmsnorm_bwd(
            &d_mlp_norm_g,
            &cache.x_after_cross,
            &self.mlp_norm.data,
            &cache.mlp_inv_rms,
            q_rows,
            d_model,
            &mut d_x_after_cross,
            &mut self.mlp_norm.grad,
        )?;
        add_inplace(&mut d_x_after_cross, d_x_out);

        // 2. Cross-Attention backward
        let mut d_cross_attn_bshd = vec![0.0f32; qn];
        linear_bwd(
            backend,
            &d_x_after_cross,
            &cache.cross_attn_bshd,
            &mut self.cross_o_proj,
            q_rows,
            &mut d_cross_attn_bshd,
            true,
        )?;
        let mut d_cross_attn_bhsd = vec![0.0f32; qn];
        bshd_to_bhsd(&d_cross_attn_bshd, b, t_q, h, hd, &mut d_cross_attn_bhsd);
        let mut d_cq_bhsd = vec![0.0f32; qn];
        let mut d_ck_bhsd = vec![0.0f32; kvn];
        let mut d_cv_bhsd = vec![0.0f32; kvn];
        backend.cross_attn_bwd(
            &d_cross_attn_bhsd,
            &cache.cross_q_bhsd,
            &cache.cross_k_bhsd,
            &cache.cross_v_bhsd,
            &cache.cross_attn_bhsd,
            &cache.cross_lse,
            b,
            t_q,
            m_kv,
            h,
            hd,
            &mut d_cq_bhsd,
            &mut d_ck_bhsd,
            &mut d_cv_bhsd,
        )?;
        let mut d_cq = vec![0.0f32; qn];
        let mut d_ck = vec![0.0f32; kvn];
        let mut d_cv = vec![0.0f32; kvn];
        bhsd_to_bshd(&d_cq_bhsd, b, t_q, h, hd, &mut d_cq);
        bhsd_to_bshd(&d_ck_bhsd, b, m_kv, h, hd, &mut d_ck);
        bhsd_to_bshd(&d_cv_bhsd, b, m_kv, h, hd, &mut d_cv);

        let mut d_cross_norm = vec![0.0f32; qn];
        linear_bwd(
            backend,
            &d_cq,
            &cache.cross_norm_out,
            &mut self.cross_q_proj,
            q_rows,
            &mut d_cross_norm,
            true,
        )?;
        let mut d_hlat_k = vec![0.0f32; kvn];
        let mut d_hlat_v = vec![0.0f32; kvn];
        linear_bwd(
            backend,
            &d_ck,
            h_lat,
            &mut self.cross_k_proj,
            kv_rows,
            &mut d_hlat_k,
            true,
        )?;
        linear_bwd(
            backend,
            &d_cv,
            h_lat,
            &mut self.cross_v_proj,
            kv_rows,
            &mut d_hlat_v,
            true,
        )?;
        add_inplace(d_h_lat_accum, &d_hlat_k);
        add_inplace(d_h_lat_accum, &d_hlat_v);

        let mut d_x_after_self = vec![0.0f32; qn];
        backend.rmsnorm_bwd(
            &d_cross_norm,
            &cache.x_after_self,
            &self.cross_attn_norm.data,
            &cache.cross_inv_rms,
            q_rows,
            d_model,
            &mut d_x_after_self,
            &mut self.cross_attn_norm.grad,
        )?;
        add_inplace(&mut d_x_after_self, &d_x_after_cross);

        // 1. Self-Attention backward
        let mut d_self_attn_bshd = vec![0.0f32; qn];
        linear_bwd(
            backend,
            &d_x_after_self,
            &cache.self_attn_bshd,
            &mut self.self_o_proj,
            q_rows,
            &mut d_self_attn_bshd,
            true,
        )?;
        let mut d_self_attn_bhsd = vec![0.0f32; qn];
        bshd_to_bhsd(&d_self_attn_bshd, b, t_q, h, hd, &mut d_self_attn_bhsd);
        let mut d_sq_bhsd = vec![0.0f32; qn];
        let mut d_sk_bhsd = vec![0.0f32; qn];
        let mut d_sv_bhsd = vec![0.0f32; qn];
        backend.attn_prefill_bwd(
            &d_self_attn_bhsd,
            &cache.self_q_rot,
            &cache.self_k_rot,
            &cache.self_v_bhsd,
            &cache.self_attn_bhsd,
            &cache.self_lse,
            b,
            t_q,
            h,
            hd,
            true,
            None,
            &mut d_sq_bhsd,
            &mut d_sk_bhsd,
            &mut d_sv_bhsd,
        )?;
        let pos_offsets = vec![0usize; b];
        backend.rope_inplace_bwd(
            &mut d_sq_bhsd,
            cos_tab,
            sin_tab,
            &pos_offsets,
            b,
            t_q,
            h,
            hd,
        )?;
        backend.rope_inplace_bwd(
            &mut d_sk_bhsd,
            cos_tab,
            sin_tab,
            &pos_offsets,
            b,
            t_q,
            h,
            hd,
        )?;
        let mut d_sq = vec![0.0f32; qn];
        let mut d_sk = vec![0.0f32; qn];
        let mut d_sv = vec![0.0f32; qn];
        bhsd_to_bshd(&d_sq_bhsd, b, t_q, h, hd, &mut d_sq);
        bhsd_to_bshd(&d_sk_bhsd, b, t_q, h, hd, &mut d_sk);
        bhsd_to_bshd(&d_sv_bhsd, b, t_q, h, hd, &mut d_sv);

        let mut d_sn_q = vec![0.0f32; qn];
        let mut d_sn_k = vec![0.0f32; qn];
        let mut d_sn_v = vec![0.0f32; qn];
        linear_bwd(
            backend,
            &d_sq,
            &cache.self_norm_out,
            &mut self.self_q_proj,
            q_rows,
            &mut d_sn_q,
            true,
        )?;
        linear_bwd(
            backend,
            &d_sk,
            &cache.self_norm_out,
            &mut self.self_k_proj,
            q_rows,
            &mut d_sn_k,
            true,
        )?;
        linear_bwd(
            backend,
            &d_sv,
            &cache.self_norm_out,
            &mut self.self_v_proj,
            q_rows,
            &mut d_sn_v,
            true,
        )?;
        add_inplace(&mut d_sn_q, &d_sn_k);
        add_inplace(&mut d_sn_q, &d_sn_v);

        let mut d_x_in = vec![0.0f32; qn];
        backend.rmsnorm_bwd(
            &d_sn_q,
            &cache.x_in,
            &self.self_attn_norm.data,
            &cache.self_inv_rms,
            q_rows,
            d_model,
            &mut d_x_in,
            &mut self.self_attn_norm.grad,
        )?;
        add_inplace(&mut d_x_in, &d_x_after_self);
        Ok(d_x_in)
    }
}

/// Context-conditioned `DualTalker` matching `jepa_lab.model.dual_talker.DualTalker`.
#[derive(Debug, Clone)]
pub struct DualTalker {
    pub cfg: ModelConfig,
    pub tok_emb: Param,
    pub(crate) enc_blocks: Vec<TransformerBlock>,
    pub enc_norm_weight: Param,
    pub(crate) decoder_blocks: Vec<CrossDecoderBlock>,
    pub norm_f_weight: Param,
    /// `None` when `cfg.tie_embeddings == true` (shared directly with `tok_emb`).
    pub lm_head: Option<Param>,
    /// `None` when `cfg.step_max_k == 0`.
    pub step_slot_emb: Option<Param>,
    enc_rope_max_len: usize,
    enc_rope_cos: Vec<f32>,
    enc_rope_sin: Vec<f32>,
    dec_rope_max_len: usize,
    dec_rope_cos: Vec<f32>,
    dec_rope_sin: Vec<f32>,
}

impl DualTalker {
    pub fn new(cfg: &ModelConfig, rng: &mut ChaCha20Rng) -> Result<Self> {
        cfg.validate()?;
        let std = 0.02f32;
        let enc_resid_std = std / (2.0f64 * cfg.dual_enc_layers as f64).sqrt() as f32;
        let dec_resid_std = std / (2.0f64 * cfg.dual_dec_layers as f64).sqrt() as f32;
        let head_dim = cfg.d_model / cfg.n_heads;

        let tok_emb = Param::normal(
            "tok_emb.weight",
            vec![cfg.vocab_size, cfg.d_model],
            std,
            rng,
        )?;

        let mut enc_blocks = Vec::with_capacity(cfg.dual_enc_layers);
        for i in 0..cfg.dual_enc_layers {
            enc_blocks.push(TransformerBlock::new(
                &format!("latent_encoder.blocks.{i}"),
                cfg.d_model,
                cfg.d_ff,
                enc_resid_std,
                rng,
            )?);
        }
        let enc_norm_weight = Param::ones("latent_encoder.norm.weight", vec![cfg.d_model])?;

        let mut decoder_blocks = Vec::with_capacity(cfg.dual_dec_layers);
        for i in 0..cfg.dual_dec_layers {
            decoder_blocks.push(CrossDecoderBlock::new(
                i,
                cfg.d_model,
                cfg.d_ff,
                dec_resid_std,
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

        let enc_rope_max_len = cfg.ctx_len.max(cfg.latent_steps);
        let (enc_rope_cos, enc_rope_sin) =
            build_rope_tables(enc_rope_max_len, head_dim, cfg.rope_theta as f32);
        let dec_rope_max_len = cfg.ctx_len;
        let (dec_rope_cos, dec_rope_sin) =
            build_rope_tables(dec_rope_max_len, head_dim, cfg.rope_theta as f32);
        let step_slot_emb = if cfg.step_max_k > 0 {
            Some(Param::normal(
                "step_slot_emb.weight",
                vec![cfg.step_max_k, cfg.d_model],
                std,
                rng,
            )?)
        } else {
            None
        };

        Ok(Self {
            cfg: cfg.clone(),
            tok_emb,
            enc_blocks,
            enc_norm_weight,
            decoder_blocks,
            norm_f_weight,
            lm_head,
            step_slot_emb,
            enc_rope_max_len,
            enc_rope_cos,
            enc_rope_sin,
            dec_rope_max_len,
            dec_rope_cos,
            dec_rope_sin,
        })
    }

    fn all_params(&self) -> Vec<&Param> {
        let mut out = Vec::with_capacity(
            1 + self.enc_blocks.len() * 9 + 1 + self.decoder_blocks.len() * 14 + 3,
        );
        out.push(&self.tok_emb);
        for blk in &self.enc_blocks {
            out.extend_from_slice(&blk.params());
        }
        out.push(&self.enc_norm_weight);
        for blk in &self.decoder_blocks {
            out.extend_from_slice(&blk.params());
        }
        out.push(&self.norm_f_weight);
        if let Some(ref lh) = self.lm_head {
            out.push(lh);
        }
        if let Some(ref se) = self.step_slot_emb {
            out.push(se);
        }
        out
    }

    fn all_params_mut(&mut self) -> Vec<&mut Param> {
        let mut out = Vec::with_capacity(
            1 + self.enc_blocks.len() * 9 + 1 + self.decoder_blocks.len() * 14 + 3,
        );
        out.push(&mut self.tok_emb);
        for blk in &mut self.enc_blocks {
            out.extend(blk.params_mut());
        }
        out.push(&mut self.enc_norm_weight);
        for blk in &mut self.decoder_blocks {
            out.extend(blk.params_mut());
        }
        out.push(&mut self.norm_f_weight);
        if let Some(ref mut lh) = self.lm_head {
            out.push(lh);
        }
        if let Some(ref mut se) = self.step_slot_emb {
            out.push(se);
        }
        out
    }

    pub fn zero_grad(&mut self) {
        for p in self.all_params_mut() {
            p.zero_grad();
        }
    }

    /// Unique trainable parameters (matches PyTorch `named_parameters()`: `tok_emb.weight` once when tied).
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

    /// Export safetensors matching `safetensors.torch.save_model` alphabetical dedup rule:
    /// when `tie_embeddings == true`, writes `lm_head.weight` and OMITS `tok_emb.weight`.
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

    pub fn load_safetensors(&mut self, state: &BTreeMap<String, TensorData>) -> Result<()> {
        let mut normalized = state.clone();
        if self.cfg.tie_embeddings {
            restore_tied_tok_emb(&mut normalized);
            // After restoring tok_emb.weight, ignore the deduplicated lm_head.weight alias.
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
        check_exact_keys("DualTalker", &expected_refs, &normalized)?;
        for p in self.all_params_mut() {
            let td = normalized
                .get(&p.name)
                .ok_or_else(|| AppError::Format(format!("missing key '{}'", p.name)))?;
            p.load_from_tensor(td)?;
        }
        Ok(())
    }

    /// Warm-start `tok_emb`/`lm_head`, `norm_f`, and the first `dual_dec_layers` blocks
    /// from a Phase-1 state dict (handles deduplicated `lm_head.weight`).
    /// Returns `(loaded_keys, skipped_keys)`.
    pub fn load_warm_start_from_reasoner(
        &mut self,
        p1_state: &BTreeMap<String, TensorData>,
    ) -> Result<(Vec<String>, Vec<String>)> {
        let mut loaded = Vec::new();
        let mut skipped = Vec::new();

        let use_lm_head_as_emb = self.cfg.tie_embeddings
            && !p1_state.contains_key("tok_emb.weight")
            && p1_state.contains_key("lm_head.weight");

        for (key, src) in p1_state {
            let dst_opt: Option<&mut Param> = if key == "tok_emb.weight" {
                Some(&mut self.tok_emb)
            } else if key == "lm_head.weight" {
                if let Some(ref mut lh) = self.lm_head {
                    Some(lh)
                } else if use_lm_head_as_emb {
                    Some(&mut self.tok_emb)
                } else {
                    None
                }
            } else if key == "norm_f.weight" {
                Some(&mut self.norm_f_weight)
            } else if let Some(rest) = key.strip_prefix("blocks.") {
                if let Some((idx_str, suffix)) = rest.split_once('.') {
                    if let Ok(idx) = idx_str.parse::<usize>() {
                        if let Some(blk) = self.decoder_blocks.get_mut(idx) {
                            match suffix {
                                "attn_norm.weight" => Some(&mut blk.self_attn_norm),
                                "attn.q_proj.weight" => Some(&mut blk.self_q_proj),
                                "attn.k_proj.weight" => Some(&mut blk.self_k_proj),
                                "attn.v_proj.weight" => Some(&mut blk.self_v_proj),
                                "attn.o_proj.weight" => Some(&mut blk.self_o_proj),
                                "mlp_norm.weight" => Some(&mut blk.mlp_norm),
                                "mlp.gate_proj.weight" => Some(&mut blk.gate_proj),
                                "mlp.up_proj.weight" => Some(&mut blk.up_proj),
                                "mlp.down_proj.weight" => Some(&mut blk.down_proj),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(dst) = dst_opt {
                if src.shape == dst.shape {
                    dst.data = src.to_f32_vec()?;
                    dst.grad.fill(0.0);
                    loaded.push(key.clone());
                    continue;
                }
            }
            skipped.push(key.clone());
        }
        Ok((loaded, skipped))
    }

    /// Inference-only forward pass returning `[B, T, V]` logits.
    pub fn forward<B: Backend>(
        &self,
        backend: &B,
        ctx_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        latents: &[f32],
        m_steps: usize,
    ) -> Result<Vec<f32>> {
        let d_model = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let q_rows = batch_size * seq_len;
        let kv_rows = batch_size * m_steps;
        if ctx_ids.len() != q_rows {
            return Err(AppError::ShapeMismatch {
                name: "DualTalker::forward.ctx_ids".to_string(),
                expected: vec![batch_size, seq_len],
                got: vec![ctx_ids.len()],
            });
        }
        if latents.len() != kv_rows * d_model {
            return Err(AppError::ShapeMismatch {
                name: "DualTalker::forward.latents".to_string(),
                expected: vec![batch_size, m_steps, d_model],
                got: vec![latents.len()],
            });
        }

        let mut x = vec![0.0f32; q_rows * d_model];
        backend.embedding_fwd(&self.tok_emb.data, ctx_ids, d_model, &mut x)?;

        let mut enc_scratch = None;
        let (enc_cos, enc_sin) = get_rope_tables(
            self.enc_rope_max_len,
            &self.enc_rope_cos,
            &self.enc_rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            m_steps,
            &mut enc_scratch,
        );
        let mut h_lat = latents.to_vec();
        for blk in &self.enc_blocks {
            let (next, _) = blk.forward_prefill(
                backend,
                &h_lat,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                self.cfg.norm_eps as f32,
                false,
                None,
                enc_cos,
                enc_sin,
                0,
                None,
                None,
                None,
                false,
                None,
            )?;
            h_lat = next;
        }
        let mut h_lat_norm = vec![0.0f32; kv_rows * d_model];
        let mut enc_inv_rms = vec![0.0f32; kv_rows];
        backend.rmsnorm_fwd(
            &h_lat,
            &self.enc_norm_weight.data,
            kv_rows,
            d_model,
            self.cfg.norm_eps as f32,
            &mut h_lat_norm,
            &mut enc_inv_rms,
        )?;

        let mut dec_scratch = None;
        let (dec_cos, dec_sin) = get_rope_tables(
            self.dec_rope_max_len,
            &self.dec_rope_cos,
            &self.dec_rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            seq_len,
            &mut dec_scratch,
        );
        for blk in &self.decoder_blocks {
            let (next, _) = blk.forward(
                backend,
                &x,
                &h_lat_norm,
                batch_size,
                seq_len,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                self.cfg.norm_eps as f32,
                dec_cos,
                dec_sin,
            )?;
            x = next;
        }

        let mut norm_out = vec![0.0f32; q_rows * d_model];
        let mut inv_rms = vec![0.0f32; q_rows];
        backend.rmsnorm_fwd(
            &x,
            &self.norm_f_weight.data,
            q_rows,
            d_model,
            self.cfg.norm_eps as f32,
            &mut norm_out,
            &mut inv_rms,
        )?;
        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        let mut logits = vec![0.0f32; q_rows * self.cfg.vocab_size];
        linear_fwd(backend, &norm_out, head_w, q_rows, &mut logits)?;
        Ok(logits)
    }

    /// Forward + backward pass with row+token `context_dropout_p` on `prompt_mask`,
    /// optional `label_smoothing` (applied only when `training == true`), and optional `d_latents_opt`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_bwd<B: Backend>(
        &mut self,
        backend: &B,
        ctx_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        latents: &[f32],
        m_steps: usize,
        targets: &[i32],
        prompt_mask: Option<&[bool]>,
        context_dropout_p: f32,
        label_smoothing: f32,
        training: bool,
        d_latents_opt: Option<&mut [f32]>,
        rng: Option<&mut ChaCha20Rng>,
    ) -> Result<TalkerOutput> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let q_rows = batch_size * seq_len;
        let kv_rows = batch_size * m_steps;

        if ctx_ids.len() != q_rows || targets.len() != q_rows {
            return Err(AppError::ShapeMismatch {
                name: "DualTalker::forward_bwd.ctx_ids/targets".to_string(),
                expected: vec![batch_size, seq_len],
                got: vec![ctx_ids.len(), targets.len()],
            });
        }
        if latents.len() != kv_rows * d_model {
            return Err(AppError::ShapeMismatch {
                name: "DualTalker::forward_bwd.latents".to_string(),
                expected: vec![batch_size, m_steps, d_model],
                got: vec![latents.len()],
            });
        }
        if let Some(pm) = prompt_mask {
            if pm.len() != q_rows {
                return Err(AppError::ShapeMismatch {
                    name: "DualTalker::forward_bwd.prompt_mask".to_string(),
                    expected: vec![batch_size, seq_len],
                    got: vec![pm.len()],
                });
            }
        }
        if !context_dropout_p.is_finite() || !(0.0..1.0).contains(&context_dropout_p) {
            return Err(AppError::InvalidInput(format!(
                "context_dropout_p must be in [0, 1), got {context_dropout_p}"
            )));
        }
        if !label_smoothing.is_finite() || !(0.0..1.0).contains(&label_smoothing) {
            return Err(AppError::InvalidInput(format!(
                "label_smoothing must be in [0, 1), got {label_smoothing}"
            )));
        }
        if let Some(ref dl) = d_latents_opt {
            if dl.len() != kv_rows * d_model {
                return Err(AppError::ShapeMismatch {
                    name: "DualTalker::forward_bwd.d_latents".to_string(),
                    expected: vec![batch_size, m_steps, d_model],
                    got: vec![dl.len()],
                });
            }
        }

        // 1. Token embeddings + row & token context dropout on prompt_mask (matching dual_talker.py:259-271)
        let mut x = vec![0.0f32; q_rows * d_model];
        backend.embedding_fwd(&self.tok_emb.data, ctx_ids, d_model, &mut x)?;
        let mut drop_mask = vec![false; q_rows];
        if training && context_dropout_p > 0.0 {
            let r = rng.ok_or_else(|| {
                AppError::InvalidInput(
                    "DualTalker requires RNG when training=true and context_dropout_p > 0"
                        .to_string(),
                )
            })?;
            let row_drop: Vec<bool> = (0..batch_size)
                .map(|_| r.next_f32() < context_dropout_p)
                .collect();
            for (bi, &is_row_dropped) in row_drop.iter().enumerate().take(batch_size) {
                for ti in 0..seq_len {
                    let idx = bi * seq_len + ti;
                    let eligible = match prompt_mask {
                        Some(pm) => pm[idx],
                        None => targets[idx] == -100,
                    };
                    let tok_drop = r.next_f32() < context_dropout_p;
                    if eligible && (is_row_dropped || tok_drop) {
                        drop_mask[idx] = true;
                        x[idx * d_model..(idx + 1) * d_model].fill(0.0);
                    }
                }
            }
        }

        // 2. Bidirectional LatentEncoder with RoPE
        let mut enc_scratch = None;
        let (enc_cos, enc_sin) = get_rope_tables(
            self.enc_rope_max_len,
            &self.enc_rope_cos,
            &self.enc_rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            m_steps,
            &mut enc_scratch,
        );
        let mut h_lat = latents.to_vec();
        let mut enc_caches = Vec::with_capacity(self.enc_blocks.len());
        for blk in &self.enc_blocks {
            let (next, bc) = blk.forward_prefill(
                backend,
                &h_lat,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                false,
                None,
                enc_cos,
                enc_sin,
                0,
                None,
                None,
                None,
                training,
                None,
            )?;
            h_lat = next;
            enc_caches.push(bc);
        }
        let mut h_lat_norm = vec![0.0f32; kv_rows * d_model];
        let mut enc_inv_rms = vec![0.0f32; kv_rows];
        backend.rmsnorm_fwd(
            &h_lat,
            &self.enc_norm_weight.data,
            kv_rows,
            d_model,
            eps,
            &mut h_lat_norm,
            &mut enc_inv_rms,
        )?;

        // 3. Causal Cross-Attention Decoder
        let mut dec_scratch = None;
        let (dec_cos, dec_sin) = get_rope_tables(
            self.dec_rope_max_len,
            &self.dec_rope_cos,
            &self.dec_rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            seq_len,
            &mut dec_scratch,
        );
        let mut dec_caches = Vec::with_capacity(self.decoder_blocks.len());
        for blk in &self.decoder_blocks {
            let (next, bc) = blk.forward(
                backend,
                &x,
                &h_lat_norm,
                batch_size,
                seq_len,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                dec_cos,
                dec_sin,
            )?;
            x = next;
            dec_caches.push(bc);
        }

        let mut norm_out = vec![0.0f32; q_rows * d_model];
        let mut norm_inv_rms = vec![0.0f32; q_rows];
        backend.rmsnorm_fwd(
            &x,
            &self.norm_f_weight.data,
            q_rows,
            d_model,
            eps,
            &mut norm_out,
            &mut norm_inv_rms,
        )?;
        let mut logits = vec![0.0f32; q_rows * vocab];
        {
            let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
            linear_fwd(backend, &norm_out, head_w, q_rows, &mut logits)?;
        }

        let effective_ls = if training { label_smoothing } else { 0.0 };
        let (loss, valid_tokens, d_logits) = chunked_cross_entropy_fwd_bwd(
            &logits,
            targets,
            vocab,
            effective_ls,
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

        // 4. Backward pass
        let mut d_norm_out = vec![0.0f32; q_rows * d_model];
        if let Some(ref mut lh) = self.lm_head {
            linear_bwd(
                backend,
                &d_logits,
                &norm_out,
                lh,
                q_rows,
                &mut d_norm_out,
                true,
            )?;
        } else {
            linear_bwd(
                backend,
                &d_logits,
                &norm_out,
                &mut self.tok_emb,
                q_rows,
                &mut d_norm_out,
                true,
            )?;
        }

        let mut d_x = vec![0.0f32; q_rows * d_model];
        backend.rmsnorm_bwd(
            &d_norm_out,
            &x,
            &self.norm_f_weight.data,
            &norm_inv_rms,
            q_rows,
            d_model,
            &mut d_x,
            &mut self.norm_f_weight.grad,
        )?;

        let mut d_h_lat_norm = vec![0.0f32; kv_rows * d_model];
        for layer_idx in (0..self.decoder_blocks.len()).rev() {
            d_x = self.decoder_blocks[layer_idx].backward(
                backend,
                &d_x,
                &h_lat_norm,
                &dec_caches[layer_idx],
                batch_size,
                seq_len,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                dec_cos,
                dec_sin,
                &mut d_h_lat_norm,
            )?;
        }

        // Embedding backward (masked to 0 where context dropout zeroed x)
        for (idx, &dropped) in drop_mask.iter().enumerate() {
            if dropped {
                d_x[idx * d_model..(idx + 1) * d_model].fill(0.0);
            }
        }
        backend.embedding_bwd(&d_x, ctx_ids, d_model, &mut self.tok_emb.grad)?;

        // LatentEncoder backward
        let mut d_h_lat = vec![0.0f32; kv_rows * d_model];
        backend.rmsnorm_bwd(
            &d_h_lat_norm,
            &h_lat,
            &self.enc_norm_weight.data,
            &enc_inv_rms,
            kv_rows,
            d_model,
            &mut d_h_lat,
            &mut self.enc_norm_weight.grad,
        )?;

        for layer_idx in (0..self.enc_blocks.len()).rev() {
            d_h_lat = self.enc_blocks[layer_idx].backward_prefill(
                backend,
                &d_h_lat,
                &enc_caches[layer_idx],
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                false,
                None,
                enc_cos,
                enc_sin,
                None,
                None,
                true,
                None,
            )?;
        }

        if let Some(dl) = d_latents_opt {
            dl.copy_from_slice(&d_h_lat);
        }

        Ok(TalkerOutput {
            logits,
            loss,
            valid_tokens,
        })
    }

    /// Dedicated read-only parity trace forward+backward pass with `context_dropout_p = 0.0`.
    /// Returns `(stages, TalkerOutput)` with `enc_out`, `dec_blocks.{i}.post_attn`,
    /// `dec_blocks.{i}.post_cross_attn`, `dec_blocks.{i}.post_mlp`, `logits`, `loss`.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_forward_bwd<B: Backend>(
        &mut self,
        backend: &B,
        ctx_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        latents: &[f32],
        m_steps: usize,
        targets: &[i32],
        label_smoothing: f32,
        training: bool,
        d_latents_opt: Option<&mut [f32]>,
    ) -> Result<(super::NamedTraceStages, TalkerOutput)> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let q_rows = batch_size * seq_len;
        let kv_rows = batch_size * m_steps;
        let mut stages: Vec<(String, Vec<f32>)> =
            Vec::with_capacity(3 + self.decoder_blocks.len() * 3);

        let mut x = vec![0.0f32; q_rows * d_model];
        backend.embedding_fwd(&self.tok_emb.data, ctx_ids, d_model, &mut x)?;

        let mut enc_scratch = None;
        let (enc_cos, enc_sin) = get_rope_tables(
            self.enc_rope_max_len,
            &self.enc_rope_cos,
            &self.enc_rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            m_steps,
            &mut enc_scratch,
        );
        let mut h_lat = latents.to_vec();
        let mut enc_caches = Vec::with_capacity(self.enc_blocks.len());
        for blk in &self.enc_blocks {
            let (next, bc) = blk.forward_prefill(
                backend,
                &h_lat,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                false,
                None,
                enc_cos,
                enc_sin,
                0,
                None,
                None,
                None,
                training,
                None,
            )?;
            h_lat = next;
            enc_caches.push(bc);
        }
        let mut h_lat_norm = vec![0.0f32; kv_rows * d_model];
        let mut enc_inv_rms = vec![0.0f32; kv_rows];
        backend.rmsnorm_fwd(
            &h_lat,
            &self.enc_norm_weight.data,
            kv_rows,
            d_model,
            eps,
            &mut h_lat_norm,
            &mut enc_inv_rms,
        )?;
        stages.push(("enc_out".to_string(), h_lat_norm.clone()));

        let mut dec_scratch = None;
        let (dec_cos, dec_sin) = get_rope_tables(
            self.dec_rope_max_len,
            &self.dec_rope_cos,
            &self.dec_rope_sin,
            hd,
            self.cfg.rope_theta as f32,
            seq_len,
            &mut dec_scratch,
        );
        let mut dec_caches = Vec::with_capacity(self.decoder_blocks.len());
        for (i, blk) in self.decoder_blocks.iter().enumerate() {
            let (next, bc) = blk.forward(
                backend,
                &x,
                &h_lat_norm,
                batch_size,
                seq_len,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                dec_cos,
                dec_sin,
            )?;
            stages.push((format!("dec_blocks.{i}.post_attn"), bc.x_after_self.clone()));
            stages.push((
                format!("dec_blocks.{i}.post_cross_attn"),
                bc.x_after_cross.clone(),
            ));
            stages.push((format!("dec_blocks.{i}.post_mlp"), next.clone()));
            x = next;
            dec_caches.push(bc);
        }

        let mut norm_out = vec![0.0f32; q_rows * d_model];
        let mut norm_inv_rms = vec![0.0f32; q_rows];
        backend.rmsnorm_fwd(
            &x,
            &self.norm_f_weight.data,
            q_rows,
            d_model,
            eps,
            &mut norm_out,
            &mut norm_inv_rms,
        )?;
        let mut logits = vec![0.0f32; q_rows * vocab];
        {
            let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
            linear_fwd(backend, &norm_out, head_w, q_rows, &mut logits)?;
        }
        stages.push(("logits".to_string(), logits.clone()));

        let effective_ls = if training { label_smoothing } else { 0.0 };
        let (loss, valid_tokens, d_logits) = chunked_cross_entropy_fwd_bwd(
            &logits,
            targets,
            vocab,
            effective_ls,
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

        let mut d_norm_out = vec![0.0f32; q_rows * d_model];
        if let Some(ref mut lh) = self.lm_head {
            linear_bwd(
                backend,
                &d_logits,
                &norm_out,
                lh,
                q_rows,
                &mut d_norm_out,
                true,
            )?;
        } else {
            linear_bwd(
                backend,
                &d_logits,
                &norm_out,
                &mut self.tok_emb,
                q_rows,
                &mut d_norm_out,
                true,
            )?;
        }

        let mut d_x = vec![0.0f32; q_rows * d_model];
        backend.rmsnorm_bwd(
            &d_norm_out,
            &x,
            &self.norm_f_weight.data,
            &norm_inv_rms,
            q_rows,
            d_model,
            &mut d_x,
            &mut self.norm_f_weight.grad,
        )?;

        let mut d_h_lat_norm = vec![0.0f32; kv_rows * d_model];
        for layer_idx in (0..self.decoder_blocks.len()).rev() {
            d_x = self.decoder_blocks[layer_idx].backward(
                backend,
                &d_x,
                &h_lat_norm,
                &dec_caches[layer_idx],
                batch_size,
                seq_len,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                dec_cos,
                dec_sin,
                &mut d_h_lat_norm,
            )?;
        }
        backend.embedding_bwd(&d_x, ctx_ids, d_model, &mut self.tok_emb.grad)?;

        let mut d_h_lat = vec![0.0f32; kv_rows * d_model];
        backend.rmsnorm_bwd(
            &d_h_lat_norm,
            &h_lat,
            &self.enc_norm_weight.data,
            &enc_inv_rms,
            kv_rows,
            d_model,
            &mut d_h_lat,
            &mut self.enc_norm_weight.grad,
        )?;

        for layer_idx in (0..self.enc_blocks.len()).rev() {
            d_h_lat = self.enc_blocks[layer_idx].backward_prefill(
                backend,
                &d_h_lat,
                &enc_caches[layer_idx],
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                false,
                None,
                enc_cos,
                enc_sin,
                None,
                None,
                true,
                None,
            )?;
        }

        if let Some(dl) = d_latents_opt {
            dl.copy_from_slice(&d_h_lat);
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
