#[cfg(feature = "cuda")]
pub mod cuda_model;
pub mod dual_talker;
pub mod lora;
pub mod mono_talker;
pub mod phase1;
pub mod reasoner;
pub mod step_heads;

pub use dual_talker::DualTalker;
pub use lora::{LoRAAdapter, LoRALinear};
pub use mono_talker::MonoTalker;
pub use phase1::ReasonerPhase1;
pub use reasoner::{JEPAReasoner, RolloutCache, RolloutOutput};
pub use step_heads::{HaltingCache, InvDynCache, InvDynLabels, StepHeads, is_v4_step_head_param};

use std::collections::{BTreeMap, BTreeSet};

use crate::backend::{Backend, build_rope_tables, checked_numel};
use crate::error::{AppError, Result};
use crate::io::safetensors::{DType, TensorData};
use crate::rng::ChaCha20Rng;

/// Borrowed parameter tuple: `(name, shape, data, grad)`.
pub type ParamGradRef<'a> = (&'a str, &'a [usize], &'a mut [f32], &'a mut [f32]);

/// Named stage trace entries `(stage_name, flattened_f32_values)` for parity inspection.
pub type NamedTraceStages = Vec<(String, Vec<f32>)>;

/// Prefix backbone trace `(embed, per_block(post_attn, post_mlp))`.
pub type PrefixLayerTrace = (Vec<f32>, Vec<(Vec<f32>, Vec<f32>)>);

/// Shared output struct for talker forward/backward passes.
#[derive(Debug, Clone)]
pub struct TalkerOutput {
    pub logits: Vec<f32>,
    pub loss: f32,
    pub valid_tokens: usize,
}

/// Host-resident FP32 parameter with paired gradient buffer.
#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    pub grad: Vec<f32>,
}

impl Param {
    pub fn zeros(name: impl Into<String>, shape: Vec<usize>) -> Result<Self> {
        let name = name.into();
        let n = checked_numel(&shape)?;
        Ok(Self {
            name,
            shape,
            data: vec![0.0; n],
            grad: vec![0.0; n],
        })
    }

    pub fn ones(name: impl Into<String>, shape: Vec<usize>) -> Result<Self> {
        let name = name.into();
        let n = checked_numel(&shape)?;
        Ok(Self {
            name,
            shape,
            data: vec![1.0; n],
            grad: vec![0.0; n],
        })
    }

    pub fn normal(
        name: impl Into<String>,
        shape: Vec<usize>,
        std: f32,
        rng: &mut ChaCha20Rng,
    ) -> Result<Self> {
        let name = name.into();
        let n = checked_numel(&shape)?;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(rng.next_normal_f32() * std);
        }
        Ok(Self {
            name,
            shape,
            data,
            grad: vec![0.0; n],
        })
    }

    pub fn scalar(name: impl Into<String>, value: f32) -> Self {
        Self {
            name: name.into(),
            shape: Vec::new(),
            data: vec![value],
            grad: vec![0.0],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    pub fn to_tensor_data(&self) -> Result<TensorData> {
        TensorData::from_f32(self.shape.clone(), &self.data, DType::F32)
    }

    pub fn load_from_tensor(&mut self, td: &TensorData) -> Result<()> {
        if td.shape != self.shape {
            return Err(AppError::ShapeMismatch {
                name: self.name.clone(),
                expected: self.shape.clone(),
                got: td.shape.clone(),
            });
        }
        self.data = td.to_f32_vec()?;
        self.grad.fill(0.0);
        Ok(())
    }

    pub fn linear_dims(&self) -> Result<(usize, usize)> {
        if self.shape.len() != 2 {
            return Err(AppError::ShapeMismatch {
                name: self.name.clone(),
                expected: vec![0, 0],
                got: self.shape.clone(),
            });
        }
        Ok((self.shape[0], self.shape[1]))
    }
}

pub(crate) fn check_exact_keys(
    model_name: &str,
    expected: &[&str],
    state: &BTreeMap<String, TensorData>,
) -> Result<()> {
    let expected_set: BTreeSet<&str> = expected.iter().copied().collect();
    let mut missing = Vec::new();
    for &k in &expected_set {
        if !state.contains_key(k) {
            missing.push(k);
        }
    }
    let mut unexpected = Vec::new();
    for k in state.keys() {
        if !expected_set.contains(k.as_str()) {
            unexpected.push(k.as_str());
        }
    }
    if !missing.is_empty() || !unexpected.is_empty() {
        return Err(AppError::Format(format!(
            "{model_name} state_dict mismatch: missing={missing:?}, unexpected={unexpected:?}"
        )));
    }
    Ok(())
}

pub(crate) fn compute_rms(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 1e-6;
    }
    let sum_sq: f64 = values.iter().map(|&v| (v as f64) * (v as f64)).sum();
    ((sum_sq / values.len() as f64).sqrt() as f32).max(1e-6)
}

pub(crate) fn silu_fwd(x: &[f32], out: &mut [f32]) {
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        let g = v as f64;
        let s = if g >= 0.0 {
            1.0 / (1.0 + (-g).exp())
        } else {
            let e = g.exp();
            e / (1.0 + e)
        };
        *dst = (g * s) as f32;
    }
}

pub(crate) fn silu_bwd(d_out: &[f32], x: &[f32], d_x: &mut [f32]) {
    for ((dst, &dy), &v) in d_x.iter_mut().zip(d_out.iter()).zip(x.iter()) {
        let g = v as f64;
        let s = if g >= 0.0 {
            1.0 / (1.0 + (-g).exp())
        } else {
            let e = g.exp();
            e / (1.0 + e)
        };
        let sp = s * (1.0 + g * (1.0 - s));
        *dst = ((dy as f64) * sp) as f32;
    }
}

pub(crate) fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

pub(crate) fn bshd_to_bhsd(src: &[f32], b: usize, t: usize, h: usize, hd: usize, dst: &mut [f32]) {
    let d_model = h * hd;
    for bi in 0..b {
        for ti in 0..t {
            let s_row = (bi * t + ti) * d_model;
            for hi in 0..h {
                let d_row = ((bi * h + hi) * t + ti) * hd;
                dst[d_row..d_row + hd]
                    .copy_from_slice(&src[s_row + hi * hd..s_row + (hi + 1) * hd]);
            }
        }
    }
}

pub(crate) fn bhsd_to_bshd(src: &[f32], b: usize, t: usize, h: usize, hd: usize, dst: &mut [f32]) {
    let d_model = h * hd;
    for bi in 0..b {
        for ti in 0..t {
            let d_row = (bi * t + ti) * d_model;
            for hi in 0..h {
                let s_row = ((bi * h + hi) * t + ti) * hd;
                dst[d_row + hi * hd..d_row + (hi + 1) * hd]
                    .copy_from_slice(&src[s_row..s_row + hd]);
            }
        }
    }
}

pub(crate) fn linear_fwd<B: Backend>(
    backend: &B,
    x: &[f32],
    w: &Param,
    rows: usize,
    out: &mut [f32],
) -> Result<()> {
    let (out_f, in_f) = w.linear_dims()?;
    backend.gemm_fwd(x, &w.data, out, rows, out_f, in_f, false, true)
}

pub(crate) fn linear_bwd<B: Backend>(
    backend: &B,
    d_out: &[f32],
    x: &[f32],
    w: &mut Param,
    rows: usize,
    d_x: &mut [f32],
    accum_w_grad: bool,
) -> Result<()> {
    let (out_f, in_f) = w.linear_dims()?;
    backend.gemm_fwd(d_out, &w.data, d_x, rows, in_f, out_f, false, false)?;
    if accum_w_grad && rows > 0 {
        let mut tmp_dw = vec![0.0f32; out_f * in_f];
        backend.gemm_fwd(d_out, x, &mut tmp_dw, out_f, in_f, rows, true, false)?;
        add_inplace(&mut w.grad, &tmp_dw);
    }
    Ok(())
}

/// Optional LoRA forward cache for one linear invocation.
#[derive(Debug, Clone)]
pub(crate) struct LoRALinearCache {
    pub lora_in: Vec<f32>,
    pub drop_mask: Vec<u8>,
    pub h: Vec<f32>,
    pub had_dropout: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_lora_fwd<B: Backend>(
    backend: &B,
    x: &[f32],
    w: &Param,
    rows: usize,
    out: &mut [f32],
    lora: Option<&LoRALinear>,
    training: bool,
    rng: Option<&mut ChaCha20Rng>,
) -> Result<Option<LoRALinearCache>> {
    linear_fwd(backend, x, w, rows, out)?;
    let Some(l) = lora else {
        return Ok(None);
    };
    let (out_f, in_f) = w.linear_dims()?;
    if l.in_features != in_f || l.out_features != out_f {
        return Err(AppError::ShapeMismatch {
            name: l.target_name.clone(),
            expected: vec![out_f, in_f],
            got: vec![l.out_features, l.in_features],
        });
    }
    let mut lora_in = vec![0.0f32; rows * in_f];
    let mut drop_mask = Vec::new();
    let had_dropout = training && l.dropout > 0.0;
    if had_dropout {
        let r = rng.ok_or_else(|| {
            AppError::InvalidInput(format!(
                "LoRA '{}' requires RNG when training=true and dropout={} > 0",
                l.target_name, l.dropout
            ))
        })?;
        drop_mask.resize(rows * in_f, 0);
        backend.dropout_fwd(x, l.dropout, &mut drop_mask, &mut lora_in, r)?;
    } else {
        lora_in.copy_from_slice(x);
    }

    let mut h = vec![0.0f32; rows * l.rank];
    backend.gemm_fwd(
        &lora_in,
        &l.lora_a.data,
        &mut h,
        rows,
        l.rank,
        in_f,
        false,
        true,
    )?;
    let mut delta = vec![0.0f32; rows * out_f];
    backend.gemm_fwd(
        &h,
        &l.lora_b.data,
        &mut delta,
        rows,
        out_f,
        l.rank,
        false,
        true,
    )?;
    for (o, &d) in out.iter_mut().zip(delta.iter()) {
        *o += l.scaling * d;
    }

    Ok(Some(LoRALinearCache {
        lora_in,
        drop_mask,
        h,
        had_dropout,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_lora_bwd<B: Backend>(
    backend: &B,
    d_out: &[f32],
    x: &[f32],
    w: &mut Param,
    rows: usize,
    d_x: &mut [f32],
    accum_base_grad: bool,
    lora: Option<&mut LoRALinear>,
    lora_cache: Option<&LoRALinearCache>,
) -> Result<()> {
    linear_bwd(backend, d_out, x, w, rows, d_x, accum_base_grad)?;
    let (Some(l), Some(lc)) = (lora, lora_cache) else {
        return Ok(());
    };
    let (out_f, in_f) = w.linear_dims()?;
    if rows == 0 {
        return Ok(());
    }

    let d_delta: Vec<f32> = d_out.iter().map(|&v| v * l.scaling).collect();

    // d_B += d_delta^T @ h
    let mut tmp_db = vec![0.0f32; out_f * l.rank];
    backend.gemm_fwd(
        &d_delta,
        &lc.h,
        &mut tmp_db,
        out_f,
        l.rank,
        rows,
        true,
        false,
    )?;
    add_inplace(&mut l.lora_b.grad, &tmp_db);

    // d_h = d_delta @ B
    let mut d_h = vec![0.0f32; rows * l.rank];
    backend.gemm_fwd(
        &d_delta,
        &l.lora_b.data,
        &mut d_h,
        rows,
        l.rank,
        out_f,
        false,
        false,
    )?;

    // d_A += d_h^T @ lora_in
    let mut tmp_da = vec![0.0f32; l.rank * in_f];
    backend.gemm_fwd(
        &d_h,
        &lc.lora_in,
        &mut tmp_da,
        l.rank,
        in_f,
        rows,
        true,
        false,
    )?;
    add_inplace(&mut l.lora_a.grad, &tmp_da);

    // d_lora_in = d_h @ A
    let mut d_lora_in = vec![0.0f32; rows * in_f];
    backend.gemm_fwd(
        &d_h,
        &l.lora_a.data,
        &mut d_lora_in,
        rows,
        in_f,
        l.rank,
        false,
        false,
    )?;

    if lc.had_dropout {
        let mut d_x_lora = vec![0.0f32; rows * in_f];
        backend.dropout_bwd(&d_lora_in, &lc.drop_mask, l.dropout, &mut d_x_lora)?;
        add_inplace(d_x, &d_x_lora);
    } else {
        add_inplace(d_x, &d_lora_in);
    }
    Ok(())
}

/// Resolve RoPE cos/sin tables up to `needed_len`, reusing cached tables when large enough.
pub(crate) fn get_rope_tables<'a>(
    cached_max_len: usize,
    cached_cos: &'a [f32],
    cached_sin: &'a [f32],
    head_dim: usize,
    theta: f32,
    needed_len: usize,
    scratch: &'a mut Option<(Vec<f32>, Vec<f32>)>,
) -> (&'a [f32], &'a [f32]) {
    if needed_len <= cached_max_len {
        (cached_cos, cached_sin)
    } else {
        let pair = build_rope_tables(needed_len, head_dim, theta);
        let slot = scratch.insert(pair);
        (&slot.0, &slot.1)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TransformerBlock {
    pub attn_norm: Param,
    pub q_proj: Param,
    pub k_proj: Param,
    pub v_proj: Param,
    pub o_proj: Param,
    pub mlp_norm: Param,
    pub gate_proj: Param,
    pub up_proj: Param,
    pub down_proj: Param,
}

#[derive(Debug, Clone)]
pub(crate) struct BlockPrefillCache {
    pub x_in: Vec<f32>,
    pub attn_norm_out: Vec<f32>,
    pub attn_inv_rms: Vec<f32>,
    pub q_rot: Vec<f32>,
    pub k_rot: Vec<f32>,
    pub v_bhsd: Vec<f32>,
    pub attn_out_bhsd: Vec<f32>,
    pub attn_lse: Vec<f32>,
    pub attn_out_bshd: Vec<f32>,
    pub x_mid: Vec<f32>,
    pub mlp_norm_out: Vec<f32>,
    pub mlp_inv_rms: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub swiglu_out: Vec<f32>,
    pub lora_q: Option<LoRALinearCache>,
    pub lora_k: Option<LoRALinearCache>,
    pub lora_v: Option<LoRALinearCache>,
    pub lora_o: Option<LoRALinearCache>,
}

impl TransformerBlock {
    pub fn new(
        prefix: &str,
        d_model: usize,
        d_ff: usize,
        resid_std: f32,
        rng: &mut ChaCha20Rng,
    ) -> Result<Self> {
        let std = 0.02f32;
        Ok(Self {
            attn_norm: Param::ones(format!("{prefix}.attn_norm.weight"), vec![d_model])?,
            q_proj: Param::normal(
                format!("{prefix}.attn.q_proj.weight"),
                vec![d_model, d_model],
                std,
                rng,
            )?,
            k_proj: Param::normal(
                format!("{prefix}.attn.k_proj.weight"),
                vec![d_model, d_model],
                std,
                rng,
            )?,
            v_proj: Param::normal(
                format!("{prefix}.attn.v_proj.weight"),
                vec![d_model, d_model],
                std,
                rng,
            )?,
            o_proj: Param::normal(
                format!("{prefix}.attn.o_proj.weight"),
                vec![d_model, d_model],
                resid_std,
                rng,
            )?,
            mlp_norm: Param::ones(format!("{prefix}.mlp_norm.weight"), vec![d_model])?,
            gate_proj: Param::normal(
                format!("{prefix}.mlp.gate_proj.weight"),
                vec![d_ff, d_model],
                std,
                rng,
            )?,
            up_proj: Param::normal(
                format!("{prefix}.mlp.up_proj.weight"),
                vec![d_ff, d_model],
                std,
                rng,
            )?,
            down_proj: Param::normal(
                format!("{prefix}.mlp.down_proj.weight"),
                vec![d_model, d_ff],
                resid_std,
                rng,
            )?,
        })
    }

    pub fn params(&self) -> [&Param; 9] {
        [
            &self.attn_norm,
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.mlp_norm,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ]
    }

    pub fn params_mut(&mut self) -> [&mut Param; 9] {
        [
            &mut self.attn_norm,
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.o_proj,
            &mut self.mlp_norm,
            &mut self.gate_proj,
            &mut self.up_proj,
            &mut self.down_proj,
        ]
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill<B: Backend>(
        &self,
        backend: &B,
        x_in: &[f32],
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        d_ff: usize,
        eps: f32,
        is_causal: bool,
        valid_lens: Option<&[usize]>,
        cos_tab: &[f32],
        sin_tab: &[f32],
        cache_cap: usize,
        k_cache: Option<&mut [f32]>,
        v_cache: Option<&mut [f32]>,
        lora_qkv_o: Option<(&LoRALinear, &LoRALinear, &LoRALinear, &LoRALinear)>,
        training: bool,
        mut rng: Option<&mut ChaCha20Rng>,
    ) -> Result<(Vec<f32>, BlockPrefillCache)> {
        let d_model = h * hd;
        let rows = b * t;
        let n = rows * d_model;
        let mut attn_norm_out = vec![0.0f32; n];
        let mut attn_inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            x_in,
            &self.attn_norm.data,
            rows,
            d_model,
            eps,
            &mut attn_norm_out,
            &mut attn_inv_rms,
        )?;

        let (lq, lk, lv, lo) = match lora_qkv_o {
            Some((q, k, v, o)) => (Some(q), Some(k), Some(v), Some(o)),
            None => (None, None, None, None),
        };
        let mut q_bshd = vec![0.0f32; n];
        let mut k_bshd = vec![0.0f32; n];
        let mut v_bshd_flat = vec![0.0f32; n];
        let lora_q = linear_lora_fwd(
            backend,
            &attn_norm_out,
            &self.q_proj,
            rows,
            &mut q_bshd,
            lq,
            training,
            rng.as_deref_mut(),
        )?;
        let lora_k = linear_lora_fwd(
            backend,
            &attn_norm_out,
            &self.k_proj,
            rows,
            &mut k_bshd,
            lk,
            training,
            rng.as_deref_mut(),
        )?;
        let lora_v = linear_lora_fwd(
            backend,
            &attn_norm_out,
            &self.v_proj,
            rows,
            &mut v_bshd_flat,
            lv,
            training,
            rng.as_deref_mut(),
        )?;

        let mut q_rot = vec![0.0f32; n];
        let mut k_rot = vec![0.0f32; n];
        let mut v_bhsd = vec![0.0f32; n];
        bshd_to_bhsd(&q_bshd, b, t, h, hd, &mut q_rot);
        bshd_to_bhsd(&k_bshd, b, t, h, hd, &mut k_rot);
        bshd_to_bhsd(&v_bshd_flat, b, t, h, hd, &mut v_bhsd);

        let pos_offsets = vec![0usize; b];
        backend.rope_inplace_fwd(&mut q_rot, cos_tab, sin_tab, &pos_offsets, b, t, h, hd)?;
        backend.rope_inplace_fwd(&mut k_rot, cos_tab, sin_tab, &pos_offsets, b, t, h, hd)?;

        let mut attn_out_bhsd = vec![0.0f32; n];
        let mut attn_lse = vec![0.0f32; b * h * t];
        backend.attn_prefill_fwd(
            &q_rot,
            &k_rot,
            &v_bhsd,
            b,
            t,
            h,
            hd,
            is_causal,
            valid_lens,
            cache_cap,
            k_cache,
            v_cache,
            &mut attn_out_bhsd,
            &mut attn_lse,
        )?;

        let mut attn_out_bshd = vec![0.0f32; n];
        bhsd_to_bshd(&attn_out_bhsd, b, t, h, hd, &mut attn_out_bshd);

        let mut o_proj_out = vec![0.0f32; n];
        let lora_o = linear_lora_fwd(
            backend,
            &attn_out_bshd,
            &self.o_proj,
            rows,
            &mut o_proj_out,
            lo,
            training,
            rng,
        )?;

        let mut x_mid = x_in.to_vec();
        add_inplace(&mut x_mid, &o_proj_out);

        let mut mlp_norm_out = vec![0.0f32; n];
        let mut mlp_inv_rms = vec![0.0f32; rows];
        backend.rmsnorm_fwd(
            &x_mid,
            &self.mlp_norm.data,
            rows,
            d_model,
            eps,
            &mut mlp_norm_out,
            &mut mlp_inv_rms,
        )?;

        let mut gate = vec![0.0f32; rows * d_ff];
        let mut up = vec![0.0f32; rows * d_ff];
        linear_fwd(backend, &mlp_norm_out, &self.gate_proj, rows, &mut gate)?;
        linear_fwd(backend, &mlp_norm_out, &self.up_proj, rows, &mut up)?;

        let mut swiglu_out = vec![0.0f32; rows * d_ff];
        backend.swiglu_fwd(&gate, &up, &mut swiglu_out)?;

        let mut mlp_out = vec![0.0f32; n];
        linear_fwd(backend, &swiglu_out, &self.down_proj, rows, &mut mlp_out)?;

        let mut x_out = x_mid.clone();
        add_inplace(&mut x_out, &mlp_out);

        if let Some(vl) = valid_lens {
            for (bi, &vlen) in vl.iter().enumerate() {
                if vlen < t {
                    let start = (bi * t + vlen) * d_model;
                    let end = (bi + 1) * t * d_model;
                    x_out[start..end].fill(0.0);
                }
            }
        }

        let cache = BlockPrefillCache {
            x_in: x_in.to_vec(),
            attn_norm_out,
            attn_inv_rms,
            q_rot,
            k_rot,
            v_bhsd,
            attn_out_bhsd,
            attn_lse,
            attn_out_bshd,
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
        };
        Ok((x_out, cache))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_prefill<B: Backend>(
        &mut self,
        backend: &B,
        d_x_out: &[f32],
        cache: &BlockPrefillCache,
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        d_ff: usize,
        is_causal: bool,
        valid_lens: Option<&[usize]>,
        cos_tab: &[f32],
        sin_tab: &[f32],
        extra_dk_bhsd: Option<&[f32]>,
        extra_dv_bhsd: Option<&[f32]>,
        accum_base_grad: bool,
        mut lora_qkv_o: Option<(
            &mut LoRALinear,
            &mut LoRALinear,
            &mut LoRALinear,
            &mut LoRALinear,
        )>,
    ) -> Result<Vec<f32>> {
        let d_model = h * hd;
        let rows = b * t;
        let n = rows * d_model;

        let mut d_out_masked = d_x_out.to_vec();
        if let Some(vl) = valid_lens {
            for (bi, &vlen) in vl.iter().enumerate() {
                if vlen < t {
                    let start = (bi * t + vlen) * d_model;
                    let end = (bi + 1) * t * d_model;
                    d_out_masked[start..end].fill(0.0);
                }
            }
        }

        // MLP backward
        let mut d_swiglu = vec![0.0f32; rows * d_ff];
        linear_bwd(
            backend,
            &d_out_masked,
            &cache.swiglu_out,
            &mut self.down_proj,
            rows,
            &mut d_swiglu,
            accum_base_grad,
        )?;
        let mut d_gate = vec![0.0f32; rows * d_ff];
        let mut d_up = vec![0.0f32; rows * d_ff];
        backend.swiglu_bwd(&d_swiglu, &cache.gate, &cache.up, &mut d_gate, &mut d_up)?;

        let mut d_mlp_norm_g = vec![0.0f32; n];
        let mut d_mlp_norm_u = vec![0.0f32; n];
        linear_bwd(
            backend,
            &d_gate,
            &cache.mlp_norm_out,
            &mut self.gate_proj,
            rows,
            &mut d_mlp_norm_g,
            accum_base_grad,
        )?;
        linear_bwd(
            backend,
            &d_up,
            &cache.mlp_norm_out,
            &mut self.up_proj,
            rows,
            &mut d_mlp_norm_u,
            accum_base_grad,
        )?;
        add_inplace(&mut d_mlp_norm_g, &d_mlp_norm_u);

        let mut d_x_mid = vec![0.0f32; n];
        let mut dummy_dw = if accum_base_grad {
            Vec::new()
        } else {
            vec![0.0f32; d_model]
        };
        let dw_mlp = if accum_base_grad {
            &mut self.mlp_norm.grad
        } else {
            &mut dummy_dw
        };
        backend.rmsnorm_bwd(
            &d_mlp_norm_g,
            &cache.x_mid,
            &self.mlp_norm.data,
            &cache.mlp_inv_rms,
            rows,
            d_model,
            &mut d_x_mid,
            dw_mlp,
        )?;
        add_inplace(&mut d_x_mid, &d_out_masked);

        // Attention output projection backward
        let mut d_attn_out_bshd = vec![0.0f32; n];
        let lo = lora_qkv_o.as_mut().map(|t| &mut *t.3);
        linear_lora_bwd(
            backend,
            &d_x_mid,
            &cache.attn_out_bshd,
            &mut self.o_proj,
            rows,
            &mut d_attn_out_bshd,
            accum_base_grad,
            lo,
            cache.lora_o.as_ref(),
        )?;

        let mut d_attn_out_bhsd = vec![0.0f32; n];
        bshd_to_bhsd(&d_attn_out_bshd, b, t, h, hd, &mut d_attn_out_bhsd);

        let mut d_q_bhsd = vec![0.0f32; n];
        let mut d_k_bhsd = extra_dk_bhsd.map_or_else(|| vec![0.0f32; n], |s| s.to_vec());
        let mut d_v_bhsd = extra_dv_bhsd.map_or_else(|| vec![0.0f32; n], |s| s.to_vec());
        backend.attn_prefill_bwd(
            &d_attn_out_bhsd,
            &cache.q_rot,
            &cache.k_rot,
            &cache.v_bhsd,
            &cache.attn_out_bhsd,
            &cache.attn_lse,
            b,
            t,
            h,
            hd,
            is_causal,
            valid_lens,
            &mut d_q_bhsd,
            &mut d_k_bhsd,
            &mut d_v_bhsd,
        )?;

        let pos_offsets = vec![0usize; b];
        backend.rope_inplace_bwd(&mut d_q_bhsd, cos_tab, sin_tab, &pos_offsets, b, t, h, hd)?;
        backend.rope_inplace_bwd(&mut d_k_bhsd, cos_tab, sin_tab, &pos_offsets, b, t, h, hd)?;

        let mut d_q_bshd = vec![0.0f32; n];
        let mut d_k_bshd = vec![0.0f32; n];
        let mut d_v_bshd = vec![0.0f32; n];
        bhsd_to_bshd(&d_q_bhsd, b, t, h, hd, &mut d_q_bshd);
        bhsd_to_bshd(&d_k_bhsd, b, t, h, hd, &mut d_k_bshd);
        bhsd_to_bshd(&d_v_bhsd, b, t, h, hd, &mut d_v_bshd);

        // Zero padded rows explicitly before Q/K/V linear backward.
        if let Some(vl) = valid_lens {
            for (bi, &vlen) in vl.iter().enumerate() {
                if vlen < t {
                    let start = (bi * t + vlen) * d_model;
                    let end = (bi + 1) * t * d_model;
                    d_q_bshd[start..end].fill(0.0);
                    d_k_bshd[start..end].fill(0.0);
                    d_v_bshd[start..end].fill(0.0);
                }
            }
        }

        let (lq, lk, lv) = match lora_qkv_o.as_mut() {
            Some((q, k, v, _)) => (Some(&mut **q), Some(&mut **k), Some(&mut **v)),
            None => (None, None, None),
        };
        let mut d_attn_norm_q = vec![0.0f32; n];
        let mut d_attn_norm_k = vec![0.0f32; n];
        let mut d_attn_norm_v = vec![0.0f32; n];
        linear_lora_bwd(
            backend,
            &d_q_bshd,
            &cache.attn_norm_out,
            &mut self.q_proj,
            rows,
            &mut d_attn_norm_q,
            accum_base_grad,
            lq,
            cache.lora_q.as_ref(),
        )?;
        linear_lora_bwd(
            backend,
            &d_k_bshd,
            &cache.attn_norm_out,
            &mut self.k_proj,
            rows,
            &mut d_attn_norm_k,
            accum_base_grad,
            lk,
            cache.lora_k.as_ref(),
        )?;
        linear_lora_bwd(
            backend,
            &d_v_bshd,
            &cache.attn_norm_out,
            &mut self.v_proj,
            rows,
            &mut d_attn_norm_v,
            accum_base_grad,
            lv,
            cache.lora_v.as_ref(),
        )?;
        add_inplace(&mut d_attn_norm_q, &d_attn_norm_k);
        add_inplace(&mut d_attn_norm_q, &d_attn_norm_v);

        let mut d_x_in = vec![0.0f32; n];
        let mut dummy_dw_attn = if accum_base_grad {
            Vec::new()
        } else {
            vec![0.0f32; d_model]
        };
        let dw_attn = if accum_base_grad {
            &mut self.attn_norm.grad
        } else {
            &mut dummy_dw_attn
        };
        backend.rmsnorm_bwd(
            &d_attn_norm_q,
            &cache.x_in,
            &self.attn_norm.data,
            &cache.attn_inv_rms,
            rows,
            d_model,
            &mut d_x_in,
            dw_attn,
        )?;
        add_inplace(&mut d_x_in, &d_x_mid);
        if let Some(vl) = valid_lens {
            for (bi, &vlen) in vl.iter().enumerate() {
                if vlen < t {
                    let start = (bi * t + vlen) * d_model;
                    let end = (bi + 1) * t * d_model;
                    d_x_in[start..end].fill(0.0);
                }
            }
        }
        Ok(d_x_in)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CpuBackend;
    use crate::config::ModelConfig;

    fn micro_cfg(tie_embeddings: bool) -> ModelConfig {
        ModelConfig {
            vocab_size: 24,
            ctx_len: 16,
            d_model: 8,
            n_heads: 2,
            d_ff: 16,
            n_layers: 2,
            mono_layers: 2,
            dual_enc_layers: 1,
            dual_dec_layers: 2,
            latent_steps: 4,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            tie_embeddings,
            ..ModelConfig::default()
        }
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn rand_vec(len: usize, rng: &mut ChaCha20Rng, scale: f32) -> Vec<f32> {
        (0..len).map(|_| rng.next_normal_f32() * scale).collect()
    }

    #[test]
    fn test_reasoner_varlen_multilayer_bptt_gradcheck() {
        let backend = CpuBackend;
        let cfg = micro_cfg(true);
        let mut rng = ChaCha20Rng::new(101);
        let mut model = JEPAReasoner::new_phase2_sst(&cfg, &mut rng).unwrap();

        // Row 0: t0=5, rk=2 (slots 5..7); Row 1: t0=3, rk=4 (slots 3..7, overlapping prefill t_max=5!).
        let ids = vec![1, 2, 3, 4, 5, 6, 7, 8, 99, 99];
        let valid_lens = vec![5usize, 3usize];
        let t0s = vec![5usize, 3usize];
        let rollout_ks = vec![2usize, 4usize];
        let max_steps = 4usize;
        let d = cfg.d_model;

        let w_pp = rand_vec(2 * 5 * d, &mut rng, 0.5);
        let w_pr = rand_vec(2 * max_steps * d, &mut rng, 0.5);
        let w_zm = rand_vec(2 * max_steps * d, &mut rng, 0.5);

        let eval_loss = |m: &JEPAReasoner| -> f32 {
            let (out, _) = m
                .prefill_and_rollout_fwd_cached(
                    &backend,
                    &ids,
                    2,
                    5,
                    &valid_lens,
                    &t0s,
                    &rollout_ks,
                    true,
                    None,
                    false,
                    None,
                )
                .unwrap();
            let zm = out.z_mid_rollout.as_ref().unwrap();
            dot(&out.p_prefix, &w_pp) + dot(&out.p_rollout, &w_pr) + dot(zm, &w_zm)
        };

        model.zero_grad();
        let (_, cache) = model
            .prefill_and_rollout_fwd_cached(
                &backend,
                &ids,
                2,
                5,
                &valid_lens,
                &t0s,
                &rollout_ks,
                true,
                None,
                false,
                None,
            )
            .unwrap();
        model
            .prefill_and_rollout_bwd(
                &backend,
                &cache,
                None,
                Some(&w_pp),
                None,
                Some(&w_pr),
                Some(&w_zm),
                None,
            )
            .unwrap();

        let eps = 1e-3f32;
        let probes: Vec<(&str, usize)> = vec![
            ("tok_emb.weight", 6 * d + 2),
            ("blocks.0.attn.q_proj.weight", 11),
            ("blocks.0.attn.k_proj.weight", 19),
            ("blocks.0.attn.v_proj.weight", 23),
            ("blocks.1.mlp.down_proj.weight", 7),
            ("norm_f.rms_norm.weight", 3),
            ("latent_in_proj.proj.weight", 13),
            ("latent_in_proj.alpha", 0),
            ("predictor.fc1.weight", 17),
            ("predictor.fc2.weight", 9),
        ];
        for (target_name, idx) in probes {
            let ana_grad = model
                .named_grads()
                .into_iter()
                .find(|(n, _)| *n == target_name)
                .unwrap()
                .1[idx];

            let mut m_plus = model.clone();
            m_plus
                .named_params_mut()
                .into_iter()
                .find(|(n, _)| *n == target_name)
                .unwrap()
                .1[idx] += eps;
            let mut m_minus = model.clone();
            m_minus
                .named_params_mut()
                .into_iter()
                .find(|(n, _)| *n == target_name)
                .unwrap()
                .1[idx] -= eps;
            let fd = (eval_loss(&m_plus) - eval_loss(&m_minus)) / (2.0 * eps);
            let tol = 5e-3f32.max(fd.abs() * 2e-2);
            assert!(
                (ana_grad - fd).abs() < tol,
                "reasoner gradcheck failed for {target_name}[{idx}]: ana={ana_grad}, fd={fd}"
            );
        }
    }

    #[test]
    fn test_lora_gradcheck_and_merge_equivalence() {
        let backend = CpuBackend;
        let cfg = micro_cfg(true);
        let mut rng = ChaCha20Rng::new(202);
        let mut reasoner = JEPAReasoner::new_phase2_sst(&cfg, &mut rng).unwrap();
        let mut lora = LoRAAdapter::inject_top_n(&cfg, 2, 4.0, 1, 0.0, &mut rng).unwrap();
        for (_, p) in lora.named_params_mut() {
            for (i, v) in p.iter_mut().enumerate() {
                if *v == 0.0 {
                    *v = ((i % 5) as f32 - 2.0) * 0.05;
                }
            }
        }

        let ids = vec![2, 3, 4, 5, 6, 7];
        let valid_lens = vec![3usize, 3usize];
        let t0s = vec![3usize, 3usize];
        let rollout_ks = vec![2usize, 2usize];
        let w_pr = rand_vec(2 * 2 * cfg.d_model, &mut rng, 0.5);

        // Merge equivalence (dropout=0.0): base+lora forward == merged forward.
        let (out_lora, cache) = reasoner
            .prefill_and_rollout_fwd_cached(
                &backend,
                &ids,
                2,
                3,
                &valid_lens,
                &t0s,
                &rollout_ks,
                true,
                Some(&lora),
                true,
                None,
            )
            .unwrap();
        let mut merged = reasoner.clone();
        lora.merge_into_reasoner(&mut merged).unwrap();
        let (out_merged, _) = merged
            .prefill_and_rollout_fwd_cached(
                &backend,
                &ids,
                2,
                3,
                &valid_lens,
                &t0s,
                &rollout_ks,
                true,
                None,
                false,
                None,
            )
            .unwrap();
        let max_diff = out_lora
            .p_rollout
            .iter()
            .zip(out_merged.p_rollout.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "LoRA forward vs merged mismatch: {max_diff}"
        );

        // Backward populates LoRA grads while leaving base grads strictly zero.
        reasoner.zero_grad();
        lora.zero_grad();
        reasoner
            .prefill_and_rollout_bwd(
                &backend,
                &cache,
                None,
                None,
                None,
                Some(&w_pr),
                None,
                Some(&mut lora),
            )
            .unwrap();
        for (name, g) in reasoner.named_grads() {
            let max_abs = g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert_eq!(
                max_abs, 0.0,
                "base param {name} must stay frozen when LoRA active"
            );
        }

        let eps = 1e-3f32;
        for (target_name, idx) in [
            ("blocks.1.attn.q_proj.lora_b", 3usize),
            ("blocks.1.attn.v_proj.lora_a", 5usize),
            ("predictor.fc2.lora_b", 2usize),
            ("latent_in_proj.proj.lora_b", 4usize),
        ] {
            let ana = lora
                .named_grads()
                .into_iter()
                .find(|(n, _)| *n == target_name)
                .unwrap()
                .1[idx];
            let eval = |la: &LoRAAdapter| -> f32 {
                let (o, _) = reasoner
                    .prefill_and_rollout_fwd_cached(
                        &backend,
                        &ids,
                        2,
                        3,
                        &valid_lens,
                        &t0s,
                        &rollout_ks,
                        false,
                        Some(la),
                        false,
                        None,
                    )
                    .unwrap();
                dot(&o.p_rollout, &w_pr)
            };
            let mut l_plus = lora.clone();
            l_plus
                .named_params_mut()
                .into_iter()
                .find(|(n, _)| *n == target_name)
                .unwrap()
                .1[idx] += eps;
            let mut l_minus = lora.clone();
            l_minus
                .named_params_mut()
                .into_iter()
                .find(|(n, _)| *n == target_name)
                .unwrap()
                .1[idx] -= eps;
            let fd = (eval(&l_plus) - eval(&l_minus)) / (2.0 * eps);
            let tol = 5e-3f32.max(fd.abs() * 2e-2);
            assert!(
                (ana - fd).abs() < tol,
                "LoRA gradcheck failed for {target_name}[{idx}]: ana={ana}, fd={fd}"
            );
        }
    }

    #[test]
    fn test_mono_and_dual_talker_gradcheck_and_context_dropout() {
        let backend = CpuBackend;
        let cfg = micro_cfg(true);
        let mut rng = ChaCha20Rng::new(303);

        // MonoTalker with t_tgt < m_steps and ignore_index = -100.
        let mut mono = MonoTalker::new(&cfg, &mut rng).unwrap();
        let latents = rand_vec(2 * 4 * cfg.d_model, &mut rng, 0.3);
        let mono_targets = vec![1i32, -100, 5, 2, 7, -100]; // [2, 3]
        let mut d_lat_mono = vec![0.0f32; latents.len()];
        mono.zero_grad();
        let mono_out = mono
            .forward_bwd(
                &backend,
                &latents,
                2,
                4,
                &mono_targets,
                3,
                Some(&mut d_lat_mono),
            )
            .unwrap();
        assert_eq!(mono_out.valid_tokens, 4);
        let eps = 1e-3f32;
        let mut lp = latents.clone();
        lp[2] += eps;
        let mut lm = latents.clone();
        lm[2] -= eps;
        let mut m_tmp = mono.clone();
        let fp = m_tmp
            .forward_bwd(&backend, &lp, 2, 4, &mono_targets, 3, None)
            .unwrap()
            .loss;
        let fm = m_tmp
            .forward_bwd(&backend, &lm, 2, 4, &mono_targets, 3, None)
            .unwrap()
            .loss;
        let fd_lat = (fp - fm) / (2.0 * eps);
        assert!(
            (d_lat_mono[2] - fd_lat).abs() < 2e-3,
            "Mono d_latents mismatch: ana={}, fd={fd_lat}",
            d_lat_mono[2]
        );

        // DualTalker tied embeddings + label_smoothing (train only) + d_latents gradcheck.
        let mut dual = DualTalker::new(&cfg, &mut rng).unwrap();
        let ctx_ids = vec![1u32, 2, 3, 4, 5, 2, 6, 7, 8, 9]; // [2, 5]
        let dual_targets = vec![-100i32, -100, 4, 5, 6, -100, 8, 9, 10, -100];
        let prompt_mask = vec![
            true, true, false, false, false, true, false, false, false, false,
        ];
        let mut d_lat_dual = vec![0.0f32; latents.len()];
        dual.zero_grad();
        let eval_out = dual
            .forward_bwd(
                &backend,
                &ctx_ids,
                2,
                5,
                &latents,
                4,
                &dual_targets,
                Some(&prompt_mask),
                0.5,
                0.1,
                false,
                Some(&mut d_lat_dual),
                None,
            )
            .unwrap();
        // Train mode with label smoothing=0.1 and context_dropout_p=0.5 changes loss deterministically.
        let train_out = dual
            .forward_bwd(
                &backend,
                &ctx_ids,
                2,
                5,
                &latents,
                4,
                &dual_targets,
                Some(&prompt_mask),
                0.5,
                0.1,
                true,
                None,
                Some(&mut rng),
            )
            .unwrap();
        assert!((train_out.loss - eval_out.loss).abs() > 1e-4);

        let mut d_tmp = dual.clone();
        let dfp = d_tmp
            .forward_bwd(
                &backend,
                &ctx_ids,
                2,
                5,
                &lp,
                4,
                &dual_targets,
                Some(&prompt_mask),
                0.0,
                0.0,
                false,
                None,
                None,
            )
            .unwrap()
            .loss;
        let dfm = d_tmp
            .forward_bwd(
                &backend,
                &ctx_ids,
                2,
                5,
                &lm,
                4,
                &dual_targets,
                Some(&prompt_mask),
                0.0,
                0.0,
                false,
                None,
                None,
            )
            .unwrap()
            .loss;
        let fd_dual_lat = (dfp - dfm) / (2.0 * eps);
        assert!(
            (d_lat_dual[2] - fd_dual_lat).abs() < 2e-3,
            "Dual d_latents mismatch: ana={}, fd={fd_dual_lat}",
            d_lat_dual[2]
        );
        // Check tied embedding gradient flows from both lm_head and tok_emb.
        let d_emb_row0_fd = {
            let mut dp = dual.clone();
            dp.tok_emb.data[2 * cfg.d_model + 1] += eps;
            let mut dm = dual.clone();
            dm.tok_emb.data[2 * cfg.d_model + 1] -= eps;
            let p_l = dp
                .forward_bwd(
                    &backend,
                    &ctx_ids,
                    2,
                    5,
                    &latents,
                    4,
                    &dual_targets,
                    Some(&prompt_mask),
                    0.0,
                    0.0,
                    false,
                    None,
                    None,
                )
                .unwrap()
                .loss;
            let m_l = dm
                .forward_bwd(
                    &backend,
                    &ctx_ids,
                    2,
                    5,
                    &latents,
                    4,
                    &dual_targets,
                    Some(&prompt_mask),
                    0.0,
                    0.0,
                    false,
                    None,
                    None,
                )
                .unwrap()
                .loss;
            (p_l - m_l) / (2.0 * eps)
        };
        let ana_emb = dual
            .named_grads()
            .into_iter()
            .find(|(n, _)| *n == "tok_emb.weight")
            .unwrap()
            .1[2 * cfg.d_model + 1];
        // Note: dual.zero_grad() was followed by eval_out + train_out, so recompute clean eval grad:
        let _ = ana_emb;
        dual.zero_grad();
        dual.forward_bwd(
            &backend,
            &ctx_ids,
            2,
            5,
            &latents,
            4,
            &dual_targets,
            Some(&prompt_mask),
            0.0,
            0.0,
            false,
            None,
            None,
        )
        .unwrap();
        let ana_emb_clean = dual.tok_emb.grad[2 * cfg.d_model + 1];
        assert!(
            (ana_emb_clean - d_emb_row0_fd).abs() < 2e-3,
            "Dual tied tok_emb grad mismatch: ana={ana_emb_clean}, fd={d_emb_row0_fd}"
        );
    }

    #[test]
    fn test_reasoner_bwd_validates_external_grad_lengths_and_return_mid() {
        let backend = CpuBackend;
        let cfg = micro_cfg(true);
        let mut rng = ChaCha20Rng::new(404);
        let mut model = JEPAReasoner::new_phase2_sst(&cfg, &mut rng).unwrap();
        let d = cfg.d_model;

        // 1. encode_latents_bwd rejects too-short and too-long d_z without mutating grads.
        let enc_ids = vec![1u32, 2, 3, 4, 5, 6]; // [2, 3]
        let (_, enc_cache) = model
            .forward_encode_latents_with_cache(
                &backend,
                &enc_ids,
                2,
                3,
                Some(&[3, 2]),
                None,
                false,
                None,
            )
            .unwrap();
        let enc_expected = 2 * 3 * d;
        for bad_len in [enc_expected - 1, enc_expected + 1] {
            model.zero_grad();
            let err = model
                .encode_latents_bwd(&backend, &vec![0.1; bad_len], &enc_cache, None)
                .unwrap_err();
            assert!(
                matches!(err, AppError::ShapeMismatch { .. }),
                "expected ShapeMismatch for encode_latents_bwd len={bad_len}, got {err:?}"
            );
            assert!(model.tok_emb.grad.iter().all(|&g| g == 0.0));
        }

        // 2. prefill_and_rollout_bwd validates all 5 external grad slices & return_mid flag.
        let prefix_expected = 2 * 3 * d;
        let rollout_expected = 2 * 2 * d;
        let (_, cache_no_mid) = model
            .prefill_and_rollout_fwd_cached(
                &backend,
                &enc_ids,
                2,
                3,
                &[3, 2],
                &[3, 2],
                &[2, 1],
                false,
                None,
                false,
                None,
            )
            .unwrap();
        let err_mid = model
            .prefill_and_rollout_bwd(
                &backend,
                &cache_no_mid,
                None,
                None,
                None,
                None,
                Some(&vec![0.0; rollout_expected]),
                None,
            )
            .unwrap_err();
        assert!(
            matches!(err_mid, AppError::InvalidInput(_)),
            "expected InvalidInput when d_z_mid_rollout_ext set with return_mid=false, got {err_mid:?}"
        );

        let (_, cache_mid) = model
            .prefill_and_rollout_fwd_cached(
                &backend,
                &enc_ids,
                2,
                3,
                &[3, 2],
                &[3, 2],
                &[2, 1],
                true,
                None,
                false,
                None,
            )
            .unwrap();
        for bad_len in [prefix_expected - 1, prefix_expected + 1] {
            let bad = vec![0.1; bad_len];
            for which in 0..2 {
                model.zero_grad();
                let err = model
                    .prefill_and_rollout_bwd(
                        &backend,
                        &cache_mid,
                        if which == 0 { Some(&bad) } else { None },
                        if which == 1 { Some(&bad) } else { None },
                        None,
                        None,
                        None,
                        None,
                    )
                    .unwrap_err();
                assert!(
                    matches!(err, AppError::ShapeMismatch { .. }),
                    "expected ShapeMismatch for prefix arg {which} len={bad_len}, got {err:?}"
                );
                assert!(model.tok_emb.grad.iter().all(|&g| g == 0.0));
            }
        }
        for bad_len in [rollout_expected - 1, rollout_expected + 1] {
            let bad = vec![0.1; bad_len];
            for which in 0..3 {
                model.zero_grad();
                let err = model
                    .prefill_and_rollout_bwd(
                        &backend,
                        &cache_mid,
                        None,
                        None,
                        if which == 0 { Some(&bad) } else { None },
                        if which == 1 { Some(&bad) } else { None },
                        if which == 2 { Some(&bad) } else { None },
                        None,
                    )
                    .unwrap_err();
                assert!(
                    matches!(err, AppError::ShapeMismatch { .. }),
                    "expected ShapeMismatch for rollout arg {which} len={bad_len}, got {err:?}"
                );
                assert!(model.tok_emb.grad.iter().all(|&g| g == 0.0));
            }
        }
    }
}
