//! GPU-resident model weights, caches, LoRA adapters, and fused AdamW/EMA runtime.
//!
//! Precision policy:
//! - Weights: FP32 master (`f32_master`) + BF16 compute shadow (`bf16_shadow`),
//!   with 1D norm weights, scalar `latent_in_proj.alpha`, and LoRA masters kept in FP32
//!   (LoRA maintains a BF16 shadow synced inside `adamw_step_and_cast_bf16` for cuBLASLt).
//! - Gradients: FP32 (`grad_f32`), accumulated across micro-batches and BPTT steps.
//! - Optimizer states (`m`, `v`) and EMA target master weights: FP32.
//! - Static KV cache: BF16 forward (`StaticKvArena::k_cache`/`v_cache`),
//!   FP32 backward (`StaticKvArena::dk_cache`/`dv_cache`).
//! - Zero D2H syncs inside forward, backward, clip, AdamW, or EMA calls.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::backend::CE_TOKEN_CHUNK;
use crate::backend::build_rope_tables;
use crate::backend::cuda::{CudaBackend, CudaStream, DeviceBuf, HalfPrecision, MetricSlot};
use crate::config::{ModelConfig, OptimizerKind};
use crate::error::{AppError, Result};
use crate::io::qa_pack::STEP_QA_IGNORE_LABEL;
use crate::losses::cross_entropy::IGNORE_INDEX;
use crate::model::dual_talker::CrossDecoderBlock;
use crate::model::lora::{LoRAAdapter, LoRALinear};
use crate::model::step_heads::{InvDynLabels, StepHeads, is_v4_step_head_param};
use crate::model::{DualTalker, JEPAReasoner, MonoTalker, Param, ReasonerPhase1, TransformerBlock};
use crate::optim::adamw::{AdamWState, ParamGroupMeta};
use crate::optim::muon::{
    HybridOptimizerState, MuonHyperparams, ParamOptimKind, classify_param_af_muon,
    classify_param_optimizer,
};

const ADAMW_BETA1: f32 = 0.9;
const ADAMW_BETA2: f32 = 0.95;
const ADAMW_EPS: f32 = 1e-8;
const GRAD_CLIP_EPS: f32 = 1e-6;
const NS_A: f32 = 3.4445;
const NS_B: f32 = -4.7750;
const NS_C: f32 = 2.0315;

// ---------------------------------------------------------------------------
// Small device helpers (zero D2H sync)
// ---------------------------------------------------------------------------

fn upload_f32_buf(stream: &Rc<CudaStream>, data: &[f32]) -> Result<DeviceBuf<f32>> {
    let mut buf = DeviceBuf::alloc(Rc::clone(stream), data.len())?;
    buf.upload(data)?;
    Ok(buf)
}

fn upload_i32_buf(stream: &Rc<CudaStream>, data: &[i32]) -> Result<DeviceBuf<i32>> {
    let mut buf = DeviceBuf::alloc(Rc::clone(stream), data.len())?;
    buf.upload(data)?;
    Ok(buf)
}

fn upload_u32_buf(stream: &Rc<CudaStream>, data: &[u32]) -> Result<DeviceBuf<u32>> {
    let mut buf = DeviceBuf::alloc(Rc::clone(stream), data.len())?;
    buf.upload(data)?;
    Ok(buf)
}

fn alloc_bf16_ones(stream: &Rc<CudaStream>, len: usize) -> Result<DeviceBuf<u16>> {
    let one_bits = stream.context().half_precision().f32_to_bits(1.0);
    let host = vec![one_bits; len];
    let mut buf = DeviceBuf::alloc(Rc::clone(stream), len)?;
    buf.upload(&host)?;
    Ok(buf)
}

fn bf16_ptr_offset(base: u64, elem_offset: usize) -> Result<u64> {
    let byte_off = elem_offset
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| AppError::InvalidInput("BF16 device pointer offset overflow".to_string()))?;
    base.checked_add(byte_off as u64)
        .ok_or_else(|| AppError::InvalidInput("BF16 device pointer address overflow".to_string()))
}

fn f32_ptr_offset(base: u64, elem_offset: usize) -> Result<u64> {
    let byte_off = elem_offset
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| AppError::InvalidInput("FP32 device pointer offset overflow".to_string()))?;
    base.checked_add(byte_off as u64)
        .ok_or_else(|| AppError::InvalidInput("FP32 device pointer address overflow".to_string()))
}

// ---------------------------------------------------------------------------
// GPU-resident parameter wrapper
// ---------------------------------------------------------------------------

pub struct CudaParam {
    pub name: String,
    pub shape: Vec<usize>,
    pub numel: usize,
    pub f32_master: DeviceBuf<f32>,
    pub bf16_shadow: Option<DeviceBuf<u16>>,
    pub grad_f32: Option<DeviceBuf<f32>>,
}

impl CudaParam {
    pub fn from_param(
        gpu: &CudaBackend,
        p: &Param,
        with_bf16_shadow: bool,
        with_grad: bool,
    ) -> Result<Self> {
        let numel = p.data.len();
        let f32_master = upload_f32_buf(&gpu.stream, &p.data)?;
        let bf16_shadow = if with_bf16_shadow {
            let shadow = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), numel)?;
            // SAFETY: `f32_master` and `shadow` both hold `numel` elements on `gpu.stream`.
            unsafe { gpu.launch_f32_to_bf16(f32_master.ptr(), numel, shadow.ptr())? };
            Some(shadow)
        } else {
            None
        };
        let grad_f32 = if with_grad {
            Some(DeviceBuf::<f32>::alloc_zeroed(
                Rc::clone(&gpu.stream),
                numel,
            )?)
        } else {
            None
        };
        Ok(Self {
            name: p.name.clone(),
            shape: p.shape.clone(),
            numel,
            f32_master,
            bf16_shadow,
            grad_f32,
        })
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

    pub fn bf16_ptr(&self) -> Result<u64> {
        self.bf16_shadow
            .as_ref()
            .map(DeviceBuf::ptr)
            .ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "CudaParam '{}' has no BF16 shadow buffer",
                    self.name
                ))
            })
    }

    pub fn bf16_ptr_opt(&self) -> Option<u64> {
        self.bf16_shadow.as_ref().map(DeviceBuf::ptr)
    }

    pub fn grad_ptr(&self) -> Result<u64> {
        self.grad_f32.as_ref().map(DeviceBuf::ptr).ok_or_else(|| {
            AppError::InvalidInput(format!(
                "CudaParam '{}' has no FP32 gradient buffer",
                self.name
            ))
        })
    }

    pub fn zero_grad_async(&self) -> Result<()> {
        if let Some(ref g) = self.grad_f32 {
            g.zero_async()?;
        }
        Ok(())
    }

    pub fn download_to_param(&self, dst: &mut Param) -> Result<()> {
        if dst.data.len() != self.numel {
            return Err(AppError::ShapeMismatch {
                name: self.name.clone(),
                expected: vec![self.numel],
                got: vec![dst.data.len()],
            });
        }
        self.f32_master.download(&mut dst.data)
    }

    pub fn upload_from_param(&mut self, gpu: &CudaBackend, src: &Param) -> Result<()> {
        if src.data.len() != self.numel {
            return Err(AppError::ShapeMismatch {
                name: self.name.clone(),
                expected: vec![self.numel],
                got: vec![src.data.len()],
            });
        }
        self.f32_master.upload(&src.data)?;
        if let Some(ref shadow) = self.bf16_shadow {
            // SAFETY: Both buffers hold `self.numel` elements in `gpu.ctx`.
            unsafe { gpu.launch_f32_to_bf16(self.f32_master.ptr(), self.numel, shadow.ptr())? };
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Fused GPU AdamW & EMA
// ---------------------------------------------------------------------------

pub struct CudaAdamW {
    pub step: u64,
    pub steps: Vec<u64>,
    pub meta: Vec<ParamGroupMeta>,
    pub m: Vec<DeviceBuf<f32>>,
    pub v: Vec<DeviceBuf<f32>>,
    pub norm_sq_buf: DeviceBuf<f32>,
}

impl CudaAdamW {
    pub fn new(
        stream: &Rc<CudaStream>,
        param_lens: &[usize],
        meta: Vec<ParamGroupMeta>,
    ) -> Result<Self> {
        if param_lens.len() != meta.len() {
            return Err(AppError::InvalidInput(format!(
                "CudaAdamW: param_lens ({}) != meta ({})",
                param_lens.len(),
                meta.len()
            )));
        }
        let mut m = Vec::with_capacity(param_lens.len());
        let mut v = Vec::with_capacity(param_lens.len());
        for &len in param_lens {
            m.push(DeviceBuf::alloc_zeroed(Rc::clone(stream), len)?);
            v.push(DeviceBuf::alloc_zeroed(Rc::clone(stream), len)?);
        }
        let norm_sq_buf = DeviceBuf::alloc_zeroed(Rc::clone(stream), 1)?;
        Ok(Self {
            step: 0,
            steps: vec![0u64; param_lens.len()],
            meta,
            m,
            v,
            norm_sq_buf,
        })
    }

    pub fn load_from_cpu_state(&mut self, state: &AdamWState) -> Result<()> {
        if state.m.len() != self.m.len()
            || state.v.len() != self.v.len()
            || state.steps.len() != self.steps.len()
        {
            return Err(AppError::InvalidInput(format!(
                "CudaAdamW::load_from_cpu_state length mismatch: got {} m / {} v / {} steps vs expected {}",
                state.m.len(),
                state.v.len(),
                state.steps.len(),
                self.m.len()
            )));
        }
        self.step = state.step;
        self.steps = state.steps.clone();
        self.meta = state.meta.clone();
        for i in 0..self.m.len() {
            self.m[i].upload(&state.m[i])?;
            self.v[i].upload(&state.v[i])?;
        }
        Ok(())
    }

    pub fn download_to_cpu_state(&self) -> Result<AdamWState> {
        let mut m = Vec::with_capacity(self.m.len());
        let mut v = Vec::with_capacity(self.v.len());
        for i in 0..self.m.len() {
            let mut mb = vec![0.0f32; self.m[i].len()];
            let mut vb = vec![0.0f32; self.v[i].len()];
            self.m[i].download(&mut mb)?;
            self.v[i].download(&mut vb)?;
            m.push(mb);
            v.push(vb);
        }
        Ok(AdamWState {
            step: self.step,
            steps: self.steps.clone(),
            meta: self.meta.clone(),
            m,
            v,
        })
    }

    /// Global grad-norm clip + fused decoupled AdamW update + BF16 shadow sync over `active` params.
    /// Zero D2H sync.
    pub fn step_masked(
        &mut self,
        gpu: &CudaBackend,
        params: &mut [&mut CudaParam],
        active: &[bool],
        lr_mult: f32,
        base_lr: f32,
        max_grad_norm: f32,
    ) -> Result<()> {
        let n = params.len();
        if active.len() != n
            || self.m.len() != n
            || self.v.len() != n
            || self.meta.len() != n
            || self.steps.len() != n
        {
            return Err(AppError::InvalidInput(
                "CudaAdamW::step_masked: slice lengths must match".to_string(),
            ));
        }
        let any_active = active.iter().any(|&a| a);
        if !any_active {
            return Ok(());
        }

        // 1. Accumulate global squared gradient norm over active parameters.
        self.norm_sq_buf.zero_async()?;
        for (i, &is_active) in active.iter().enumerate() {
            if !is_active {
                continue;
            }
            let g_ptr = params[i].grad_ptr()?;
            // SAFETY: `g_ptr` holds `numel` FP32 elements; `norm_sq_buf` holds 1 FP32 scalar.
            unsafe {
                gpu.launch_global_grad_norm_sq(g_ptr, params[i].numel, self.norm_sq_buf.ptr())?;
            }
        }

        // 2. Scale active gradients in-place if total norm exceeds max_grad_norm.
        if max_grad_norm.is_finite() && max_grad_norm >= 0.0 {
            for (i, &is_active) in active.iter().enumerate() {
                if !is_active {
                    continue;
                }
                let g_ptr = params[i].grad_ptr()?;
                // SAFETY: `g_ptr` holds `numel` FP32 elements; `norm_sq_buf` holds 1 FP32 scalar.
                unsafe {
                    gpu.launch_grad_clip_scale(
                        g_ptr,
                        params[i].numel,
                        self.norm_sq_buf.ptr(),
                        max_grad_norm,
                        GRAD_CLIP_EPS,
                    )?;
                }
            }
        }

        // 3. Step AdamW per active parameter and sync BF16 shadow weights inside the same kernel.
        // Pre-validate step increments so overflow cannot leave partial updates.
        let mut next_steps = Vec::with_capacity(n);
        for (i, &is_active) in active.iter().enumerate() {
            if !is_active {
                next_steps.push(None);
                continue;
            }
            let next_step = self.steps[i].checked_add(1).ok_or_else(|| {
                AppError::InvalidInput(format!("CudaAdamW step counter overflow at param {i}"))
            })?;
            let step_i64 = i64::try_from(next_step).map_err(|_| {
                AppError::InvalidInput(format!(
                    "CudaAdamW step {next_step} exceeds i64::MAX at param {i}"
                ))
            })?;
            next_steps.push(Some((next_step, step_i64)));
        }
        for (i, &is_active) in active.iter().enumerate() {
            if !is_active {
                continue;
            }
            let Some((next_step, step_i64)) = next_steps[i] else {
                continue;
            };
            let p = &params[i];
            let g_ptr = p.grad_ptr()?;
            let lr = base_lr * lr_mult * self.meta[i].lr_scale;
            let wd = self.meta[i].weight_decay;
            // SAFETY: All FP32 buffers hold `p.numel` elements; optional BF16 shadow holds `p.numel`.
            unsafe {
                gpu.launch_adamw_step_and_cast_bf16(
                    p.f32_master.ptr(),
                    p.bf16_ptr_opt(),
                    g_ptr,
                    self.m[i].ptr(),
                    self.v[i].ptr(),
                    p.numel,
                    lr,
                    ADAMW_BETA1,
                    ADAMW_BETA2,
                    ADAMW_EPS,
                    wd,
                    step_i64,
                )?;
            }
            self.steps[i] = next_step;
            if next_step > self.step {
                self.step = next_step;
            }
        }
        Ok(())
    }

    pub fn step_all(
        &mut self,
        gpu: &CudaBackend,
        params: &mut [&mut CudaParam],
        lr_mult: f32,
        base_lr: f32,
        max_grad_norm: f32,
    ) -> Result<()> {
        let active = vec![true; params.len()];
        self.step_masked(gpu, params, &active, lr_mult, base_lr, max_grad_norm)
    }
}

// ---------------------------------------------------------------------------
// Hybrid GPU ASM-Muon + AdamW Optimizer (zero inner-loop D2H sync)
// ---------------------------------------------------------------------------

struct MuonWorkspace {
    h_f32: DeviceBuf<f32>,
    x_cur_bf16: DeviceBuf<u16>,
    x_next_bf16: DeviceBuf<u16>,
    gram_a_bf16: DeviceBuf<u16>,
    gram_b_bf16: DeviceBuf<u16>,
    h_norm_sq: DeviceBuf<f32>,
    y_norm_sq: DeviceBuf<f32>,
    w_norm_sq: DeviceBuf<f32>,
}

pub struct CudaHybridOptimizer {
    pub step: u64,
    pub steps: Vec<u64>,
    pub kind: OptimizerKind,
    pub meta: Vec<ParamGroupMeta>,
    pub param_kinds: Vec<ParamOptimKind>,
    pub shapes: Vec<Vec<usize>>,
    pub muon_hp: MuonHyperparams,
    pub adamw_m: Vec<Option<DeviceBuf<f32>>>,
    pub adamw_v: Vec<Option<DeviceBuf<f32>>>,
    pub muon_m: Vec<Option<DeviceBuf<f32>>>,
    pub af_m: Vec<Option<DeviceBuf<f32>>>,
    pub norm_sq_buf: DeviceBuf<f32>,
    muon_ws: Option<MuonWorkspace>,
}

impl CudaHybridOptimizer {
    pub fn new(
        stream: &Rc<CudaStream>,
        named_shapes: &[(&str, &[usize])],
        meta: Vec<ParamGroupMeta>,
        kind: OptimizerKind,
        muon_hp: MuonHyperparams,
    ) -> Result<Self> {
        let n = named_shapes.len();
        if meta.len() != n {
            return Err(AppError::InvalidInput(format!(
                "CudaHybridOptimizer: named_shapes ({n}) != meta ({})",
                meta.len()
            )));
        }

        let param_kinds: Vec<ParamOptimKind> = match kind {
            OptimizerKind::AdamW => vec![ParamOptimKind::AdamW; n],
            OptimizerKind::AsmMuon => named_shapes
                .iter()
                .map(|&(name, shape)| classify_param_optimizer(name, shape))
                .collect(),
            OptimizerKind::AfMuon => named_shapes
                .iter()
                .map(|&(name, shape)| classify_param_af_muon(name, shape))
                .collect(),
        };
        let shapes: Vec<Vec<usize>> = named_shapes.iter().map(|&(_, s)| s.to_vec()).collect();

        let mut adamw_m = Vec::with_capacity(n);
        let mut adamw_v = Vec::with_capacity(n);
        let mut muon_m = Vec::with_capacity(n);
        let mut af_m = Vec::with_capacity(n);
        let mut max_muon_elems = 0usize;
        let mut max_rms1d_elems = 0usize;
        let mut max_min_dim = 0usize;

        for (i, shape) in shapes.iter().enumerate() {
            let numel: usize = shape.iter().copied().product();
            match param_kinds[i] {
                ParamOptimKind::AdamW => {
                    adamw_m.push(Some(DeviceBuf::alloc_zeroed(Rc::clone(stream), numel)?));
                    adamw_v.push(Some(DeviceBuf::alloc_zeroed(Rc::clone(stream), numel)?));
                    muon_m.push(None);
                    af_m.push(None);
                }
                ParamOptimKind::AsmMuon => {
                    if shape.len() != 2 {
                        return Err(AppError::InvalidInput(format!(
                            "CudaHybridOptimizer: AsmMuon param '{}' must be 2D, got {shape:?}",
                            named_shapes[i].0
                        )));
                    }
                    let min_dim = shape[0].min(shape[1]);
                    max_muon_elems = max_muon_elems.max(numel);
                    max_min_dim = max_min_dim.max(min_dim);
                    adamw_m.push(None);
                    adamw_v.push(None);
                    muon_m.push(Some(DeviceBuf::alloc_zeroed(Rc::clone(stream), numel)?));
                    af_m.push(None);
                }
                ParamOptimKind::AfVocabLmo => {
                    if shape.len() != 2 {
                        return Err(AppError::InvalidInput(format!(
                            "CudaHybridOptimizer: AfVocabLmo param '{}' must be 2D, got {shape:?}",
                            named_shapes[i].0
                        )));
                    }
                    adamw_m.push(None);
                    adamw_v.push(None);
                    muon_m.push(None);
                    af_m.push(Some(DeviceBuf::alloc_zeroed(Rc::clone(stream), numel)?));
                }
                ParamOptimKind::AfRms1d => {
                    max_rms1d_elems = max_rms1d_elems.max(numel);
                    adamw_m.push(None);
                    adamw_v.push(None);
                    muon_m.push(None);
                    af_m.push(Some(DeviceBuf::alloc_zeroed(Rc::clone(stream), numel)?));
                }
            }
        }

        let norm_sq_buf = DeviceBuf::alloc_zeroed(Rc::clone(stream), 1)?;
        let max_h_elems = max_muon_elems.max(max_rms1d_elems);
        let muon_ws = if max_h_elems > 0 {
            let gram_elems = max_min_dim
                .checked_mul(max_min_dim)
                .ok_or_else(|| {
                    AppError::InvalidInput("MuonWorkspace gram buffer overflow".to_string())
                })?
                .max(1);
            let mat_elems = max_muon_elems.max(1);
            Some(MuonWorkspace {
                h_f32: DeviceBuf::alloc(Rc::clone(stream), max_h_elems)?,
                x_cur_bf16: DeviceBuf::alloc(Rc::clone(stream), mat_elems)?,
                x_next_bf16: DeviceBuf::alloc(Rc::clone(stream), mat_elems)?,
                gram_a_bf16: DeviceBuf::alloc(Rc::clone(stream), gram_elems)?,
                gram_b_bf16: DeviceBuf::alloc(Rc::clone(stream), gram_elems)?,
                h_norm_sq: DeviceBuf::alloc_zeroed(Rc::clone(stream), 1)?,
                y_norm_sq: DeviceBuf::alloc_zeroed(Rc::clone(stream), 1)?,
                w_norm_sq: DeviceBuf::alloc_zeroed(Rc::clone(stream), 1)?,
            })
        } else {
            None
        };

        Ok(Self {
            step: 0,
            steps: vec![0u64; n],
            kind,
            meta,
            param_kinds,
            shapes,
            muon_hp,
            adamw_m,
            adamw_v,
            muon_m,
            af_m,
            norm_sq_buf,
            muon_ws,
        })
    }

    pub fn load_from_cpu_state(&mut self, state: &HybridOptimizerState) -> Result<()> {
        let n = self.steps.len();
        if state.kind != self.kind {
            return Err(AppError::InvalidInput(format!(
                "CudaHybridOptimizer::load_from_cpu_state kind mismatch: state={} vs runtime={}",
                state.kind.as_str(),
                self.kind.as_str()
            )));
        }
        if state.steps.len() != n
            || state.param_kinds.len() != n
            || state.adamw_m.len() != n
            || state.adamw_v.len() != n
            || state.muon_m.len() != n
            || state.af_m.len() != n
            || state.param_kinds != self.param_kinds
        {
            return Err(AppError::InvalidInput(
                "CudaHybridOptimizer::load_from_cpu_state layout mismatch".to_string(),
            ));
        }
        self.step = state.step;
        self.steps = state.steps.clone();
        self.meta = state.meta.clone();
        self.muon_hp = state.muon_hp;
        for i in 0..n {
            match self.param_kinds[i] {
                ParamOptimKind::AdamW => {
                    let mb = self.adamw_m[i].as_mut().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing adamw_m[{i}] buffer"))
                    })?;
                    let vb = self.adamw_v[i].as_mut().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing adamw_v[{i}] buffer"))
                    })?;
                    mb.upload(&state.adamw_m[i])?;
                    vb.upload(&state.adamw_v[i])?;
                }
                ParamOptimKind::AsmMuon => {
                    let mm = self.muon_m[i].as_mut().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing muon_m[{i}] buffer"))
                    })?;
                    mm.upload(&state.muon_m[i])?;
                }
                ParamOptimKind::AfVocabLmo | ParamOptimKind::AfRms1d => {
                    let am = self.af_m[i].as_mut().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing af_m[{i}] buffer"))
                    })?;
                    am.upload(&state.af_m[i])?;
                }
            }
        }
        Ok(())
    }

    pub fn download_to_cpu_state(&self) -> Result<HybridOptimizerState> {
        let n = self.steps.len();
        let mut adamw_m = Vec::with_capacity(n);
        let mut adamw_v = Vec::with_capacity(n);
        let mut muon_m = Vec::with_capacity(n);
        let mut af_m = Vec::with_capacity(n);
        for i in 0..n {
            match self.param_kinds[i] {
                ParamOptimKind::AdamW => {
                    let mb_dev = self.adamw_m[i].as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing adamw_m[{i}] buffer"))
                    })?;
                    let vb_dev = self.adamw_v[i].as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing adamw_v[{i}] buffer"))
                    })?;
                    let mut mb = vec![0.0f32; mb_dev.len()];
                    let mut vb = vec![0.0f32; vb_dev.len()];
                    mb_dev.download(&mut mb)?;
                    vb_dev.download(&mut vb)?;
                    adamw_m.push(mb);
                    adamw_v.push(vb);
                    muon_m.push(Vec::new());
                    af_m.push(Vec::new());
                }
                ParamOptimKind::AsmMuon => {
                    let mm_dev = self.muon_m[i].as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing muon_m[{i}] buffer"))
                    })?;
                    let mut mm = vec![0.0f32; mm_dev.len()];
                    mm_dev.download(&mut mm)?;
                    adamw_m.push(Vec::new());
                    adamw_v.push(Vec::new());
                    muon_m.push(mm);
                    af_m.push(Vec::new());
                }
                ParamOptimKind::AfVocabLmo | ParamOptimKind::AfRms1d => {
                    let am_dev = self.af_m[i].as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing af_m[{i}] buffer"))
                    })?;
                    let mut am = vec![0.0f32; am_dev.len()];
                    am_dev.download(&mut am)?;
                    adamw_m.push(Vec::new());
                    adamw_v.push(Vec::new());
                    muon_m.push(Vec::new());
                    af_m.push(am);
                }
            }
        }
        Ok(HybridOptimizerState {
            step: self.step,
            steps: self.steps.clone(),
            kind: self.kind,
            meta: self.meta.clone(),
            param_kinds: self.param_kinds.clone(),
            shapes: self.shapes.clone(),
            muon_hp: self.muon_hp,
            adamw_m,
            adamw_v,
            muon_m,
            af_m,
        })
    }

    /// Global grad-norm clip + hybrid AdamW / ASM-Muon update + BF16/FP16 shadow sync.
    ///
    /// When `grad_scale == 1.0`, executes with zero D2H syncs (Ampere+ `BF16` fast path) and
    /// always returns `Ok(true)` when `!check_finite && grad_scale == 1.0` (Ampere+ `BF16`
    /// 0-sync fast path). When `check_finite || grad_scale != 1.0` (Turing `sm_75` `FP16` with
    /// `DynamicGradScaler`, including when backed off to `min_scale = 1.0`), reads back the
    /// 4-byte global `norm_sq` scalar, skips the step (returning `Ok(false)`) if non-finite or
    /// negative without mutating weights or optimizer state, and fuses unscale + clip into a
    /// single `scale_f32_inplace` pass per active gradient buffer when scaling is needed.
    #[allow(clippy::too_many_arguments)]
    pub fn step_masked_scaled(
        &mut self,
        gpu: &mut CudaBackend,
        params: &mut [&mut CudaParam],
        active: &[bool],
        lr_mult: f32,
        base_lr: f32,
        max_grad_norm: f32,
        grad_scale: f32,
        check_finite: bool,
    ) -> Result<bool> {
        let n = params.len();
        if active.len() != n
            || self.meta.len() != n
            || self.steps.len() != n
            || self.param_kinds.len() != n
            || self.shapes.len() != n
        {
            return Err(AppError::InvalidInput(
                "CudaHybridOptimizer::step_masked_scaled: slice lengths must match".to_string(),
            ));
        }
        if !active.iter().any(|&a| a) {
            return Ok(true);
        }
        if !grad_scale.is_finite() || grad_scale <= 0.0 {
            return Err(AppError::InvalidInput(format!(
                "CudaHybridOptimizer::step_masked_scaled: invalid grad_scale {grad_scale}"
            )));
        }

        // 1. Global L2 gradient norm accumulation across ALL active parameters.
        self.norm_sq_buf.zero_async()?;
        for (i, &is_active) in active.iter().enumerate() {
            if !is_active {
                continue;
            }
            let g_ptr = params[i].grad_ptr()?;
            // SAFETY: `g_ptr` holds `numel` FP32 elements; `norm_sq_buf` holds 1 FP32 scalar.
            unsafe {
                gpu.launch_global_grad_norm_sq(g_ptr, params[i].numel, self.norm_sq_buf.ptr())?;
            }
        }

        // 2. Unscale (if FP16 DynamicGradScaler active) + global gradient clip scaling.
        if !check_finite && grad_scale == 1.0 {
            if max_grad_norm.is_finite() && max_grad_norm >= 0.0 {
                for (i, &is_active) in active.iter().enumerate() {
                    if !is_active {
                        continue;
                    }
                    let g_ptr = params[i].grad_ptr()?;
                    // SAFETY: `g_ptr` holds `numel` FP32 elements; `norm_sq_buf` holds 1 FP32 scalar.
                    unsafe {
                        gpu.launch_grad_clip_scale(
                            g_ptr,
                            params[i].numel,
                            self.norm_sq_buf.ptr(),
                            max_grad_norm,
                            GRAD_CLIP_EPS,
                        )?;
                    }
                }
            }
        } else {
            let mut norm_sq_host = [0.0f32; 1];
            self.norm_sq_buf.download(&mut norm_sq_host)?;
            let raw_sq = norm_sq_host[0] as f64;
            if !raw_sq.is_finite() || raw_sq < 0.0 {
                return Ok(false);
            }
            let inv_scale = 1.0 / (grad_scale as f64);
            let unscaled_norm = raw_sq.sqrt() * inv_scale;
            if !unscaled_norm.is_finite() {
                return Ok(false);
            }
            let mut combined = inv_scale;
            if max_grad_norm.is_finite() && max_grad_norm >= 0.0 {
                let clip_coef = (max_grad_norm as f64) / (unscaled_norm + (GRAD_CLIP_EPS as f64));
                if clip_coef.is_finite() && (0.0..1.0).contains(&clip_coef) {
                    combined = inv_scale * clip_coef;
                }
            }
            let combined_f32 = combined as f32;
            if !combined_f32.is_finite() {
                return Ok(false);
            }
            if (combined_f32 - 1.0).abs() > 0.0 {
                for (i, &is_active) in active.iter().enumerate() {
                    if !is_active {
                        continue;
                    }
                    let g_ptr = params[i].grad_ptr()?;
                    // SAFETY: `g_ptr` holds `numel` FP32 elements.
                    unsafe {
                        gpu.launch_scale_f32_inplace(g_ptr, params[i].numel, combined_f32)?;
                    }
                }
            }
        }

        // Pre-validate step increments.
        let mut next_steps = Vec::with_capacity(n);
        for (i, &is_active) in active.iter().enumerate() {
            if !is_active {
                next_steps.push(None);
                continue;
            }
            let next_step = self.steps[i].checked_add(1).ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "CudaHybridOptimizer step counter overflow at param {i}"
                ))
            })?;
            let step_i64 = i64::try_from(next_step).map_err(|_| {
                AppError::InvalidInput(format!(
                    "CudaHybridOptimizer step {next_step} exceeds i64::MAX at param {i}"
                ))
            })?;
            next_steps.push(Some((next_step, step_i64)));
        }

        let mu = self.muon_hp.momentum;
        let nesterov = self.muon_hp.nesterov;
        let ns_steps = self.muon_hp.ns_steps;
        let theta_peak = self.muon_hp.theta_peak as f64;
        let base_lr_f64 = base_lr as f64;
        let lr_mult_f64 = lr_mult as f64;

        // 3. Apply per-parameter AdamW or ASM-Muon update.
        for (i, &is_active) in active.iter().enumerate() {
            if !is_active {
                continue;
            }
            let Some((next_step, step_i64)) = next_steps[i] else {
                continue;
            };
            let p = &params[i];
            let g_ptr = p.grad_ptr()?;
            let meta = self.meta[i];

            match self.param_kinds[i] {
                ParamOptimKind::AdamW => {
                    let mb = self.adamw_m[i].as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing adamw_m[{i}] buffer"))
                    })?;
                    let vb = self.adamw_v[i].as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing adamw_v[{i}] buffer"))
                    })?;
                    let lr = base_lr * lr_mult * meta.lr_scale;
                    // SAFETY: All FP32 buffers hold `p.numel` elements; optional BF16 shadow matches.
                    unsafe {
                        gpu.launch_adamw_step_and_cast_bf16(
                            p.f32_master.ptr(),
                            p.bf16_ptr_opt(),
                            g_ptr,
                            mb.ptr(),
                            vb.ptr(),
                            p.numel,
                            lr,
                            ADAMW_BETA1,
                            ADAMW_BETA2,
                            ADAMW_EPS,
                            meta.weight_decay,
                            step_i64,
                        )?;
                    }
                }
                ParamOptimKind::AsmMuon => {
                    let shape = &self.shapes[i];
                    if shape.len() != 2 || shape[0] * shape[1] != p.numel {
                        return Err(AppError::ShapeMismatch {
                            name: p.name.clone(),
                            expected: shape.clone(),
                            got: vec![p.numel],
                        });
                    }
                    let (rows, cols) = (shape[0], shape[1]);
                    let m_buf = self.muon_m[i].as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing muon_m[{i}] buffer"))
                    })?;
                    let ws = self.muon_ws.as_ref().ok_or_else(|| {
                        AppError::InvalidInput("missing MuonWorkspace for AsmMuon param".into())
                    })?;

                    // 3a. Momentum & Nesterov lookahead + ||H||_F^2.
                    ws.h_norm_sq.zero_async()?;
                    // SAFETY: Workspace buffers are sized to the largest AsmMuon matrix.
                    unsafe {
                        gpu.launch_muon_momentum_and_norm_sq(
                            g_ptr,
                            m_buf.ptr(),
                            ws.h_f32.ptr(),
                            p.numel,
                            mu,
                            nesterov,
                            ws.h_norm_sq.ptr(),
                        )?;
                        gpu.launch_muon_scale_to_bf16(
                            ws.h_f32.ptr(),
                            ws.h_norm_sq.ptr(),
                            p.numel,
                            ws.x_cur_bf16.ptr(),
                        )?;
                    }

                    // 3b. Quintic Newton-Schulz in BF16 with FP32 Tensor-Core accumulation
                    // (short-side Gram: 3 cached cuBLASLt calls per iteration).
                    let mut cur_ptr = ws.x_cur_bf16.ptr();
                    let mut nxt_ptr = ws.x_next_bf16.ptr();
                    let gram_a_ptr = ws.gram_a_bf16.ptr();
                    let gram_b_ptr = ws.gram_b_bf16.ptr();
                    let mat_bytes = p.numel * std::mem::size_of::<u16>();

                    for _ in 0..ns_steps {
                        if rows <= cols {
                            let s = rows;
                            let gram_bytes = s * s * std::mem::size_of::<u16>();
                            // SAFETY: Non-overlapping workspace buffers sized for `(rows, cols, s)`.
                            unsafe {
                                gpu.cublas_lt.matmul_bf16(
                                    &gpu.stream,
                                    &mut gpu.workspace,
                                    cur_ptr,
                                    cur_ptr,
                                    gram_a_ptr,
                                    s,
                                    s,
                                    cols,
                                    false,
                                    true,
                                    1.0,
                                    0.0,
                                )?;
                                gpu.stream
                                    .memcpy_d2d_async(gram_b_ptr, gram_a_ptr, gram_bytes)?;
                                gpu.cublas_lt.matmul_bf16(
                                    &gpu.stream,
                                    &mut gpu.workspace,
                                    gram_a_ptr,
                                    gram_a_ptr,
                                    gram_b_ptr,
                                    s,
                                    s,
                                    s,
                                    false,
                                    false,
                                    NS_C,
                                    NS_B,
                                )?;
                                gpu.stream.memcpy_d2d_async(nxt_ptr, cur_ptr, mat_bytes)?;
                                gpu.cublas_lt.matmul_bf16(
                                    &gpu.stream,
                                    &mut gpu.workspace,
                                    gram_b_ptr,
                                    cur_ptr,
                                    nxt_ptr,
                                    rows,
                                    cols,
                                    s,
                                    false,
                                    false,
                                    1.0,
                                    NS_A,
                                )?;
                            }
                        } else {
                            let s = cols;
                            let gram_bytes = s * s * std::mem::size_of::<u16>();
                            // SAFETY: Non-overlapping workspace buffers sized for `(rows, cols, s)`.
                            unsafe {
                                gpu.cublas_lt.matmul_bf16(
                                    &gpu.stream,
                                    &mut gpu.workspace,
                                    cur_ptr,
                                    cur_ptr,
                                    gram_a_ptr,
                                    s,
                                    s,
                                    rows,
                                    true,
                                    false,
                                    1.0,
                                    0.0,
                                )?;
                                gpu.stream
                                    .memcpy_d2d_async(gram_b_ptr, gram_a_ptr, gram_bytes)?;
                                gpu.cublas_lt.matmul_bf16(
                                    &gpu.stream,
                                    &mut gpu.workspace,
                                    gram_a_ptr,
                                    gram_a_ptr,
                                    gram_b_ptr,
                                    s,
                                    s,
                                    s,
                                    false,
                                    false,
                                    NS_C,
                                    NS_B,
                                )?;
                                gpu.stream.memcpy_d2d_async(nxt_ptr, cur_ptr, mat_bytes)?;
                                gpu.cublas_lt.matmul_bf16(
                                    &gpu.stream,
                                    &mut gpu.workspace,
                                    cur_ptr,
                                    gram_b_ptr,
                                    nxt_ptr,
                                    rows,
                                    cols,
                                    s,
                                    false,
                                    false,
                                    1.0,
                                    NS_A,
                                )?;
                            }
                        }
                        std::mem::swap(&mut cur_ptr, &mut nxt_ptr);
                    }

                    // 3c. Compute ||Y||_F^2 and ||W_t||_F^2 on device (reusing global_grad_norm_sq).
                    ws.y_norm_sq.zero_async()?;
                    ws.w_norm_sq.zero_async()?;
                    let lr_scale_clamped = (meta.lr_scale as f64).clamp(0.0, 10.0);
                    let theta = (theta_peak * lr_mult_f64 * lr_scale_clamped) as f32;
                    let decay_lr_wd = (base_lr_f64
                        * lr_mult_f64
                        * (meta.lr_scale as f64)
                        * (meta.weight_decay as f64)) as f32;
                    // SAFETY: `cur_ptr` holds `p.numel` BF16 elems; `f32_master` holds `p.numel` FP32.
                    unsafe {
                        gpu.launch_bf16_norm_sq(cur_ptr, p.numel, ws.y_norm_sq.ptr())?;
                        gpu.launch_global_grad_norm_sq(
                            p.f32_master.ptr(),
                            p.numel,
                            ws.w_norm_sq.ptr(),
                        )?;
                        gpu.launch_asm_muon_update_and_cast_bf16(
                            p.f32_master.ptr(),
                            p.bf16_ptr_opt(),
                            cur_ptr,
                            p.numel,
                            ws.w_norm_sq.ptr(),
                            ws.y_norm_sq.ptr(),
                            theta,
                            decay_lr_wd,
                        )?;
                    }
                }
                ParamOptimKind::AfVocabLmo => {
                    let shape = &self.shapes[i];
                    if shape.len() != 2 || shape[0] * shape[1] != p.numel {
                        return Err(AppError::ShapeMismatch {
                            name: p.name.clone(),
                            expected: shape.clone(),
                            got: vec![p.numel],
                        });
                    }
                    let m_buf = self.af_m[i].as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing af_m[{i}] buffer"))
                    })?;
                    let lr_eff_f64 = base_lr_f64
                        * lr_mult_f64
                        * (meta.lr_scale as f64)
                        * (self.muon_hp.af_aux_lr_scale as f64);
                    let decay_lr_wd = (lr_eff_f64 * (meta.weight_decay as f64)) as f32;
                    // SAFETY: All FP32 buffers hold `shape[0] * shape[1]` elems; optional shadow matches.
                    unsafe {
                        gpu.launch_af_muon_vocab_lmo_step_and_cast_bf16(
                            p.f32_master.ptr(),
                            p.bf16_ptr_opt(),
                            g_ptr,
                            m_buf.ptr(),
                            shape[0],
                            shape[1],
                            mu,
                            nesterov,
                            self.muon_hp.af_cap,
                            self.muon_hp.af_eps,
                            lr_eff_f64 as f32,
                            decay_lr_wd,
                        )?;
                    }
                }
                ParamOptimKind::AfRms1d => {
                    let m_buf = self.af_m[i].as_ref().ok_or_else(|| {
                        AppError::InvalidInput(format!("missing af_m[{i}] buffer"))
                    })?;
                    let ws = self.muon_ws.as_ref().ok_or_else(|| {
                        AppError::InvalidInput("missing MuonWorkspace for AfRms1d param".into())
                    })?;
                    let lr_eff_f64 = base_lr_f64
                        * lr_mult_f64
                        * (meta.lr_scale as f64)
                        * (self.muon_hp.af_aux_lr_scale as f64);
                    let decay_lr_wd = (lr_eff_f64 * (meta.weight_decay as f64)) as f32;
                    ws.h_norm_sq.zero_async()?;
                    // SAFETY: Workspace `h_f32` is sized >= `p.numel`; `h_norm_sq` holds 1 scalar.
                    unsafe {
                        gpu.launch_muon_momentum_and_norm_sq(
                            g_ptr,
                            m_buf.ptr(),
                            ws.h_f32.ptr(),
                            p.numel,
                            mu,
                            nesterov,
                            ws.h_norm_sq.ptr(),
                        )?;
                        gpu.launch_af_muon_rms1d_update_and_cast_bf16(
                            p.f32_master.ptr(),
                            p.bf16_ptr_opt(),
                            ws.h_f32.ptr(),
                            ws.h_norm_sq.ptr(),
                            p.numel,
                            self.muon_hp.af_eps,
                            lr_eff_f64 as f32,
                            decay_lr_wd,
                        )?;
                    }
                }
            }

            self.steps[i] = next_step;
            if next_step > self.step {
                self.step = next_step;
            }
        }
        Ok(true)
    }

    /// Global grad-norm clip + hybrid AdamW / ASM-Muon update + BF16 shadow sync.
    /// Zero D2H syncs.
    pub fn step_masked(
        &mut self,
        gpu: &mut CudaBackend,
        params: &mut [&mut CudaParam],
        active: &[bool],
        lr_mult: f32,
        base_lr: f32,
        max_grad_norm: f32,
    ) -> Result<()> {
        let _ = self.step_masked_scaled(
            gpu,
            params,
            active,
            lr_mult,
            base_lr,
            max_grad_norm,
            1.0,
            false,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_all_scaled(
        &mut self,
        gpu: &mut CudaBackend,
        params: &mut [&mut CudaParam],
        lr_mult: f32,
        base_lr: f32,
        max_grad_norm: f32,
        grad_scale: f32,
        check_finite: bool,
    ) -> Result<bool> {
        let active = vec![true; params.len()];
        self.step_masked_scaled(
            gpu,
            params,
            &active,
            lr_mult,
            base_lr,
            max_grad_norm,
            grad_scale,
            check_finite,
        )
    }

    pub fn step_all(
        &mut self,
        gpu: &mut CudaBackend,
        params: &mut [&mut CudaParam],
        lr_mult: f32,
        base_lr: f32,
        max_grad_norm: f32,
    ) -> Result<()> {
        let active = vec![true; params.len()];
        self.step_masked(gpu, params, &active, lr_mult, base_lr, max_grad_norm)
    }
}

/// Updates shared backbone parameters of `target` from `online` on GPU, matching by
/// parameter name and skipping `"latent_in_proj."`, `"predictor."`, and v0.4.0
/// student-only step heads (`is_v4_step_head_param`). Zero D2H sync.
pub fn ema_update_backbone_cuda(
    gpu: &CudaBackend,
    online: &CudaReasoner,
    target: &mut CudaReasoner,
    momentum: f32,
) -> Result<()> {
    let skip_ema = |name: &str| {
        name.starts_with("latent_in_proj.")
            || name.starts_with("predictor.")
            || is_v4_step_head_param(name)
    };
    let on_params = online.params();
    let mut on_map: HashMap<&str, &CudaParam> = HashMap::with_capacity(on_params.len());
    for op in &on_params {
        if !skip_ema(&op.name) {
            on_map.insert(op.name.as_str(), *op);
        }
    }
    let mut tgt_params = target.params_mut();
    let mut matched = 0usize;
    for tp in tgt_params.iter_mut() {
        if skip_ema(&tp.name) {
            continue;
        }
        let Some(&op) = on_map.get(tp.name.as_str()) else {
            return Err(AppError::Format(format!(
                "ema_update_backbone_cuda: target param '{}' missing from online reasoner",
                tp.name
            )));
        };
        if op.numel != tp.numel {
            return Err(AppError::Format(format!(
                "ema_update_backbone_cuda: mismatch '{}' ({}) vs '{}' ({})",
                op.name, op.numel, tp.name, tp.numel
            )));
        }
        // SAFETY: `op` and `tp` hold `op.numel` FP32 elements; optional half shadow matches.
        unsafe {
            gpu.launch_ema_update(
                op.f32_master.ptr(),
                tp.f32_master.ptr(),
                tp.bf16_ptr_opt(),
                op.numel,
                momentum,
            )?;
        }
        matched += 1;
    }
    if matched != on_map.len() {
        return Err(AppError::Format(format!(
            "ema_update_backbone_cuda: matched {matched} backbone params, but online has {}",
            on_map.len()
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Linear & LoRA ops on BF16 compute / FP32 master+grad
// ---------------------------------------------------------------------------

fn accum_linear_weight_grad(
    gpu: &mut CudaBackend,
    d_out_bf16: u64,
    x_bf16: u64,
    w: &mut CudaParam,
    rows: usize,
    out_f: usize,
    in_f: usize,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let w_numel = out_f
        .checked_mul(in_f)
        .ok_or_else(|| AppError::InvalidInput("linear weight grad numel overflow".to_string()))?;
    let tmp_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), w_numel)?;
    let tmp_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), w_numel)?;
    let g_ptr = w.grad_ptr()?;
    // SAFETY: `d_out [rows, out_f]`, `x [rows, in_f]`, `tmp [out_f, in_f]`, `w.grad_f32 [out_f, in_f]`.
    unsafe {
        gpu.cublas_lt.matmul_bf16(
            &gpu.stream,
            &mut gpu.workspace,
            d_out_bf16,
            x_bf16,
            tmp_bf16.ptr(),
            out_f,
            in_f,
            rows,
            true,
            false,
            1.0,
            0.0,
        )?;
        gpu.launch_bf16_to_f32(tmp_bf16.ptr(), w_numel, tmp_f32.ptr())?;
        gpu.launch_add_scaled_f32(g_ptr, tmp_f32.ptr(), 1.0, w_numel)?;
    }
    Ok(())
}

fn linear_fwd_bf16(
    gpu: &mut CudaBackend,
    x_bf16: u64,
    w: &CudaParam,
    rows: usize,
    out_bf16: u64,
) -> Result<()> {
    let (out_f, in_f) = w.linear_dims()?;
    let w_ptr = w.bf16_ptr()?;
    // SAFETY: `x [rows, in_f]`, `W [out_f, in_f]`, `out [rows, out_f]` BF16.
    unsafe {
        gpu.cublas_lt.matmul_bf16(
            &gpu.stream,
            &mut gpu.workspace,
            x_bf16,
            w_ptr,
            out_bf16,
            rows,
            out_f,
            in_f,
            false,
            true,
            1.0,
            0.0,
        )
    }
}

fn linear_bwd_bf16(
    gpu: &mut CudaBackend,
    d_out_bf16: u64,
    x_bf16: u64,
    w: &mut CudaParam,
    rows: usize,
    d_x_bf16: u64,
    accum_w_grad: bool,
) -> Result<()> {
    let (out_f, in_f) = w.linear_dims()?;
    let w_ptr = w.bf16_ptr()?;
    // SAFETY: `d_out [rows, out_f]`, `W [out_f, in_f]`, `d_x [rows, in_f]` BF16.
    unsafe {
        gpu.cublas_lt.matmul_bf16(
            &gpu.stream,
            &mut gpu.workspace,
            d_out_bf16,
            w_ptr,
            d_x_bf16,
            rows,
            in_f,
            out_f,
            false,
            false,
            1.0,
            0.0,
        )?;
    }
    if accum_w_grad && rows > 0 {
        accum_linear_weight_grad(gpu, d_out_bf16, x_bf16, w, rows, out_f, in_f)?;
    }
    Ok(())
}

pub struct CudaLoRALinear {
    pub target_name: String,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
    pub scaling: f32,
    pub scaling_dev: DeviceBuf<f32>,
    pub dropout: f32,
    pub lora_a: CudaParam,
    pub lora_b: CudaParam,
}

impl CudaLoRALinear {
    pub fn from_cpu(gpu: &CudaBackend, l: &LoRALinear) -> Result<Self> {
        let lora_a = CudaParam::from_param(gpu, &l.lora_a, true, true)?;
        let lora_b = CudaParam::from_param(gpu, &l.lora_b, true, true)?;
        let scaling_dev = upload_f32_buf(&gpu.stream, &[l.scaling])?;
        Ok(Self {
            target_name: l.target_name.clone(),
            in_features: l.in_features,
            out_features: l.out_features,
            rank: l.rank,
            alpha: l.alpha,
            scaling: l.scaling,
            scaling_dev,
            dropout: l.dropout,
            lora_a,
            lora_b,
        })
    }

    pub fn sync_to_cpu(&self, dst: &mut LoRALinear) -> Result<()> {
        self.lora_a.download_to_param(&mut dst.lora_a)?;
        self.lora_b.download_to_param(&mut dst.lora_b)
    }

    pub fn zero_grad_async(&self) -> Result<()> {
        self.lora_a.zero_grad_async()?;
        self.lora_b.zero_grad_async()
    }
}

pub struct CudaLoRAAdapter {
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub start_layer: usize,
    pub rank: usize,
    pub alpha: f32,
    pub dropout: f32,
    pub block_attn: Vec<[CudaLoRALinear; 4]>,
    pub predictor_fc1: CudaLoRALinear,
    pub predictor_fc2: CudaLoRALinear,
    pub latent_in_proj: CudaLoRALinear,
}

impl CudaLoRAAdapter {
    pub fn from_cpu(gpu: &CudaBackend, l: &LoRAAdapter) -> Result<Self> {
        let mut block_attn = Vec::with_capacity(l.block_attn.len());
        for slot in &l.block_attn {
            block_attn.push([
                CudaLoRALinear::from_cpu(gpu, &slot[0])?,
                CudaLoRALinear::from_cpu(gpu, &slot[1])?,
                CudaLoRALinear::from_cpu(gpu, &slot[2])?,
                CudaLoRALinear::from_cpu(gpu, &slot[3])?,
            ]);
        }
        Ok(Self {
            n_layers: l.n_layers,
            d_model: l.d_model,
            d_ff: l.d_ff,
            start_layer: l.start_layer,
            rank: l.rank,
            alpha: l.alpha,
            dropout: l.dropout,
            block_attn,
            predictor_fc1: CudaLoRALinear::from_cpu(gpu, &l.predictor_fc1)?,
            predictor_fc2: CudaLoRALinear::from_cpu(gpu, &l.predictor_fc2)?,
            latent_in_proj: CudaLoRALinear::from_cpu(gpu, &l.latent_in_proj)?,
        })
    }

    pub fn sync_to_cpu(&self, dst: &mut LoRAAdapter) -> Result<()> {
        for (src, d) in self.block_attn.iter().zip(dst.block_attn.iter_mut()) {
            for i in 0..4 {
                src[i].sync_to_cpu(&mut d[i])?;
            }
        }
        self.predictor_fc1.sync_to_cpu(&mut dst.predictor_fc1)?;
        self.predictor_fc2.sync_to_cpu(&mut dst.predictor_fc2)?;
        self.latent_in_proj.sync_to_cpu(&mut dst.latent_in_proj)
    }

    pub fn block_lora(
        &self,
        layer_idx: usize,
    ) -> Option<(
        &CudaLoRALinear,
        &CudaLoRALinear,
        &CudaLoRALinear,
        &CudaLoRALinear,
    )> {
        if layer_idx < self.start_layer {
            return None;
        }
        let slot = &self.block_attn[layer_idx - self.start_layer];
        Some((&slot[0], &slot[1], &slot[2], &slot[3]))
    }

    pub fn block_lora_mut(
        &mut self,
        layer_idx: usize,
    ) -> Option<(
        &mut CudaLoRALinear,
        &mut CudaLoRALinear,
        &mut CudaLoRALinear,
        &mut CudaLoRALinear,
    )> {
        if layer_idx < self.start_layer {
            return None;
        }
        let slot = &mut self.block_attn[layer_idx - self.start_layer];
        let [q, k, v, o] = slot;
        Some((q, k, v, o))
    }

    pub fn zero_grad_async(&self) -> Result<()> {
        for slot in &self.block_attn {
            for l in slot {
                l.zero_grad_async()?;
            }
        }
        self.predictor_fc1.zero_grad_async()?;
        self.predictor_fc2.zero_grad_async()?;
        self.latent_in_proj.zero_grad_async()
    }

    pub fn params(&self) -> Vec<&CudaParam> {
        let mut out = Vec::with_capacity(self.block_attn.len() * 8 + 6);
        for slot in &self.block_attn {
            for l in slot {
                out.push(&l.lora_a);
                out.push(&l.lora_b);
            }
        }
        out.push(&self.predictor_fc1.lora_a);
        out.push(&self.predictor_fc1.lora_b);
        out.push(&self.predictor_fc2.lora_a);
        out.push(&self.predictor_fc2.lora_b);
        out.push(&self.latent_in_proj.lora_a);
        out.push(&self.latent_in_proj.lora_b);
        out
    }

    pub fn params_mut(&mut self) -> Vec<&mut CudaParam> {
        let mut out = Vec::with_capacity(self.block_attn.len() * 8 + 6);
        for slot in &mut self.block_attn {
            for l in slot {
                out.push(&mut l.lora_a);
                out.push(&mut l.lora_b);
            }
        }
        out.push(&mut self.predictor_fc1.lora_a);
        out.push(&mut self.predictor_fc1.lora_b);
        out.push(&mut self.predictor_fc2.lora_a);
        out.push(&mut self.predictor_fc2.lora_b);
        out.push(&mut self.latent_in_proj.lora_a);
        out.push(&mut self.latent_in_proj.lora_b);
        out
    }
}

struct CudaLoRALinearCache {
    dropped_in: Option<DeviceBuf<u16>>,
    h: DeviceBuf<u16>,
    had_dropout: bool,
    philox_seed: u64,
    philox_step: u64,
    philox_offset: u64,
}

#[allow(clippy::too_many_arguments)]
fn linear_lora_fwd_bf16(
    gpu: &mut CudaBackend,
    x_bf16: u64,
    w: &CudaParam,
    rows: usize,
    out_bf16: u64,
    lora: Option<&CudaLoRALinear>,
    training: bool,
    philox_seed: u64,
    philox_step: u64,
    philox_offset: &mut u64,
) -> Result<Option<CudaLoRALinearCache>> {
    linear_fwd_bf16(gpu, x_bf16, w, rows, out_bf16)?;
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

    let had_dropout = training && l.dropout > 0.0;
    let saved_offset = *philox_offset;
    let dropped_in = if had_dropout {
        *philox_offset = philox_offset.wrapping_add(1);
        let d_in = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * in_f)?;
        // SAFETY: `x_bf16` and `d_in` hold `rows * in_f` BF16 elements.
        unsafe {
            gpu.launch_dropout_fwd(
                x_bf16,
                rows * in_f,
                l.dropout,
                philox_seed,
                philox_step,
                saved_offset,
                None,
                d_in.ptr(),
            )?;
        }
        Some(d_in)
    } else {
        None
    };

    let lora_in_ptr = dropped_in.as_ref().map_or(x_bf16, DeviceBuf::ptr);
    let h = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * l.rank)?;
    let delta = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * out_f)?;
    let delta_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows * out_f)?;
    let a_ptr = l.lora_a.bf16_ptr()?;
    let b_ptr = l.lora_b.bf16_ptr()?;
    // SAFETY: Dimensions match `[rows, in_f] @ [rank, in_f]^T -> [rows, rank] @ [out_f, rank]^T -> [rows, out_f]`.
    unsafe {
        gpu.cublas_lt.matmul_bf16(
            &gpu.stream,
            &mut gpu.workspace,
            lora_in_ptr,
            a_ptr,
            h.ptr(),
            rows,
            l.rank,
            in_f,
            false,
            true,
            1.0,
            0.0,
        )?;
        gpu.cublas_lt.matmul_bf16(
            &gpu.stream,
            &mut gpu.workspace,
            h.ptr(),
            b_ptr,
            delta.ptr(),
            rows,
            out_f,
            l.rank,
            false,
            true,
            1.0,
            0.0,
        )?;
        gpu.launch_bf16_to_f32(delta.ptr(), rows * out_f, delta_f32.ptr())?;
        gpu.launch_add_scaled_f32_to_bf16(
            out_bf16,
            delta_f32.ptr(),
            l.scaling,
            rows * out_f,
            out_bf16,
        )?;
    }

    Ok(Some(CudaLoRALinearCache {
        dropped_in,
        h,
        had_dropout,
        philox_seed,
        philox_step,
        philox_offset: saved_offset,
    }))
}

#[allow(clippy::too_many_arguments)]
fn linear_lora_bwd_bf16(
    gpu: &mut CudaBackend,
    d_out_bf16: u64,
    x_bf16: u64,
    w: &mut CudaParam,
    rows: usize,
    d_x_bf16: u64,
    accum_base_grad: bool,
    lora: Option<&mut CudaLoRALinear>,
    lora_cache: Option<&CudaLoRALinearCache>,
) -> Result<()> {
    linear_bwd_bf16(gpu, d_out_bf16, x_bf16, w, rows, d_x_bf16, accum_base_grad)?;
    let (Some(l), Some(lc)) = (lora, lora_cache) else {
        return Ok(());
    };
    if rows == 0 {
        return Ok(());
    }
    let (out_f, in_f) = w.linear_dims()?;
    let lora_in_ptr = lc.dropped_in.as_ref().map_or(x_bf16, DeviceBuf::ptr);

    let d_delta = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * out_f)?;
    let d_h = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * l.rank)?;
    let d_lora_in = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * in_f)?;

    // SAFETY: `d_delta = d_out * scaling` (device scalar `l.scaling_dev`).
    unsafe {
        gpu.launch_scale_by_f32_ptr_bf16(
            d_out_bf16,
            l.scaling_dev.ptr(),
            rows * out_f,
            d_delta.ptr(),
        )?;
    }

    // d_B += d_delta^T @ h
    accum_linear_weight_grad(
        gpu,
        d_delta.ptr(),
        lc.h.ptr(),
        &mut l.lora_b,
        rows,
        out_f,
        l.rank,
    )?;

    // d_h = d_delta @ B
    let b_ptr = l.lora_b.bf16_ptr()?;
    // SAFETY: `d_delta [rows, out_f]`, `B [out_f, rank]`, `d_h [rows, rank]`.
    unsafe {
        gpu.cublas_lt.matmul_bf16(
            &gpu.stream,
            &mut gpu.workspace,
            d_delta.ptr(),
            b_ptr,
            d_h.ptr(),
            rows,
            l.rank,
            out_f,
            false,
            false,
            1.0,
            0.0,
        )?;
    }

    // d_A += d_h^T @ lora_in
    accum_linear_weight_grad(
        gpu,
        d_h.ptr(),
        lora_in_ptr,
        &mut l.lora_a,
        rows,
        l.rank,
        in_f,
    )?;

    // d_lora_in = d_h @ A
    let a_ptr = l.lora_a.bf16_ptr()?;
    // SAFETY: `d_h [rows, rank]`, `A [rank, in_f]`, `d_lora_in [rows, in_f]`.
    unsafe {
        gpu.cublas_lt.matmul_bf16(
            &gpu.stream,
            &mut gpu.workspace,
            d_h.ptr(),
            a_ptr,
            d_lora_in.ptr(),
            rows,
            in_f,
            l.rank,
            false,
            false,
            1.0,
            0.0,
        )?;
    }

    if lc.had_dropout {
        let d_x_lora = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * in_f)?;
        // SAFETY: Regenerates exact Philox mask from forward `(seed, step, offset)`.
        unsafe {
            gpu.launch_dropout_bwd(
                d_lora_in.ptr(),
                None,
                rows * in_f,
                l.dropout,
                lc.philox_seed,
                lc.philox_step,
                lc.philox_offset,
                d_x_lora.ptr(),
            )?;
            gpu.launch_add_bf16(d_x_bf16, d_x_lora.ptr(), rows * in_f, d_x_bf16)?;
        }
    } else {
        // SAFETY: Aliasing `out == a` is permitted in `add_bf16_kernel`.
        unsafe {
            gpu.launch_add_bf16(d_x_bf16, d_lora_in.ptr(), rows * in_f, d_x_bf16)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// SiLU via SwiGLU(gate, ones_bf16)
// ---------------------------------------------------------------------------

fn silu_fwd_bf16(gpu: &CudaBackend, x: u64, ones_bf16: u64, n: usize, out: u64) -> Result<()> {
    // SAFETY: `x`, `ones_bf16`, and `out` all hold `n` BF16 elements.
    unsafe { gpu.launch_swiglu_fwd(x, ones_bf16, n, out) }
}

fn silu_bwd_bf16(
    gpu: &CudaBackend,
    d_out: u64,
    x: u64,
    ones_bf16: u64,
    n: usize,
    d_x: u64,
    scratch_dup: u64,
) -> Result<()> {
    // SAFETY: All buffers hold `n` BF16 elements; `d_up` is written into `scratch_dup` and discarded.
    unsafe { gpu.launch_swiglu_bwd(d_out, x, ones_bf16, n, d_x, scratch_dup) }
}

// ---------------------------------------------------------------------------
// RoPE table helper on GPU
// ---------------------------------------------------------------------------

struct CudaRopeTables {
    head_dim: usize,
    theta: f32,
    max_len: usize,
    cos: DeviceBuf<f32>,
    sin: DeviceBuf<f32>,
}

impl CudaRopeTables {
    fn new(stream: &Rc<CudaStream>, max_len: usize, head_dim: usize, theta: f32) -> Result<Self> {
        let (cos_h, sin_h) = build_rope_tables(max_len, head_dim, theta);
        Ok(Self {
            head_dim,
            theta,
            max_len,
            cos: upload_f32_buf(stream, &cos_h)?,
            sin: upload_f32_buf(stream, &sin_h)?,
        })
    }

    fn ensure_len(&mut self, stream: &Rc<CudaStream>, needed: usize) -> Result<()> {
        if needed <= self.max_len {
            return Ok(());
        }
        let (cos_h, sin_h) = build_rope_tables(needed, self.head_dim, self.theta);
        self.cos = upload_f32_buf(stream, &cos_h)?;
        self.sin = upload_f32_buf(stream, &sin_h)?;
        self.max_len = needed;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// GPU-resident TransformerBlock
// ---------------------------------------------------------------------------

pub struct CudaTransformerBlock {
    pub attn_norm: CudaParam,
    pub q_proj: CudaParam,
    pub k_proj: CudaParam,
    pub v_proj: CudaParam,
    pub o_proj: CudaParam,
    pub mlp_norm: CudaParam,
    pub gate_proj: CudaParam,
    pub up_proj: CudaParam,
    pub down_proj: CudaParam,
}

struct CudaBlockPrefillCache {
    x_in: DeviceBuf<u16>,
    attn_norm_out: DeviceBuf<u16>,
    attn_inv_rms: DeviceBuf<f32>,
    q_rot: DeviceBuf<u16>,
    k_rot: DeviceBuf<u16>,
    v_bhsd: DeviceBuf<u16>,
    attn_out_bhsd: DeviceBuf<u16>,
    attn_lse: DeviceBuf<f32>,
    attn_out_bshd: DeviceBuf<u16>,
    x_mid: DeviceBuf<u16>,
    mlp_norm_out: DeviceBuf<u16>,
    mlp_inv_rms: DeviceBuf<f32>,
    gate: DeviceBuf<u16>,
    up: DeviceBuf<u16>,
    swiglu_out: DeviceBuf<u16>,
    lora_q: Option<CudaLoRALinearCache>,
    lora_k: Option<CudaLoRALinearCache>,
    lora_v: Option<CudaLoRALinearCache>,
    lora_o: Option<CudaLoRALinearCache>,
}

struct CudaStepBlockCache {
    x_in: DeviceBuf<u16>,
    attn_norm_out: DeviceBuf<u16>,
    attn_inv_rms: DeviceBuf<f32>,
    q_step_rot: DeviceBuf<u16>,
    attn_out_step: DeviceBuf<u16>,
    attn_lse_step: DeviceBuf<f32>,
    x_mid: DeviceBuf<u16>,
    mlp_norm_out: DeviceBuf<u16>,
    mlp_inv_rms: DeviceBuf<f32>,
    gate: DeviceBuf<u16>,
    up: DeviceBuf<u16>,
    swiglu_out: DeviceBuf<u16>,
    lora_q: Option<CudaLoRALinearCache>,
    lora_k: Option<CudaLoRALinearCache>,
    lora_v: Option<CudaLoRALinearCache>,
    lora_o: Option<CudaLoRALinearCache>,
}

impl CudaTransformerBlock {
    fn from_cpu(gpu: &CudaBackend, blk: &TransformerBlock, with_grad: bool) -> Result<Self> {
        Ok(Self {
            attn_norm: CudaParam::from_param(gpu, &blk.attn_norm, false, with_grad)?,
            q_proj: CudaParam::from_param(gpu, &blk.q_proj, true, with_grad)?,
            k_proj: CudaParam::from_param(gpu, &blk.k_proj, true, with_grad)?,
            v_proj: CudaParam::from_param(gpu, &blk.v_proj, true, with_grad)?,
            o_proj: CudaParam::from_param(gpu, &blk.o_proj, true, with_grad)?,
            mlp_norm: CudaParam::from_param(gpu, &blk.mlp_norm, false, with_grad)?,
            gate_proj: CudaParam::from_param(gpu, &blk.gate_proj, true, with_grad)?,
            up_proj: CudaParam::from_param(gpu, &blk.up_proj, true, with_grad)?,
            down_proj: CudaParam::from_param(gpu, &blk.down_proj, true, with_grad)?,
        })
    }

    fn sync_to_cpu(&self, dst: &mut TransformerBlock) -> Result<()> {
        self.attn_norm.download_to_param(&mut dst.attn_norm)?;
        self.q_proj.download_to_param(&mut dst.q_proj)?;
        self.k_proj.download_to_param(&mut dst.k_proj)?;
        self.v_proj.download_to_param(&mut dst.v_proj)?;
        self.o_proj.download_to_param(&mut dst.o_proj)?;
        self.mlp_norm.download_to_param(&mut dst.mlp_norm)?;
        self.gate_proj.download_to_param(&mut dst.gate_proj)?;
        self.up_proj.download_to_param(&mut dst.up_proj)?;
        self.down_proj.download_to_param(&mut dst.down_proj)
    }

    fn params(&self) -> [&CudaParam; 9] {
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

    fn params_mut(&mut self) -> [&mut CudaParam; 9] {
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
    fn forward_prefill(
        &self,
        gpu: &mut CudaBackend,
        x_in: &DeviceBuf<u16>,
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        d_ff: usize,
        eps: f32,
        is_causal: bool,
        valid_lens_dev: Option<&DeviceBuf<i32>>,
        rope: &CudaRopeTables,
        zero_pos_offsets: &DeviceBuf<i32>,
        cache_cap: usize,
        k_cache_ptr: Option<u64>,
        v_cache_ptr: Option<u64>,
        lora_qkv_o: Option<(
            &CudaLoRALinear,
            &CudaLoRALinear,
            &CudaLoRALinear,
            &CudaLoRALinear,
        )>,
        training: bool,
        philox_seed: u64,
        philox_step: u64,
        philox_offset: &mut u64,
    ) -> Result<(DeviceBuf<u16>, CudaBlockPrefillCache)> {
        let d_model = h * hd;
        let rows = b * t;
        let n = rows * d_model;
        let ff_n = rows * d_ff;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        let attn_norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let attn_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        // SAFETY: Buffers match `[rows, d_model]`, `[d_model]`, `[rows]`.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                x_in.ptr(),
                self.attn_norm.f32_master.ptr(),
                rows,
                d_model,
                eps,
                attn_norm_out.ptr(),
                attn_inv_rms.ptr(),
            )?;
        }

        let (lq, lk, lv, lo) = match lora_qkv_o {
            Some((q, k, v, o)) => (Some(q), Some(k), Some(v), Some(o)),
            None => (None, None, None, None),
        };
        let q_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let k_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let v_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let lora_q = linear_lora_fwd_bf16(
            gpu,
            attn_norm_out.ptr(),
            &self.q_proj,
            rows,
            q_bshd.ptr(),
            lq,
            training,
            philox_seed,
            philox_step,
            philox_offset,
        )?;
        let lora_k = linear_lora_fwd_bf16(
            gpu,
            attn_norm_out.ptr(),
            &self.k_proj,
            rows,
            k_bshd.ptr(),
            lk,
            training,
            philox_seed,
            philox_step,
            philox_offset,
        )?;
        let lora_v = linear_lora_fwd_bf16(
            gpu,
            attn_norm_out.ptr(),
            &self.v_proj,
            rows,
            v_bshd.ptr(),
            lv,
            training,
            philox_seed,
            philox_step,
            philox_offset,
        )?;

        let q_rot = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let k_rot = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let v_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let attn_out_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let attn_lse = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), b * h * t)?;
        let attn_out_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;

        // SAFETY: All tensors hold `[b, h, t, hd]` (or `[b, t, h*hd]`) BF16 and `[b, h, t]` FP32.
        unsafe {
            gpu.launch_bshd_to_bhsd_bf16(q_bshd.ptr(), b, t, h, hd, q_rot.ptr())?;
            gpu.launch_bshd_to_bhsd_bf16(k_bshd.ptr(), b, t, h, hd, k_rot.ptr())?;
            gpu.launch_bshd_to_bhsd_bf16(v_bshd.ptr(), b, t, h, hd, v_bhsd.ptr())?;
            gpu.launch_rope_inplace(
                q_rot.ptr(),
                rope.cos.ptr(),
                rope.sin.ptr(),
                zero_pos_offsets.ptr(),
                b,
                t,
                h,
                hd,
                rope.max_len,
                false,
            )?;
            gpu.launch_rope_inplace(
                k_rot.ptr(),
                rope.cos.ptr(),
                rope.sin.ptr(),
                zero_pos_offsets.ptr(),
                b,
                t,
                h,
                hd,
                rope.max_len,
                false,
            )?;
            gpu.launch_flash_attn_prefill_fwd(
                q_rot.ptr(),
                k_rot.ptr(),
                v_bhsd.ptr(),
                b,
                t,
                h,
                hd,
                is_causal,
                valid_lens_dev.map(DeviceBuf::ptr),
                cache_cap,
                k_cache_ptr,
                v_cache_ptr,
                attn_scale,
                attn_out_bhsd.ptr(),
                attn_lse.ptr(),
            )?;
            gpu.launch_bhsd_to_bshd_bf16(attn_out_bhsd.ptr(), b, h, t, hd, attn_out_bshd.ptr())?;
        }

        let o_proj_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let lora_o = linear_lora_fwd_bf16(
            gpu,
            attn_out_bshd.ptr(),
            &self.o_proj,
            rows,
            o_proj_out.ptr(),
            lo,
            training,
            philox_seed,
            philox_step,
            philox_offset,
        )?;

        let x_mid = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let mlp_norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let mlp_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        // SAFETY: Buffers match `[rows, d_model]`.
        unsafe {
            gpu.launch_add_bf16(x_in.ptr(), o_proj_out.ptr(), n, x_mid.ptr())?;
            gpu.launch_rmsnorm_fwd(
                x_mid.ptr(),
                self.mlp_norm.f32_master.ptr(),
                rows,
                d_model,
                eps,
                mlp_norm_out.ptr(),
                mlp_inv_rms.ptr(),
            )?;
        }

        let gate = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), ff_n)?;
        let up = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), ff_n)?;
        let swiglu_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), ff_n)?;
        let mlp_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        linear_fwd_bf16(gpu, mlp_norm_out.ptr(), &self.gate_proj, rows, gate.ptr())?;
        linear_fwd_bf16(gpu, mlp_norm_out.ptr(), &self.up_proj, rows, up.ptr())?;
        // SAFETY: `gate`, `up`, `swiglu_out` hold `ff_n` BF16 elements.
        unsafe {
            gpu.launch_swiglu_fwd(gate.ptr(), up.ptr(), ff_n, swiglu_out.ptr())?;
        }
        linear_fwd_bf16(gpu, swiglu_out.ptr(), &self.down_proj, rows, mlp_out.ptr())?;

        let x_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Residual add `x_out = x_mid + mlp_out` and optional varlen pad masking.
        unsafe {
            gpu.launch_add_bf16(x_mid.ptr(), mlp_out.ptr(), n, x_out.ptr())?;
            if let Some(vl) = valid_lens_dev {
                gpu.launch_mask_prefix_rows_bf16(x_out.ptr(), vl.ptr(), b, t, d_model)?;
            }
        }

        let x_in_saved = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Non-overlapping copy saving block input for RMSNorm backward.
        unsafe {
            gpu.stream
                .memcpy_d2d_async(x_in_saved.ptr(), x_in.ptr(), n * 2)?
        };

        Ok((
            x_out,
            CudaBlockPrefillCache {
                x_in: x_in_saved,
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
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_prefill(
        &mut self,
        gpu: &mut CudaBackend,
        d_x_out: &DeviceBuf<u16>,
        cache: &CudaBlockPrefillCache,
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        d_ff: usize,
        is_causal: bool,
        valid_lens_dev: Option<&DeviceBuf<i32>>,
        rope: &CudaRopeTables,
        zero_pos_offsets: &DeviceBuf<i32>,
        kv_dk_layer_ptr: Option<u64>,
        kv_dv_layer_ptr: Option<u64>,
        kv_seq_cap: usize,
        accum_base_grad: bool,
        zero_norm_dw: &DeviceBuf<f32>,
        mut lora_qkv_o: Option<(
            &mut CudaLoRALinear,
            &mut CudaLoRALinear,
            &mut CudaLoRALinear,
            &mut CudaLoRALinear,
        )>,
    ) -> Result<DeviceBuf<u16>> {
        let d_model = h * hd;
        let rows = b * t;
        let n = rows * d_model;
        let ff_n = rows * d_ff;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        let d_out_masked = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Copy `d_x_out` and mask padded positions to 0.
        unsafe {
            gpu.stream
                .memcpy_d2d_async(d_out_masked.ptr(), d_x_out.ptr(), n * 2)?;
            if let Some(vl) = valid_lens_dev {
                gpu.launch_mask_prefix_rows_bf16(d_out_masked.ptr(), vl.ptr(), b, t, d_model)?;
            }
        }

        // MLP backward
        let d_swiglu = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), ff_n)?;
        linear_bwd_bf16(
            gpu,
            d_out_masked.ptr(),
            cache.swiglu_out.ptr(),
            &mut self.down_proj,
            rows,
            d_swiglu.ptr(),
            accum_base_grad,
        )?;
        let d_gate = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), ff_n)?;
        let d_up = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), ff_n)?;
        // SAFETY: `d_swiglu`, `gate`, `up`, `d_gate`, `d_up` hold `ff_n` BF16 elements.
        unsafe {
            gpu.launch_swiglu_bwd(
                d_swiglu.ptr(),
                cache.gate.ptr(),
                cache.up.ptr(),
                ff_n,
                d_gate.ptr(),
                d_up.ptr(),
            )?;
        }

        let d_mlp_norm_g = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let d_mlp_norm_u = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        linear_bwd_bf16(
            gpu,
            d_gate.ptr(),
            cache.mlp_norm_out.ptr(),
            &mut self.gate_proj,
            rows,
            d_mlp_norm_g.ptr(),
            accum_base_grad,
        )?;
        linear_bwd_bf16(
            gpu,
            d_up.ptr(),
            cache.mlp_norm_out.ptr(),
            &mut self.up_proj,
            rows,
            d_mlp_norm_u.ptr(),
            accum_base_grad,
        )?;

        let d_x_mid = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let dw_mlp_ptr = if accum_base_grad {
            self.mlp_norm.grad_ptr()?
        } else {
            zero_norm_dw.ptr()
        };
        // SAFETY: Fused residual add `d_x_mid = rmsnorm_bwd(...) + d_out_masked`.
        unsafe {
            gpu.launch_add_bf16(
                d_mlp_norm_g.ptr(),
                d_mlp_norm_u.ptr(),
                n,
                d_mlp_norm_g.ptr(),
            )?;
            gpu.launch_rmsnorm_bwd(
                d_mlp_norm_g.ptr(),
                cache.x_mid.ptr(),
                self.mlp_norm.f32_master.ptr(),
                cache.mlp_inv_rms.ptr(),
                Some(d_out_masked.ptr()),
                rows,
                d_model,
                d_x_mid.ptr(),
                dw_mlp_ptr,
            )?;
        }

        // Attention o_proj backward
        let d_attn_out_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let lo = lora_qkv_o.as_mut().map(|tup| &mut *tup.3);
        linear_lora_bwd_bf16(
            gpu,
            d_x_mid.ptr(),
            cache.attn_out_bshd.ptr(),
            &mut self.o_proj,
            rows,
            d_attn_out_bshd.ptr(),
            accum_base_grad,
            lo,
            cache.lora_o.as_ref(),
        )?;

        let d_attn_out_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let d_q_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Transpose BSHD -> BHSD.
        unsafe {
            gpu.launch_bshd_to_bhsd_bf16(
                d_attn_out_bshd.ptr(),
                b,
                t,
                h,
                hd,
                d_attn_out_bhsd.ptr(),
            )?;
        }

        // When paired with rollout StaticKvArena FP32 dk/dv caches, accumulate directly into them
        // (stride = kv_seq_cap) and slice strictly [0..valid_lens[bi]] afterwards!
        let d_k_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let d_v_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        if let (Some(kv_dk), Some(kv_dv)) = (kv_dk_layer_ptr, kv_dv_layer_ptr) {
            let d_k_bshd_tmp = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
            // SAFETY: `kv_dk`/`kv_dv` hold FP32 `[b, h, kv_seq_cap, hd]`; slicing zeros `>= valid_lens[bi]`.
            unsafe {
                gpu.launch_flash_attn_prefill_bwd(
                    d_attn_out_bhsd.ptr(),
                    cache.q_rot.ptr(),
                    cache.k_rot.ptr(),
                    cache.v_bhsd.ptr(),
                    cache.attn_out_bhsd.ptr(),
                    cache.attn_lse.ptr(),
                    b,
                    t,
                    h,
                    hd,
                    is_causal,
                    valid_lens_dev.map(DeviceBuf::ptr),
                    kv_seq_cap,
                    attn_scale,
                    d_q_bhsd.ptr(),
                    kv_dk,
                    kv_dv,
                )?;
                gpu.launch_bhsd_f32_to_bshd_bf16(
                    kv_dk,
                    b,
                    h,
                    kv_seq_cap,
                    t,
                    hd,
                    valid_lens_dev.map(DeviceBuf::ptr),
                    d_k_bshd_tmp.ptr(),
                )?;
                gpu.launch_bshd_to_bhsd_bf16(d_k_bshd_tmp.ptr(), b, t, h, hd, d_k_bhsd.ptr())?;
                gpu.launch_bhsd_f32_to_bshd_bf16(
                    kv_dv,
                    b,
                    h,
                    kv_seq_cap,
                    t,
                    hd,
                    valid_lens_dev.map(DeviceBuf::ptr),
                    d_v_bshd.ptr(),
                )?;
            }
        } else {
            let d_k_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), n)?;
            let d_v_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), n)?;
            // SAFETY: Packed `[b, h, t, hd]` FP32 `d_k_f32`/`d_v_f32`.
            unsafe {
                gpu.launch_flash_attn_prefill_bwd(
                    d_attn_out_bhsd.ptr(),
                    cache.q_rot.ptr(),
                    cache.k_rot.ptr(),
                    cache.v_bhsd.ptr(),
                    cache.attn_out_bhsd.ptr(),
                    cache.attn_lse.ptr(),
                    b,
                    t,
                    h,
                    hd,
                    is_causal,
                    valid_lens_dev.map(DeviceBuf::ptr),
                    t,
                    attn_scale,
                    d_q_bhsd.ptr(),
                    d_k_f32.ptr(),
                    d_v_f32.ptr(),
                )?;
                gpu.launch_f32_to_bf16(d_k_f32.ptr(), n, d_k_bhsd.ptr())?;
                gpu.launch_bhsd_f32_to_bshd_bf16(
                    d_v_f32.ptr(),
                    b,
                    h,
                    t,
                    t,
                    hd,
                    valid_lens_dev.map(DeviceBuf::ptr),
                    d_v_bshd.ptr(),
                )?;
            }
        }

        let d_q_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let d_k_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Inverse RoPE on `d_q`/`d_k` in BHSD, then transpose to BSHD and mask padded rows.
        unsafe {
            gpu.launch_rope_inplace(
                d_q_bhsd.ptr(),
                rope.cos.ptr(),
                rope.sin.ptr(),
                zero_pos_offsets.ptr(),
                b,
                t,
                h,
                hd,
                rope.max_len,
                true,
            )?;
            gpu.launch_rope_inplace(
                d_k_bhsd.ptr(),
                rope.cos.ptr(),
                rope.sin.ptr(),
                zero_pos_offsets.ptr(),
                b,
                t,
                h,
                hd,
                rope.max_len,
                true,
            )?;
            gpu.launch_bhsd_to_bshd_bf16(d_q_bhsd.ptr(), b, h, t, hd, d_q_bshd.ptr())?;
            gpu.launch_bhsd_to_bshd_bf16(d_k_bhsd.ptr(), b, h, t, hd, d_k_bshd.ptr())?;
            if let Some(vl) = valid_lens_dev {
                gpu.launch_mask_prefix_rows_bf16(d_q_bshd.ptr(), vl.ptr(), b, t, d_model)?;
                gpu.launch_mask_prefix_rows_bf16(d_k_bshd.ptr(), vl.ptr(), b, t, d_model)?;
                gpu.launch_mask_prefix_rows_bf16(d_v_bshd.ptr(), vl.ptr(), b, t, d_model)?;
            }
        }

        let (lq, lk, lv) = match lora_qkv_o.as_mut() {
            Some((q, k, v, _)) => (Some(&mut **q), Some(&mut **k), Some(&mut **v)),
            None => (None, None, None),
        };
        let d_an_q = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let d_an_k = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let d_an_v = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        linear_lora_bwd_bf16(
            gpu,
            d_q_bshd.ptr(),
            cache.attn_norm_out.ptr(),
            &mut self.q_proj,
            rows,
            d_an_q.ptr(),
            accum_base_grad,
            lq,
            cache.lora_q.as_ref(),
        )?;
        linear_lora_bwd_bf16(
            gpu,
            d_k_bshd.ptr(),
            cache.attn_norm_out.ptr(),
            &mut self.k_proj,
            rows,
            d_an_k.ptr(),
            accum_base_grad,
            lk,
            cache.lora_k.as_ref(),
        )?;
        linear_lora_bwd_bf16(
            gpu,
            d_v_bshd.ptr(),
            cache.attn_norm_out.ptr(),
            &mut self.v_proj,
            rows,
            d_an_v.ptr(),
            accum_base_grad,
            lv,
            cache.lora_v.as_ref(),
        )?;

        let d_x_in = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let dw_attn_ptr = if accum_base_grad {
            self.attn_norm.grad_ptr()?
        } else {
            zero_norm_dw.ptr()
        };
        // SAFETY: Sum Q/K/V norm grads, fused residual add with `d_x_mid`, then mask padded rows.
        unsafe {
            gpu.launch_add_bf16(d_an_q.ptr(), d_an_k.ptr(), n, d_an_q.ptr())?;
            gpu.launch_add_bf16(d_an_q.ptr(), d_an_v.ptr(), n, d_an_q.ptr())?;
            gpu.launch_rmsnorm_bwd(
                d_an_q.ptr(),
                cache.x_in.ptr(),
                self.attn_norm.f32_master.ptr(),
                cache.attn_inv_rms.ptr(),
                Some(d_x_mid.ptr()),
                rows,
                d_model,
                d_x_in.ptr(),
                dw_attn_ptr,
            )?;
            if let Some(vl) = valid_lens_dev {
                gpu.launch_mask_prefix_rows_bf16(d_x_in.ptr(), vl.ptr(), b, t, d_model)?;
            }
        }
        Ok(d_x_in)
    }
}

// ---------------------------------------------------------------------------
// GPU-resident JEPAReasoner
// ---------------------------------------------------------------------------

struct CudaHybridNormCache {
    x_in: DeviceBuf<u16>,
    rms_out: DeviceBuf<f32>,
    inv_rms: DeviceBuf<f32>,
    l2_norm: DeviceBuf<f32>,
}

struct CudaPredictorCache {
    z_in: DeviceBuf<u16>,
    norm_out: DeviceBuf<u16>,
    inv_rms: DeviceBuf<f32>,
    h1: DeviceBuf<u16>,
    a1: DeviceBuf<u16>,
    sum_zh: DeviceBuf<u16>,
    l2_norm: DeviceBuf<f32>,
    lora_fc1: Option<CudaLoRALinearCache>,
    lora_fc2: Option<CudaLoRALinearCache>,
}

struct CudaLatentInProjCache {
    z_in: DeviceBuf<u16>,
    proj_out: DeviceBuf<u16>,
    norm_out: DeviceBuf<u16>,
    inv_rms: DeviceBuf<f32>,
    lora_proj: Option<CudaLoRALinearCache>,
}

struct CudaRolloutStepCache {
    active_dev: DeviceBuf<i32>,
    pos_offsets_dev: DeviceBuf<i32>,
    in_proj: CudaLatentInProjCache,
    blocks: Vec<CudaStepBlockCache>,
    h_mid: Option<DeviceBuf<u16>>,
    z_mid_norm: Option<DeviceBuf<f32>>,
    norm_f: CudaHybridNormCache,
    predictor: CudaPredictorCache,
}

enum CudaPrefillBlockState {
    Saved(Vec<CudaBlockPrefillCache>),
    Checkpointed {
        layer_inputs: Vec<DeviceBuf<u16>>,
        layer_philox_offsets: Vec<u64>,
        training: bool,
        philox_seed: u64,
        philox_step: u64,
    },
}

pub struct CudaRolloutOutput {
    pub z_enc_prefix: DeviceBuf<u16>,
    pub p_prefix: DeviceBuf<u16>,
    pub z_enc_rollout: DeviceBuf<u16>,
    pub p_rollout: DeviceBuf<u16>,
    pub z_mid_rollout: Option<DeviceBuf<u16>>,
    pub batch_size: usize,
    pub t_max: usize,
    pub max_steps: usize,
}

pub struct CudaRolloutCache {
    pub batch_size: usize,
    pub t_max: usize,
    pub max_steps: usize,
    pub cache_cap: usize,
    pub return_mid: bool,
    pub mid_idx: usize,
    pub used_step_boundary_emb: bool,
    pub has_any_rollout: Vec<bool>,
    t0s_dev: DeviceBuf<i32>,
    has_rollout_dev: DeviceBuf<i32>,
    zero_pos_offsets: DeviceBuf<i32>,
    prefix_ids_dev: DeviceBuf<u32>,
    prefix_blocks: CudaPrefillBlockState,
    prefix_norm_f: CudaHybridNormCache,
    prefix_predictor: CudaPredictorCache,
    steps: Vec<CudaRolloutStepCache>,
}

pub struct CudaEncodeCache {
    pub batch_size: usize,
    pub seq_len: usize,
    input_ids_dev: DeviceBuf<u32>,
    valid_lens_dev: Option<DeviceBuf<i32>>,
    zero_pos_offsets: DeviceBuf<i32>,
    blocks: CudaPrefillBlockState,
    norm_f: CudaHybridNormCache,
}

pub struct CudaPredictCache {
    pub rows: usize,
    inner: CudaPredictorCache,
}

impl CudaPredictCache {
    pub fn l2_norm(&self) -> &DeviceBuf<f32> {
        &self.inner.l2_norm
    }
}

impl CudaRolloutCache {
    pub fn t0s_dev(&self) -> &DeviceBuf<i32> {
        &self.t0s_dev
    }

    pub fn prefix_l2_norm(&self) -> &DeviceBuf<f32> {
        &self.prefix_predictor.l2_norm
    }

    /// Packs per-step pre-L2 predictor norms into contiguous FP32 `[batch_size, max_steps]` on GPU.
    /// Zero D2H syncs.
    pub fn pack_rollout_l2_norm_f32(&self, gpu: &CudaBackend) -> Result<DeviceBuf<f32>> {
        let total = self.batch_size * self.max_steps;
        let out = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), total)?;
        for (s, sc) in self.steps.iter().enumerate() {
            // SAFETY: `sc.predictor.l2_norm` holds `batch_size` FP32 elements; `out` holds `total`.
            unsafe {
                gpu.launch_scatter_rollout_scalar_f32(
                    sc.predictor.l2_norm.ptr(),
                    self.batch_size,
                    self.max_steps,
                    s,
                    out.ptr(),
                )?;
            }
        }
        Ok(out)
    }

    /// Read-only parity trace of the uncheckpointed prefix backbone:
    /// returns `(embed, per_block(post_attn, post_mlp))`.
    pub fn extract_prefix_trace(&self) -> Result<super::PrefixLayerTrace> {
        let saved = match &self.prefix_blocks {
            CudaPrefillBlockState::Saved(v) => v,
            CudaPrefillBlockState::Checkpointed { .. } => {
                return Err(AppError::InvalidInput(
                    "extract_prefix_trace requires prefill_checkpoint=false".to_string(),
                ));
            }
        };
        let embed = match saved.first() {
            Some(b) => download_bf16_to_f32(&b.x_in)?,
            None => download_bf16_to_f32(&self.prefix_norm_f.x_in)?,
        };
        let mut blocks = Vec::with_capacity(saved.len());
        for (i, bc) in saved.iter().enumerate() {
            let post_attn = download_bf16_to_f32(&bc.x_mid)?;
            let post_mlp = if i + 1 < saved.len() {
                download_bf16_to_f32(&saved[i + 1].x_in)?
            } else {
                download_bf16_to_f32(&self.prefix_norm_f.x_in)?
            };
            blocks.push((post_attn, post_mlp));
        }
        Ok((embed, blocks))
    }
}

pub(crate) fn download_bf16_to_f32(buf: &DeviceBuf<u16>) -> Result<Vec<f32>> {
    let hp: HalfPrecision = buf.stream().context().half_precision();
    let mut raw = vec![0u16; buf.len()];
    buf.download(&mut raw)?;
    Ok(raw.into_iter().map(|b| hp.bits_to_f32(b)).collect())
}

/// Host-side trace extracted from `CudaStepHeads::inv_dyn_fwd_bwd` when `trace = true`.
#[derive(Debug, Clone, Default)]
pub struct CudaInvDynTrace {
    pub norm_h: Vec<f32>,
    pub domain_logits: Option<Vec<f32>>,
    pub constraint_logits: Option<Vec<f32>>,
    pub action_logits: Option<Vec<f32>>,
}

/// GPU-resident student-only `StepJEPA` / inverse-dynamics heads (strict FP32 master+grad).
pub struct CudaStepHeads {
    pub step_boundary_emb: CudaParam,
    pub halting_weight: CudaParam,
    pub halting_bias: CudaParam,
    pub inv_fc1: Option<CudaParam>,
    pub inv_norm: Option<CudaParam>,
    pub domain_weight: Option<CudaParam>,
    pub domain_bias: Option<CudaParam>,
    pub constraint_weight: Option<CudaParam>,
    pub constraint_bias: Option<CudaParam>,
    pub action_weight: Option<CudaParam>,
    pub action_bias: Option<CudaParam>,
}

impl CudaStepHeads {
    pub fn from_cpu(gpu: &CudaBackend, cpu: &StepHeads, with_grad: bool) -> Result<Self> {
        let opt_param = |p: &Option<Param>| -> Result<Option<CudaParam>> {
            match p {
                Some(inner) => Ok(Some(CudaParam::from_param(gpu, inner, false, with_grad)?)),
                None => Ok(None),
            }
        };
        Ok(Self {
            step_boundary_emb: CudaParam::from_param(
                gpu,
                &cpu.step_boundary_emb,
                false,
                with_grad,
            )?,
            halting_weight: CudaParam::from_param(gpu, &cpu.halting_weight, false, with_grad)?,
            halting_bias: CudaParam::from_param(gpu, &cpu.halting_bias, false, with_grad)?,
            inv_fc1: opt_param(&cpu.inv_fc1)?,
            inv_norm: opt_param(&cpu.inv_norm)?,
            domain_weight: opt_param(&cpu.domain_weight)?,
            domain_bias: opt_param(&cpu.domain_bias)?,
            constraint_weight: opt_param(&cpu.constraint_weight)?,
            constraint_bias: opt_param(&cpu.constraint_bias)?,
            action_weight: opt_param(&cpu.action_weight)?,
            action_bias: opt_param(&cpu.action_bias)?,
        })
    }

    pub fn has_inv_dynamics(&self) -> bool {
        self.inv_fc1.is_some()
            && self.inv_norm.is_some()
            && (self.domain_weight.is_some()
                || self.constraint_weight.is_some()
                || self.action_weight.is_some())
    }

    pub fn sync_to_cpu(&self, dst: &mut StepHeads) -> Result<()> {
        self.step_boundary_emb
            .download_to_param(&mut dst.step_boundary_emb)?;
        self.halting_weight
            .download_to_param(&mut dst.halting_weight)?;
        self.halting_bias.download_to_param(&mut dst.halting_bias)?;
        let sync_opt = |src: &Option<CudaParam>, dst_p: &mut Option<Param>| -> Result<()> {
            if let (Some(s), Some(d)) = (src, dst_p) {
                s.download_to_param(d)?;
            }
            Ok(())
        };
        sync_opt(&self.inv_fc1, &mut dst.inv_fc1)?;
        sync_opt(&self.inv_norm, &mut dst.inv_norm)?;
        sync_opt(&self.domain_weight, &mut dst.domain_weight)?;
        sync_opt(&self.domain_bias, &mut dst.domain_bias)?;
        sync_opt(&self.constraint_weight, &mut dst.constraint_weight)?;
        sync_opt(&self.constraint_bias, &mut dst.constraint_bias)?;
        sync_opt(&self.action_weight, &mut dst.action_weight)?;
        sync_opt(&self.action_bias, &mut dst.action_bias)
    }

    pub fn params(&self) -> Vec<&CudaParam> {
        let mut out = Vec::with_capacity(11);
        out.push(&self.step_boundary_emb);
        out.push(&self.halting_weight);
        out.push(&self.halting_bias);
        if let Some(ref p) = self.inv_fc1 {
            out.push(p);
        }
        if let Some(ref p) = self.inv_norm {
            out.push(p);
        }
        if let Some(ref p) = self.domain_weight {
            out.push(p);
        }
        if let Some(ref p) = self.domain_bias {
            out.push(p);
        }
        if let Some(ref p) = self.constraint_weight {
            out.push(p);
        }
        if let Some(ref p) = self.constraint_bias {
            out.push(p);
        }
        if let Some(ref p) = self.action_weight {
            out.push(p);
        }
        if let Some(ref p) = self.action_bias {
            out.push(p);
        }
        out
    }

    pub fn params_mut(&mut self) -> Vec<&mut CudaParam> {
        let mut out = Vec::with_capacity(11);
        out.push(&mut self.step_boundary_emb);
        out.push(&mut self.halting_weight);
        out.push(&mut self.halting_bias);
        if let Some(ref mut p) = self.inv_fc1 {
            out.push(p);
        }
        if let Some(ref mut p) = self.inv_norm {
            out.push(p);
        }
        if let Some(ref mut p) = self.domain_weight {
            out.push(p);
        }
        if let Some(ref mut p) = self.domain_bias {
            out.push(p);
        }
        if let Some(ref mut p) = self.constraint_weight {
            out.push(p);
        }
        if let Some(ref mut p) = self.constraint_bias {
            out.push(p);
        }
        if let Some(ref mut p) = self.action_weight {
            out.push(p);
        }
        if let Some(ref mut p) = self.action_bias {
            out.push(p);
        }
        out
    }

    /// Fused strict-FP32 halting head forward + masked BCE backward on GPU.
    /// Accumulates unscaled `lambda_halt * mean_bce` into `metrics[MetricSlot::HaltLoss]` when
    /// `with_metrics == true`; gradients are scaled by `lambda_halt * grad_scale / active_count`.
    #[allow(clippy::too_many_arguments)]
    pub fn halting_fwd_bwd(
        &mut self,
        gpu: &CudaBackend,
        p_step_f32: &DeviceBuf<f32>,
        targets_dev: &DeviceBuf<f32>,
        mask_dev: Option<&DeviceBuf<u8>>,
        rows: usize,
        active_count: usize,
        lambda_halt: f32,
        grad_scale: f32,
        d_p_step_f32: &DeviceBuf<f32>,
        with_metrics: bool,
        trace: bool,
    ) -> Result<Option<Vec<f32>>> {
        let d = self.halting_weight.shape[1];
        let out_logits = if trace {
            Some(DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?)
        } else {
            None
        };
        let accum_grads = grad_scale != 0.0;
        let d_p_opt = accum_grads.then_some(d_p_step_f32.ptr());
        let d_w_opt = if accum_grads {
            Some(self.halting_weight.grad_ptr()?)
        } else {
            None
        };
        let d_b_opt = if accum_grads {
            Some(self.halting_bias.grad_ptr()?)
        } else {
            None
        };
        // SAFETY: `p_step_f32`/`d_p_step_f32` hold `[rows, d]` FP32, `targets_dev` `[rows]` FP32,
        // optional `mask_dev` `[rows]` u8, halting weight `[d]` FP32, bias `[1]` FP32.
        unsafe {
            gpu.launch_halting_bce_fwd_bwd(
                p_step_f32.ptr(),
                self.halting_weight.f32_master.ptr(),
                self.halting_bias.f32_master.ptr(),
                targets_dev.ptr(),
                mask_dev.map(DeviceBuf::ptr),
                rows,
                d,
                active_count,
                lambda_halt,
                grad_scale,
                out_logits.as_ref().map(DeviceBuf::ptr),
                d_p_opt,
                d_w_opt,
                d_b_opt,
                with_metrics.then_some(&gpu.metrics),
                Some(MetricSlot::HaltLoss),
            )?;
        }
        if let Some(buf) = out_logits {
            let mut host = vec![0.0f32; rows];
            buf.download(&mut host)?;
            Ok(Some(host))
        } else {
            Ok(None)
        }
    }

    /// Strict-FP32 inverse-dynamics head forward + masked CE backward on GPU.
    /// Reads `z_q = p_prefix[b, t0[b]-1, :]` and `p0 = p_rollout[b, 0, :]`, accumulates unscaled
    /// `lambda_inv * mean_ce` into `metrics[MetricSlot::InvLoss]` when `with_metrics == true`,
    /// and adds backpropagated gradients into `d_p_prefix_f32` and `d_p_rollout_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn inv_dyn_fwd_bwd(
        &mut self,
        gpu: &CudaBackend,
        p_prefix_bf16: &DeviceBuf<u16>,
        t0s_dev: &DeviceBuf<i32>,
        p_rollout_bf16: &DeviceBuf<u16>,
        labels: InvDynLabels<'_>,
        batch_size: usize,
        t_max: usize,
        max_steps: usize,
        lambda_inv: f32,
        grad_scale: f32,
        norm_eps: f32,
        d_p_prefix_f32: &DeviceBuf<f32>,
        d_p_rollout_f32: &DeviceBuf<f32>,
        with_metrics: bool,
        trace: bool,
    ) -> Result<Option<CudaInvDynTrace>> {
        if !self.has_inv_dynamics() || lambda_inv == 0.0 || batch_size == 0 {
            return Ok(trace.then(CudaInvDynTrace::default));
        }
        let (d, feat_dim) = {
            let fc1 = self
                .inv_fc1
                .as_ref()
                .ok_or_else(|| AppError::Config("inv_fc1 missing".to_string()))?;
            (fc1.shape[0], fc1.shape[1])
        };
        let bd = batch_size * d;
        let bfeat = batch_size * feat_dim;

        let feat = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), bfeat)?;
        let h1 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), bd)?;
        let a1 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), bd)?;
        let norm_h = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), bd)?;
        let inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), batch_size)?;

        // SAFETY: `p_prefix_bf16` `[B, t_max, D]`, `t0s_dev` `[B]`, `p_rollout_bf16`
        // `[B, max_steps, D]`, `feat` `[B, 3*D]`.
        unsafe {
            gpu.launch_inv_dyn_concat_f32(
                p_prefix_bf16.ptr(),
                t0s_dev.ptr(),
                p_rollout_bf16.ptr(),
                feat.ptr(),
                batch_size,
                t_max,
                max_steps,
                d,
            )?;
            let fc1_ptr = self.inv_fc1.as_ref().expect("inv_fc1").f32_master.ptr();
            let norm_ptr = self.inv_norm.as_ref().expect("inv_norm").f32_master.ptr();
            gpu.launch_linear_f32_fwd(feat.ptr(), fc1_ptr, h1.ptr(), batch_size, d, feat_dim)?;
            gpu.launch_silu_f32_fwd(h1.ptr(), a1.ptr(), bd)?;
            gpu.launch_rmsnorm_f32_fwd(
                a1.ptr(),
                norm_ptr,
                norm_h.ptr(),
                inv_rms.ptr(),
                batch_size,
                d,
                norm_eps,
            )?;
        }

        let accum_grads = grad_scale != 0.0;
        let d_norm_h = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), bd)?;
        let d_norm_h_tmp = if accum_grads {
            Some(DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), bd)?)
        } else {
            None
        };
        let mut total_valid = 0usize;

        let run_head = |head_w: &mut CudaParam,
                        head_b: &mut CudaParam,
                        head_labels: &[u16]|
         -> Result<(Option<Vec<f32>>, usize)> {
            let classes = head_w.shape[0];
            if head_labels.len() != batch_size {
                return Err(AppError::InvalidInput(format!(
                    "CudaStepHeads::inv_dyn_fwd_bwd: {} labels len {} != batch_size {batch_size}",
                    head_w.name,
                    head_labels.len()
                )));
            }
            for &lbl in head_labels {
                if lbl != STEP_QA_IGNORE_LABEL && (lbl as usize) >= classes {
                    return Err(AppError::Format(format!(
                        "CudaStepHeads::inv_dyn_fwd_bwd: {} label {lbl} out of range for {classes} classes",
                        head_w.name
                    )));
                }
            }
            let valid_count = head_labels
                .iter()
                .filter(|&&lbl| lbl != STEP_QA_IGNORE_LABEL)
                .count();
            let mut labels_dev = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), batch_size)?;
            labels_dev.upload(head_labels)?;
            let raw_logits = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), batch_size * classes)?;
            let d_logits = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), batch_size * classes)?;
            let trace_logits = if trace {
                Some(DeviceBuf::<f32>::alloc(
                    Rc::clone(&gpu.stream),
                    batch_size * classes,
                )?)
            } else {
                None
            };
            let db_ptr = if accum_grads {
                Some(head_b.grad_ptr()?)
            } else {
                None
            };
            // SAFETY: Buffers match `[batch_size, classes]` and `[batch_size, d]` FP32 layouts.
            unsafe {
                gpu.launch_linear_f32_fwd(
                    norm_h.ptr(),
                    head_w.f32_master.ptr(),
                    raw_logits.ptr(),
                    batch_size,
                    classes,
                    d,
                )?;
                gpu.launch_small_ce_bias_fwd_bwd(
                    raw_logits.ptr(),
                    head_b.f32_master.ptr(),
                    labels_dev.ptr(),
                    batch_size,
                    classes,
                    valid_count,
                    lambda_inv,
                    grad_scale,
                    trace_logits.as_ref().map(DeviceBuf::ptr),
                    Some(d_logits.ptr()),
                    db_ptr,
                    with_metrics.then_some(&gpu.metrics),
                    Some(MetricSlot::InvLoss),
                )?;
                if accum_grads && valid_count > 0 {
                    gpu.launch_linear_f32_bwd_dw(
                        d_logits.ptr(),
                        norm_h.ptr(),
                        head_w.grad_ptr()?,
                        batch_size,
                        classes,
                        d,
                    )?;
                    let tmp = d_norm_h_tmp.as_ref().expect("d_norm_h_tmp");
                    gpu.launch_linear_f32_bwd_dx(
                        d_logits.ptr(),
                        head_w.f32_master.ptr(),
                        tmp.ptr(),
                        batch_size,
                        classes,
                        d,
                    )?;
                    gpu.launch_add_scaled_f32(d_norm_h.ptr(), tmp.ptr(), 1.0, bd)?;
                }
            }
            let host_logits = if let Some(buf) = trace_logits {
                let mut h = vec![0.0f32; batch_size * classes];
                buf.download(&mut h)?;
                Some(h)
            } else {
                None
            };
            Ok((host_logits, valid_count))
        };

        let domain_logits =
            if let (Some(w), Some(b)) = (self.domain_weight.as_mut(), self.domain_bias.as_mut()) {
                let (lg, v) = run_head(w, b, labels.domain)?;
                total_valid += v;
                lg
            } else {
                None
            };
        let constraint_logits = if let (Some(w), Some(b)) = (
            self.constraint_weight.as_mut(),
            self.constraint_bias.as_mut(),
        ) {
            let (lg, v) = run_head(w, b, labels.constraint)?;
            total_valid += v;
            lg
        } else {
            None
        };
        let action_logits =
            if let (Some(w), Some(b)) = (self.action_weight.as_mut(), self.action_bias.as_mut()) {
                let (lg, v) = run_head(w, b, labels.action)?;
                total_valid += v;
                lg
            } else {
                None
            };

        if total_valid > 0 && accum_grads {
            let d_a1 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), bd)?;
            let d_h1 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), bd)?;
            let d_feat = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), bfeat)?;
            let inv_norm = self.inv_norm.as_mut().expect("inv_norm");
            let inv_fc1 = self.inv_fc1.as_mut().expect("inv_fc1");
            // SAFETY: Backward through RMSNorm -> SiLU -> inv_fc1 -> split into d_p_prefix/d_p_rollout.
            unsafe {
                gpu.launch_rmsnorm_f32_bwd(
                    d_norm_h.ptr(),
                    a1.ptr(),
                    inv_norm.f32_master.ptr(),
                    inv_rms.ptr(),
                    d_a1.ptr(),
                    Some(inv_norm.grad_ptr()?),
                    batch_size,
                    d,
                )?;
                gpu.launch_silu_f32_bwd(h1.ptr(), d_a1.ptr(), d_h1.ptr(), bd)?;
                gpu.launch_linear_f32_bwd_dw(
                    d_h1.ptr(),
                    feat.ptr(),
                    inv_fc1.grad_ptr()?,
                    batch_size,
                    d,
                    feat_dim,
                )?;
                gpu.launch_linear_f32_bwd_dx(
                    d_h1.ptr(),
                    inv_fc1.f32_master.ptr(),
                    d_feat.ptr(),
                    batch_size,
                    d,
                    feat_dim,
                )?;
                gpu.launch_inv_dyn_split_grad_f32(
                    d_feat.ptr(),
                    t0s_dev.ptr(),
                    d_p_prefix_f32.ptr(),
                    d_p_rollout_f32.ptr(),
                    batch_size,
                    t_max,
                    max_steps,
                    d,
                )?;
            }
        }

        if trace {
            let mut norm_h_host = vec![0.0f32; bd];
            norm_h.download(&mut norm_h_host)?;
            Ok(Some(CudaInvDynTrace {
                norm_h: norm_h_host,
                domain_logits,
                constraint_logits,
                action_logits,
            }))
        } else {
            Ok(None)
        }
    }
}

pub struct CudaReasoner {
    pub cfg: ModelConfig,
    pub tok_emb: CudaParam,
    pub blocks: Vec<CudaTransformerBlock>,
    pub norm_f_weight: CudaParam,
    pub latent_in_proj_proj: CudaParam,
    pub latent_in_proj_norm: CudaParam,
    pub latent_in_proj_alpha: CudaParam,
    pub predictor_norm: CudaParam,
    pub predictor_fc1: CudaParam,
    pub predictor_fc2: CudaParam,
    pub step_heads: Option<CudaStepHeads>,
    rope: CudaRopeTables,
    zero_norm_dw: DeviceBuf<f32>,
    ones_bf16: RefCell<DeviceBuf<u16>>,
}

impl CudaReasoner {
    pub fn from_cpu(gpu: &CudaBackend, cpu: &JEPAReasoner, with_grad: bool) -> Result<Self> {
        let head_dim = cpu.cfg.d_model / cpu.cfg.n_heads;
        let rope_len = cpu.cfg.ctx_len + cpu.cfg.latent_steps;
        let tok_emb = CudaParam::from_param(gpu, &cpu.tok_emb, true, with_grad)?;
        let mut blocks = Vec::with_capacity(cpu.blocks.len());
        for blk in &cpu.blocks {
            blocks.push(CudaTransformerBlock::from_cpu(gpu, blk, with_grad)?);
        }
        let norm_f_weight = CudaParam::from_param(gpu, &cpu.norm_f_weight, false, with_grad)?;
        let latent_in_proj_proj =
            CudaParam::from_param(gpu, &cpu.latent_in_proj_proj, true, with_grad)?;
        let latent_in_proj_norm =
            CudaParam::from_param(gpu, &cpu.latent_in_proj_norm, false, with_grad)?;
        let latent_in_proj_alpha =
            CudaParam::from_param(gpu, &cpu.latent_in_proj_alpha, false, with_grad)?;
        let predictor_norm = CudaParam::from_param(gpu, &cpu.predictor_norm, false, with_grad)?;
        let predictor_fc1 = CudaParam::from_param(gpu, &cpu.predictor_fc1, true, with_grad)?;
        let predictor_fc2 = CudaParam::from_param(gpu, &cpu.predictor_fc2, true, with_grad)?;
        let step_heads = match &cpu.step_heads {
            Some(sh) => Some(CudaStepHeads::from_cpu(gpu, sh, with_grad)?),
            None => None,
        };
        let rope = CudaRopeTables::new(&gpu.stream, rope_len, head_dim, cpu.cfg.rope_theta as f32)?;
        let zero_norm_dw = DeviceBuf::alloc_zeroed(Rc::clone(&gpu.stream), cpu.cfg.d_model)?;
        let ones_bf16 = RefCell::new(DeviceBuf::alloc(Rc::clone(&gpu.stream), 0)?);
        Ok(Self {
            cfg: cpu.cfg.clone(),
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
            rope,
            zero_norm_dw,
            ones_bf16,
        })
    }

    fn ensure_ones_bf16(&self, stream: &Rc<CudaStream>, len: usize) -> Result<u64> {
        let mut buf = self.ones_bf16.borrow_mut();
        if buf.len() < len {
            if !buf.is_empty() {
                // Ensure any queued kernel referencing the old buffer completes before freeing it.
                stream.synchronize()?;
            }
            *buf = alloc_bf16_ones(stream, len)?;
        }
        Ok(buf.ptr())
    }

    pub fn mid_idx(&self) -> usize {
        (self.blocks.len() / 2).saturating_sub(1)
    }

    pub fn sync_to_cpu(&self, dst: &mut JEPAReasoner) -> Result<()> {
        self.tok_emb.download_to_param(&mut dst.tok_emb)?;
        for (sb, db) in self.blocks.iter().zip(dst.blocks.iter_mut()) {
            sb.sync_to_cpu(db)?;
        }
        self.norm_f_weight
            .download_to_param(&mut dst.norm_f_weight)?;
        self.latent_in_proj_proj
            .download_to_param(&mut dst.latent_in_proj_proj)?;
        self.latent_in_proj_norm
            .download_to_param(&mut dst.latent_in_proj_norm)?;
        self.latent_in_proj_alpha
            .download_to_param(&mut dst.latent_in_proj_alpha)?;
        self.predictor_norm
            .download_to_param(&mut dst.predictor_norm)?;
        self.predictor_fc1
            .download_to_param(&mut dst.predictor_fc1)?;
        self.predictor_fc2
            .download_to_param(&mut dst.predictor_fc2)?;
        if let (Some(sh), Some(dsh)) = (&self.step_heads, &mut dst.step_heads) {
            sh.sync_to_cpu(dsh)?;
        }
        Ok(())
    }

    pub fn params(&self) -> Vec<&CudaParam> {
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

    pub fn params_mut(&mut self) -> Vec<&mut CudaParam> {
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

    pub fn zero_grad_async(&self) -> Result<()> {
        for p in self.params() {
            p.zero_grad_async()?;
        }
        self.zero_norm_dw.zero_async()
    }

    fn hybrid_norm_fwd(
        &self,
        gpu: &CudaBackend,
        x: &DeviceBuf<u16>,
        rows: usize,
    ) -> Result<(DeviceBuf<u16>, CudaHybridNormCache)> {
        let d_model = self.cfg.d_model;
        let eps = self.cfg.norm_eps as f32;
        let n = rows * d_model;
        let out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let rms_out = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), n)?;
        let inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        let l2_norm = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        let x_saved = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Buffers match `[rows, d_model]`, `[d_model]`, `[rows]`.
        unsafe {
            gpu.stream.memcpy_d2d_async(x_saved.ptr(), x.ptr(), n * 2)?;
            gpu.launch_hybridnorm_fwd(
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                rows,
                d_model,
                eps,
                out.ptr(),
                rms_out.ptr(),
                inv_rms.ptr(),
                l2_norm.ptr(),
            )?;
        }
        Ok((
            out,
            CudaHybridNormCache {
                x_in: x_saved,
                rms_out,
                inv_rms,
                l2_norm,
            },
        ))
    }

    fn hybrid_norm_bwd(
        &mut self,
        gpu: &CudaBackend,
        d_out: &DeviceBuf<u16>,
        cache: &CudaHybridNormCache,
        rows: usize,
        accum_base_grad: bool,
    ) -> Result<DeviceBuf<u16>> {
        let d_model = self.cfg.d_model;
        let eps = self.cfg.norm_eps as f32;
        let d_x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * d_model)?;
        let dw_ptr = if accum_base_grad {
            self.norm_f_weight.grad_ptr()?
        } else {
            self.zero_norm_dw.ptr()
        };
        // SAFETY: Buffers match `[rows, d_model]`, `[d_model]`, `[rows]`.
        unsafe {
            gpu.launch_hybridnorm_bwd(
                d_out.ptr(),
                cache.x_in.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                cache.rms_out.ptr(),
                cache.inv_rms.ptr(),
                cache.l2_norm.ptr(),
                rows,
                d_model,
                eps,
                d_x.ptr(),
                dw_ptr,
            )?;
        }
        Ok(d_x)
    }

    #[allow(clippy::too_many_arguments)]
    fn predictor_fwd(
        &self,
        gpu: &mut CudaBackend,
        z: &DeviceBuf<u16>,
        rows: usize,
        lora: Option<&CudaLoRAAdapter>,
        training: bool,
        philox_seed: u64,
        philox_step: u64,
        philox_offset: &mut u64,
    ) -> Result<(DeviceBuf<u16>, CudaPredictorCache)> {
        let d_model = self.cfg.d_model;
        let hidden = d_model * 2;
        let eps = self.cfg.norm_eps as f32;
        let n = rows * d_model;
        let hn = rows * hidden;

        let z_saved = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        // SAFETY: Copy input and apply RMSNorm.
        unsafe {
            gpu.stream.memcpy_d2d_async(z_saved.ptr(), z.ptr(), n * 2)?;
            gpu.launch_rmsnorm_fwd(
                z.ptr(),
                self.predictor_norm.f32_master.ptr(),
                rows,
                d_model,
                eps,
                norm_out.ptr(),
                inv_rms.ptr(),
            )?;
        }

        let h1 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), hn)?;
        let lora_fc1 = linear_lora_fwd_bf16(
            gpu,
            norm_out.ptr(),
            &self.predictor_fc1,
            rows,
            h1.ptr(),
            lora.map(|l| &l.predictor_fc1),
            training,
            philox_seed,
            philox_step,
            philox_offset,
        )?;
        let ones_ptr = self.ensure_ones_bf16(&gpu.stream, hn)?;
        let a1 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), hn)?;
        silu_fwd_bf16(gpu, h1.ptr(), ones_ptr, hn, a1.ptr())?;

        let h2 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let lora_fc2 = linear_lora_fwd_bf16(
            gpu,
            a1.ptr(),
            &self.predictor_fc2,
            rows,
            h2.ptr(),
            lora.map(|l| &l.predictor_fc2),
            training,
            philox_seed,
            philox_step,
            philox_offset,
        )?;

        let sum_zh = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let l2_norm = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        // SAFETY: Residual add `z + h2`, then L2 norm.
        unsafe {
            gpu.launch_add_bf16(z.ptr(), h2.ptr(), n, sum_zh.ptr())?;
            gpu.launch_l2_norm_fwd(sum_zh.ptr(), rows, d_model, eps, out.ptr(), l2_norm.ptr())?;
        }
        Ok((
            out,
            CudaPredictorCache {
                z_in: z_saved,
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
    fn predictor_bwd_with_radial(
        &mut self,
        gpu: &mut CudaBackend,
        d_out: &DeviceBuf<u16>,
        cache: &CudaPredictorCache,
        rows: usize,
        accum_base_grad: bool,
        mut lora: Option<&mut CudaLoRAAdapter>,
        d_l2_norm: Option<(u64, usize, usize)>,
    ) -> Result<DeviceBuf<u16>> {
        let d_model = self.cfg.d_model;
        let hidden = d_model * 2;
        let eps = self.cfg.norm_eps as f32;
        let n = rows * d_model;
        let hn = rows * hidden;

        let d_sum = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: `d_out`, `sum_zh`, `d_sum` hold `n` BF16 elements; `l2_norm` holds `rows` FP32.
        unsafe {
            gpu.launch_l2_norm_bwd(
                d_out.ptr(),
                cache.sum_zh.ptr(),
                cache.l2_norm.ptr(),
                rows,
                d_model,
                eps,
                d_sum.ptr(),
            )?;
            if let Some((d_rho_ptr, d_rho_stride, d_rho_offset)) = d_l2_norm {
                gpu.launch_add_radial_grad_bf16(
                    d_sum.ptr(),
                    cache.sum_zh.ptr(),
                    cache.l2_norm.ptr(),
                    d_rho_ptr,
                    rows,
                    d_model,
                    d_rho_stride,
                    d_rho_offset,
                )?;
            }
        }

        let d_a1 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), hn)?;
        let l_fc2 = lora.as_mut().map(|l| &mut l.predictor_fc2);
        linear_lora_bwd_bf16(
            gpu,
            d_sum.ptr(),
            cache.a1.ptr(),
            &mut self.predictor_fc2,
            rows,
            d_a1.ptr(),
            accum_base_grad,
            l_fc2,
            cache.lora_fc2.as_ref(),
        )?;

        let ones_ptr = self.ensure_ones_bf16(&gpu.stream, hn)?;
        let d_h1 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), hn)?;
        let scratch_dup = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), hn)?;
        silu_bwd_bf16(
            gpu,
            d_a1.ptr(),
            cache.h1.ptr(),
            ones_ptr,
            hn,
            d_h1.ptr(),
            scratch_dup.ptr(),
        )?;

        let d_norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let l_fc1 = lora.as_mut().map(|l| &mut l.predictor_fc1);
        linear_lora_bwd_bf16(
            gpu,
            d_h1.ptr(),
            cache.norm_out.ptr(),
            &mut self.predictor_fc1,
            rows,
            d_norm_out.ptr(),
            accum_base_grad,
            l_fc1,
            cache.lora_fc1.as_ref(),
        )?;

        let d_z = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let dw_ptr = if accum_base_grad {
            self.predictor_norm.grad_ptr()?
        } else {
            self.zero_norm_dw.ptr()
        };
        // SAFETY: Fused residual add `d_z = rmsnorm_bwd(...) + d_sum`.
        unsafe {
            gpu.launch_rmsnorm_bwd(
                d_norm_out.ptr(),
                cache.z_in.ptr(),
                self.predictor_norm.f32_master.ptr(),
                cache.inv_rms.ptr(),
                Some(d_sum.ptr()),
                rows,
                d_model,
                d_z.ptr(),
                dw_ptr,
            )?;
        }
        Ok(d_z)
    }

    #[allow(clippy::too_many_arguments)]
    fn latent_in_proj_fwd(
        &self,
        gpu: &mut CudaBackend,
        z: &DeviceBuf<u16>,
        rows: usize,
        lora: Option<&CudaLoRAAdapter>,
        training: bool,
        philox_seed: u64,
        philox_step: u64,
        philox_offset: &mut u64,
    ) -> Result<(DeviceBuf<u16>, CudaLatentInProjCache)> {
        let d_model = self.cfg.d_model;
        let eps = self.cfg.norm_eps as f32;
        let n = rows * d_model;
        let z_saved = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Save input BF16 tensor for `latent_in_proj` backward.
        unsafe { gpu.stream.memcpy_d2d_async(z_saved.ptr(), z.ptr(), n * 2)? };

        let proj_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let lora_proj = linear_lora_fwd_bf16(
            gpu,
            z.ptr(),
            &self.latent_in_proj_proj,
            rows,
            proj_out.ptr(),
            lora.map(|l| &l.latent_in_proj),
            training,
            philox_seed,
            philox_step,
            philox_offset,
        )?;
        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        let out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: RMSNorm then multiply by trainable device FP32 scalar `alpha`.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                proj_out.ptr(),
                self.latent_in_proj_norm.f32_master.ptr(),
                rows,
                d_model,
                eps,
                norm_out.ptr(),
                inv_rms.ptr(),
            )?;
            gpu.launch_scale_by_f32_ptr_bf16(
                norm_out.ptr(),
                self.latent_in_proj_alpha.f32_master.ptr(),
                n,
                out.ptr(),
            )?;
        }
        Ok((
            out,
            CudaLatentInProjCache {
                z_in: z_saved,
                proj_out,
                norm_out,
                inv_rms,
                lora_proj,
            },
        ))
    }

    fn latent_in_proj_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        d_out: &DeviceBuf<u16>,
        cache: &CudaLatentInProjCache,
        rows: usize,
        accum_base_grad: bool,
        mut lora: Option<&mut CudaLoRAAdapter>,
    ) -> Result<DeviceBuf<u16>> {
        let d_model = self.cfg.d_model;
        let n = rows * d_model;
        if accum_base_grad {
            let alpha_g = self.latent_in_proj_alpha.grad_ptr()?;
            // SAFETY: Accumulates `dot(d_out, norm_out)` on device with zero D2H sync.
            unsafe {
                gpu.launch_dot_bf16_accum_f32(d_out.ptr(), cache.norm_out.ptr(), n, alpha_g)?;
            }
        }
        let d_norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let d_proj_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let dw_ptr = if accum_base_grad {
            self.latent_in_proj_norm.grad_ptr()?
        } else {
            self.zero_norm_dw.ptr()
        };
        // SAFETY: Scale `d_out` by device scalar `alpha`, then RMSNorm backward.
        unsafe {
            gpu.launch_scale_by_f32_ptr_bf16(
                d_out.ptr(),
                self.latent_in_proj_alpha.f32_master.ptr(),
                n,
                d_norm_out.ptr(),
            )?;
            gpu.launch_rmsnorm_bwd(
                d_norm_out.ptr(),
                cache.proj_out.ptr(),
                self.latent_in_proj_norm.f32_master.ptr(),
                cache.inv_rms.ptr(),
                None,
                rows,
                d_model,
                d_proj_out.ptr(),
                dw_ptr,
            )?;
        }
        let d_z = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let l_proj = lora.as_mut().map(|l| &mut l.latent_in_proj);
        linear_lora_bwd_bf16(
            gpu,
            d_proj_out.ptr(),
            cache.z_in.ptr(),
            &mut self.latent_in_proj_proj,
            rows,
            d_z.ptr(),
            accum_base_grad,
            l_proj,
            cache.lora_proj.as_ref(),
        )?;
        Ok(d_z)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_encode_latents_with_cache(
        &mut self,
        gpu: &mut CudaBackend,
        input_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        valid_lens: Option<&[usize]>,
        prefill_ckpt: bool,
    ) -> Result<(DeviceBuf<u16>, CudaEncodeCache)> {
        let d_model = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let rows = batch_size * seq_len;
        if input_ids.len() != rows {
            return Err(AppError::ShapeMismatch {
                name: "CudaReasoner::forward_encode_latents.input_ids".to_string(),
                expected: vec![batch_size, seq_len],
                got: vec![input_ids.len()],
            });
        }
        self.rope.ensure_len(&gpu.stream, seq_len)?;

        let mut safe_ids = input_ids.to_vec();
        let valid_lens_dev = if let Some(vl) = valid_lens {
            if vl.len() != batch_size {
                return Err(AppError::InvalidInput(
                    "valid_lens length mismatch in forward_encode_latents".to_string(),
                ));
            }
            for bi in 0..batch_size {
                for ti in vl[bi]..seq_len {
                    safe_ids[bi * seq_len + ti] = 0;
                }
            }
            let vl_i32: Vec<i32> = vl.iter().map(|&v| v as i32).collect();
            Some(upload_i32_buf(&gpu.stream, &vl_i32)?)
        } else {
            None
        };
        let input_ids_dev = upload_u32_buf(&gpu.stream, &safe_ids)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * d_model)?;
        let emb_ptr = self.tok_emb.bf16_ptr()?;
        // SAFETY: Embedding lookup `[vocab, d_model] x [rows] -> [rows, d_model]` BF16.
        unsafe {
            gpu.launch_embedding_fwd(
                emb_ptr,
                input_ids_dev.ptr(),
                self.cfg.vocab_size,
                rows,
                d_model,
                x.ptr(),
            )?;
            if let Some(ref vl) = valid_lens_dev {
                gpu.launch_mask_prefix_rows_bf16(x.ptr(), vl.ptr(), batch_size, seq_len, d_model)?;
            }
        }

        let mut saved_blocks = if prefill_ckpt {
            None
        } else {
            Some(Vec::with_capacity(self.blocks.len()))
        };
        let mut layer_inputs = if prefill_ckpt {
            Some(Vec::with_capacity(self.blocks.len()))
        } else {
            None
        };
        let mut dummy_off = 0u64;
        let eps = self.cfg.norm_eps as f32;
        for blk in &self.blocks {
            if let Some(ref mut ins) = layer_inputs {
                let copy = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * d_model)?;
                // SAFETY: Save layer boundary input BF16 tensor for checkpointed recompute.
                unsafe {
                    gpu.stream
                        .memcpy_d2d_async(copy.ptr(), x.ptr(), rows * d_model * 2)?;
                }
                ins.push(copy);
            }
            let (x_next, bc) = blk.forward_prefill(
                gpu,
                &x,
                batch_size,
                seq_len,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                true,
                valid_lens_dev.as_ref(),
                &self.rope,
                &zero_pos_offsets,
                0,
                None,
                None,
                None,
                false,
                0,
                0,
                &mut dummy_off,
            )?;
            x = x_next;
            if let Some(ref mut sb) = saved_blocks {
                sb.push(bc);
            }
        }

        let (z, norm_f) = self.hybrid_norm_fwd(gpu, &x, rows)?;
        if let Some(ref vl) = valid_lens_dev {
            // SAFETY: Mask padded rows in final latent output.
            unsafe {
                gpu.launch_mask_prefix_rows_bf16(z.ptr(), vl.ptr(), batch_size, seq_len, d_model)?;
            }
        }

        let blocks_state = match (saved_blocks, layer_inputs) {
            (Some(sb), None) => CudaPrefillBlockState::Saved(sb),
            (None, Some(ins)) => CudaPrefillBlockState::Checkpointed {
                layer_inputs: ins,
                layer_philox_offsets: vec![0; self.blocks.len()],
                training: false,
                philox_seed: 0,
                philox_step: 0,
            },
            _ => {
                return Err(AppError::InvalidInput(
                    "invalid prefill checkpoint state".to_string(),
                ));
            }
        };

        Ok((
            z,
            CudaEncodeCache {
                batch_size,
                seq_len,
                input_ids_dev,
                valid_lens_dev,
                zero_pos_offsets,
                blocks: blocks_state,
                norm_f,
            },
        ))
    }

    pub fn encode_latents_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        d_z_f32: &DeviceBuf<f32>,
        cache: &CudaEncodeCache,
    ) -> Result<()> {
        let d_model = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let b = cache.batch_size;
        let t = cache.seq_len;
        let rows = b * t;
        let n = rows * d_model;
        if d_z_f32.len() != n {
            return Err(AppError::ShapeMismatch {
                name: "CudaReasoner::encode_latents_bwd.d_z".to_string(),
                expected: vec![b, t, d_model],
                got: vec![d_z_f32.len()],
            });
        }
        let d_z_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Convert FP32 gradient to BF16 and zero padded rows.
        unsafe {
            gpu.launch_f32_to_bf16(d_z_f32.ptr(), n, d_z_bf16.ptr())?;
            if let Some(ref vl) = cache.valid_lens_dev {
                gpu.launch_mask_prefix_rows_bf16(d_z_bf16.ptr(), vl.ptr(), b, t, d_model)?;
            }
        }
        let mut d_x = self.hybrid_norm_bwd(gpu, &d_z_bf16, &cache.norm_f, rows, true)?;
        let eps = self.cfg.norm_eps as f32;

        for layer_idx in (0..self.blocks.len()).rev() {
            let mut dummy_off = 0u64;
            d_x = match &cache.blocks {
                CudaPrefillBlockState::Saved(sb) => self.blocks[layer_idx].backward_prefill(
                    gpu,
                    &d_x,
                    &sb[layer_idx],
                    b,
                    t,
                    h,
                    hd,
                    self.cfg.d_ff,
                    true,
                    cache.valid_lens_dev.as_ref(),
                    &self.rope,
                    &cache.zero_pos_offsets,
                    None,
                    None,
                    0,
                    true,
                    &self.zero_norm_dw,
                    None,
                )?,
                CudaPrefillBlockState::Checkpointed { layer_inputs, .. } => {
                    let (_, recomputed) = self.blocks[layer_idx].forward_prefill(
                        gpu,
                        &layer_inputs[layer_idx],
                        b,
                        t,
                        h,
                        hd,
                        self.cfg.d_ff,
                        eps,
                        true,
                        cache.valid_lens_dev.as_ref(),
                        &self.rope,
                        &cache.zero_pos_offsets,
                        0,
                        None,
                        None,
                        None,
                        false,
                        0,
                        0,
                        &mut dummy_off,
                    )?;
                    self.blocks[layer_idx].backward_prefill(
                        gpu,
                        &d_x,
                        &recomputed,
                        b,
                        t,
                        h,
                        hd,
                        self.cfg.d_ff,
                        true,
                        cache.valid_lens_dev.as_ref(),
                        &self.rope,
                        &cache.zero_pos_offsets,
                        None,
                        None,
                        0,
                        true,
                        &self.zero_norm_dw,
                        None,
                    )?
                }
            };
        }

        let emb_g_ptr = self.tok_emb.grad_ptr()?;
        // SAFETY: Padded positions in `d_x` are zero and `input_ids_dev` holds safe token ids.
        unsafe {
            if let Some(ref vl) = cache.valid_lens_dev {
                gpu.launch_mask_prefix_rows_bf16(d_x.ptr(), vl.ptr(), b, t, d_model)?;
            }
            gpu.launch_embedding_bwd(
                d_x.ptr(),
                cache.input_ids_dev.ptr(),
                self.cfg.vocab_size,
                rows,
                d_model,
                emb_g_ptr,
            )?;
        }
        Ok(())
    }

    pub fn predict_next_latent_with_cache(
        &self,
        gpu: &mut CudaBackend,
        z: &DeviceBuf<u16>,
        rows: usize,
    ) -> Result<(DeviceBuf<u16>, CudaPredictCache)> {
        let mut dummy_off = 0u64;
        let (out, inner) = self.predictor_fwd(gpu, z, rows, None, true, 0, 0, &mut dummy_off)?;
        Ok((out, CudaPredictCache { rows, inner }))
    }

    pub fn predict_next_latent_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        d_out_f32: &DeviceBuf<f32>,
        cache: &CudaPredictCache,
    ) -> Result<DeviceBuf<f32>> {
        self.predict_next_latent_bwd_with_radial(gpu, d_out_f32, cache, None)
    }

    pub fn predict_next_latent_bwd_with_radial(
        &mut self,
        gpu: &mut CudaBackend,
        d_out_f32: &DeviceBuf<f32>,
        cache: &CudaPredictCache,
        d_l2_norm: Option<&DeviceBuf<f32>>,
    ) -> Result<DeviceBuf<f32>> {
        let n = cache.rows * self.cfg.d_model;
        let d_out_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Convert FP32 grad to BF16.
        unsafe { gpu.launch_f32_to_bf16(d_out_f32.ptr(), n, d_out_bf16.ptr())? };
        let radial = d_l2_norm.map(|b| (b.ptr(), 1usize, 0usize));
        let d_z_bf16 = self.predictor_bwd_with_radial(
            gpu,
            &d_out_bf16,
            &cache.inner,
            cache.rows,
            true,
            None,
            radial,
        )?;
        let d_z_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), n)?;
        // SAFETY: Convert BF16 grad back to FP32 for combination with encoder reg grads.
        unsafe { gpu.launch_bf16_to_f32(d_z_bf16.ptr(), n, d_z_f32.ptr())? };
        Ok(d_z_f32)
    }

    /// Batched varlen prefill + uncheckpointed static-KV-cache autoregressive rollout on GPU.
    ///
    /// Uses `gpu.kv_arena` directly (`seq_cap = ctx_len + latent_steps`), supporting optional
    /// block-level prefill activation checkpointing (`prefill_ckpt == true`). Rollout (`q_len = 1`)
    /// is always uncheckpointed. Zero D2H syncs.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_rollout_fwd_cached(
        &mut self,
        gpu: &mut CudaBackend,
        prefix_ids: &[u32],
        batch_size: usize,
        t_max: usize,
        valid_lens: &[usize],
        t0s: &[usize],
        rollout_ks: &[usize],
        return_mid: bool,
        lora: Option<&CudaLoRAAdapter>,
        training: bool,
        philox_seed: u64,
        philox_step: u64,
        prefill_ckpt: bool,
    ) -> Result<(CudaRolloutOutput, CudaRolloutCache)> {
        self.prefill_and_rollout_fwd_cached_step(
            gpu,
            prefix_ids,
            batch_size,
            t_max,
            valid_lens,
            t0s,
            rollout_ks,
            return_mid,
            lora,
            training,
            philox_seed,
            philox_step,
            prefill_ckpt,
            false,
        )
    }

    /// Batched varlen prefill + uncheckpointed static-KV-cache autoregressive rollout on GPU,
    /// optionally injecting student-only `step_boundary_emb[s]` before `latent_in_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_rollout_fwd_cached_step(
        &mut self,
        gpu: &mut CudaBackend,
        prefix_ids: &[u32],
        batch_size: usize,
        t_max: usize,
        valid_lens: &[usize],
        t0s: &[usize],
        rollout_ks: &[usize],
        return_mid: bool,
        lora: Option<&CudaLoRAAdapter>,
        training: bool,
        philox_seed: u64,
        philox_step: u64,
        prefill_ckpt: bool,
        use_step_boundary_emb: bool,
    ) -> Result<(CudaRolloutOutput, CudaRolloutCache)> {
        let d_model = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let d_ff = self.cfg.d_ff;
        let eps = self.cfg.norm_eps as f32;
        let n_layers = self.blocks.len();
        let attn_scale = 1.0 / (hd as f32).sqrt();

        if prefix_ids.len() != batch_size * t_max {
            return Err(AppError::ShapeMismatch {
                name: "CudaReasoner::prefill_and_rollout.prefix_ids".to_string(),
                expected: vec![batch_size, t_max],
                got: vec![prefix_ids.len()],
            });
        }
        if valid_lens.len() != batch_size
            || t0s.len() != batch_size
            || rollout_ks.len() != batch_size
        {
            return Err(AppError::InvalidInput(
                "valid_lens, t0s, and rollout_ks must match batch_size".to_string(),
            ));
        }
        if t_max == 0 {
            return Err(AppError::InvalidInput(
                "prefill_and_rollout requires t_max >= 1".to_string(),
            ));
        }
        if batch_size > gpu.kv_arena.layout.max_batch_size {
            return Err(AppError::InvalidInput(format!(
                "batch_size ({batch_size}) exceeds StaticKvArena max_batch_size ({})",
                gpu.kv_arena.layout.max_batch_size
            )));
        }

        let cache_cap = gpu.kv_arena.layout.seq_cap;
        let mut max_steps = 0usize;
        for bi in 0..batch_size {
            if t0s[bi] == 0 || t0s[bi] > valid_lens[bi] || valid_lens[bi] > t_max {
                return Err(AppError::InvalidInput(format!(
                    "row {bi}: must satisfy 1 <= t0 ({}) <= valid_len ({}) <= t_max ({t_max})",
                    t0s[bi], valid_lens[bi]
                )));
            }
            if t0s[bi] + rollout_ks[bi] > cache_cap {
                return Err(AppError::InvalidInput(format!(
                    "row {bi}: t0 ({}) + rollout_k ({}) exceeds StaticKvArena seq_cap ({cache_cap})",
                    t0s[bi], rollout_ks[bi]
                )));
            }
            max_steps = max_steps.max(rollout_ks[bi]);
        }

        if use_step_boundary_emb {
            let sh = self.step_heads.as_ref().ok_or_else(|| {
                AppError::Config(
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

        self.rope.ensure_len(&gpu.stream, cache_cap)?;
        let kv_layer_elems = gpu.kv_arena.layout.max_batch_size * h * cache_cap * hd;
        let k_arena_base = gpu.kv_arena.k_cache.ptr();
        let v_arena_base = gpu.kv_arena.v_cache.ptr();

        // Pre-upload all control arrays ONCE before launching GPU work.
        let mut safe_ids = prefix_ids.to_vec();
        for bi in 0..batch_size {
            for ti in t0s[bi]..t_max {
                safe_ids[bi * t_max + ti] = 0;
            }
        }
        let prefix_ids_dev = upload_u32_buf(&gpu.stream, &safe_ids)?;
        let t0s_i32: Vec<i32> = t0s.iter().map(|&v| v as i32).collect();
        let t0s_dev = upload_i32_buf(&gpu.stream, &t0s_i32)?;
        let has_any_rollout: Vec<bool> = rollout_ks.iter().map(|&k| k > 0).collect();
        let has_rollout_i32: Vec<i32> = has_any_rollout.iter().map(|&a| i32::from(a)).collect();
        let has_rollout_dev = upload_i32_buf(&gpu.stream, &has_rollout_i32)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let mut step_active_devs = Vec::with_capacity(max_steps);
        let mut step_pos_devs = Vec::with_capacity(max_steps);
        for s in 0..max_steps {
            let act_i32: Vec<i32> = (0..batch_size)
                .map(|bi| i32::from(s < rollout_ks[bi]))
                .collect();
            let pos_i32: Vec<i32> = (0..batch_size)
                .map(|bi| {
                    if s < rollout_ks[bi] {
                        (t0s[bi] + s) as i32
                    } else {
                        0
                    }
                })
                .collect();
            step_active_devs.push(upload_i32_buf(&gpu.stream, &act_i32)?);
            step_pos_devs.push(upload_i32_buf(&gpu.stream, &pos_i32)?);
        }

        let prefix_rows = batch_size * t_max;
        let prefix_n = prefix_rows * d_model;
        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), prefix_n)?;
        let emb_ptr = self.tok_emb.bf16_ptr()?;
        // SAFETY: Embedding lookup and zeroing tokens `>= t0s[bi]`.
        unsafe {
            gpu.launch_embedding_fwd(
                emb_ptr,
                prefix_ids_dev.ptr(),
                self.cfg.vocab_size,
                prefix_rows,
                d_model,
                x.ptr(),
            )?;
            gpu.launch_mask_prefix_rows_bf16(x.ptr(), t0s_dev.ptr(), batch_size, t_max, d_model)?;
        }

        let mut philox_offset = 0u64;
        let mut saved_blocks = if prefill_ckpt {
            None
        } else {
            Some(Vec::with_capacity(n_layers))
        };
        let mut layer_inputs = if prefill_ckpt {
            Some(Vec::with_capacity(n_layers))
        } else {
            None
        };
        let mut layer_philox_offsets = Vec::with_capacity(n_layers);

        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            layer_philox_offsets.push(philox_offset);
            if let Some(ref mut ins) = layer_inputs {
                let copy = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), prefix_n)?;
                // SAFETY: Save block input boundary for checkpointed prefill recompute.
                unsafe {
                    gpu.stream
                        .memcpy_d2d_async(copy.ptr(), x.ptr(), prefix_n * 2)?
                };
                ins.push(copy);
            }
            let kc_ptr = bf16_ptr_offset(k_arena_base, layer_idx * kv_layer_elems)?;
            let vc_ptr = bf16_ptr_offset(v_arena_base, layer_idx * kv_layer_elems)?;
            let (x_next, bc) = blk.forward_prefill(
                gpu,
                &x,
                batch_size,
                t_max,
                h,
                hd,
                d_ff,
                eps,
                true,
                Some(&t0s_dev),
                &self.rope,
                &zero_pos_offsets,
                cache_cap,
                Some(kc_ptr),
                Some(vc_ptr),
                lora.and_then(|l| l.block_lora(layer_idx)),
                training,
                philox_seed,
                philox_step,
                &mut philox_offset,
            )?;
            x = x_next;
            if let Some(ref mut sb) = saved_blocks {
                sb.push(bc);
            }
        }

        let (z_enc_prefix, prefix_norm_f) = self.hybrid_norm_fwd(gpu, &x, prefix_rows)?;
        let (p_prefix, prefix_predictor) = self.predictor_fwd(
            gpu,
            &z_enc_prefix,
            prefix_rows,
            lora,
            training,
            philox_seed,
            philox_step,
            &mut philox_offset,
        )?;
        // SAFETY: Mask padded tail rows past `t0s[bi]`.
        unsafe {
            gpu.launch_mask_prefix_rows_bf16(
                z_enc_prefix.ptr(),
                t0s_dev.ptr(),
                batch_size,
                t_max,
                d_model,
            )?;
            gpu.launch_mask_prefix_rows_bf16(
                p_prefix.ptr(),
                t0s_dev.ptr(),
                batch_size,
                t_max,
                d_model,
            )?;
        }

        let roll_n = batch_size * max_steps * d_model;
        let z_enc_rollout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&gpu.stream), roll_n)?;
        let p_rollout = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&gpu.stream), roll_n)?;
        let z_mid_rollout = if return_mid {
            Some(DeviceBuf::<u16>::alloc_zeroed(
                Rc::clone(&gpu.stream),
                roll_n,
            )?)
        } else {
            None
        };

        let mid_idx = self.mid_idx();
        let step_n = batch_size * d_model;
        let step_ff_n = batch_size * d_ff;
        let z_cur = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&gpu.stream), step_n)?;
        // SAFETY: Extract `p_prefix[bi, t0s[bi] - 1, :]` -> `z_cur[bi, :]`.
        unsafe {
            gpu.launch_gather_prefix_last_bf16(
                p_prefix.ptr(),
                t0s_dev.ptr(),
                batch_size,
                t_max,
                d_model,
                z_cur.ptr(),
            )?;
        }

        let mut steps_cache = Vec::with_capacity(max_steps);
        for s in 0..max_steps {
            let active_dev = step_active_devs.remove(0);
            let pos_offsets_dev = step_pos_devs.remove(0);

            // SAFETY: Zero inactive rows in `z_cur` and optionally add `step_boundary_emb[s]`.
            unsafe {
                gpu.launch_mask_active_rows_bf16(
                    z_cur.ptr(),
                    active_dev.ptr(),
                    batch_size,
                    d_model,
                )?;
                if use_step_boundary_emb {
                    let sh = self
                        .step_heads
                        .as_ref()
                        .expect("step_heads validated above");
                    gpu.launch_step_emb_add_bf16(
                        z_cur.ptr(),
                        sh.step_boundary_emb.f32_master.ptr(),
                        Some(active_dev.ptr()),
                        batch_size,
                        d_model,
                        s,
                    )?;
                }
            }

            let (mut h_step, in_proj_cache) = self.latent_in_proj_fwd(
                gpu,
                &z_cur,
                batch_size,
                lora,
                training,
                philox_seed,
                philox_step,
                &mut philox_offset,
            )?;
            // SAFETY: Zero inactive rows in `h_step`.
            unsafe {
                gpu.launch_mask_active_rows_bf16(
                    h_step.ptr(),
                    active_dev.ptr(),
                    batch_size,
                    d_model,
                )?;
            }

            let mut step_blocks = Vec::with_capacity(n_layers);
            let mut h_mid_step: Option<DeviceBuf<u16>> = None;

            for (layer_idx, blk) in self.blocks.iter().enumerate() {
                let x_in_saved = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let attn_norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let attn_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), batch_size)?;
                // SAFETY: Save step block input and apply RMSNorm.
                unsafe {
                    gpu.stream
                        .memcpy_d2d_async(x_in_saved.ptr(), h_step.ptr(), step_n * 2)?;
                    gpu.launch_rmsnorm_fwd(
                        h_step.ptr(),
                        blk.attn_norm.f32_master.ptr(),
                        batch_size,
                        d_model,
                        eps,
                        attn_norm_out.ptr(),
                        attn_inv_rms.ptr(),
                    )?;
                }

                let l_blk = lora.and_then(|l| l.block_lora(layer_idx));
                let (lq, lk, lv, lo) = match l_blk {
                    Some((q, k, v, o)) => (Some(q), Some(k), Some(v), Some(o)),
                    None => (None, None, None, None),
                };
                let q_step_rot = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let k_step_rot = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let v_step = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let lora_q = linear_lora_fwd_bf16(
                    gpu,
                    attn_norm_out.ptr(),
                    &blk.q_proj,
                    batch_size,
                    q_step_rot.ptr(),
                    lq,
                    training,
                    philox_seed,
                    philox_step,
                    &mut philox_offset,
                )?;
                let lora_k = linear_lora_fwd_bf16(
                    gpu,
                    attn_norm_out.ptr(),
                    &blk.k_proj,
                    batch_size,
                    k_step_rot.ptr(),
                    lk,
                    training,
                    philox_seed,
                    philox_step,
                    &mut philox_offset,
                )?;
                let lora_v = linear_lora_fwd_bf16(
                    gpu,
                    attn_norm_out.ptr(),
                    &blk.v_proj,
                    batch_size,
                    v_step.ptr(),
                    lv,
                    training,
                    philox_seed,
                    philox_step,
                    &mut philox_offset,
                )?;

                let kc_ptr = bf16_ptr_offset(k_arena_base, layer_idx * kv_layer_elems)?;
                let vc_ptr = bf16_ptr_offset(v_arena_base, layer_idx * kv_layer_elems)?;
                let attn_out_step = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let attn_lse_step =
                    DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), batch_size * h)?;

                // SAFETY: `t = 1` BSHD `[B, 1, H*hd]` == BHSD `[B, H, 1, hd]`.
                // `num_splits = 1` writes active `k_step`/`v_step` straight into `StaticKvArena`.
                unsafe {
                    gpu.launch_rope_inplace(
                        q_step_rot.ptr(),
                        self.rope.cos.ptr(),
                        self.rope.sin.ptr(),
                        pos_offsets_dev.ptr(),
                        batch_size,
                        1,
                        h,
                        hd,
                        self.rope.max_len,
                        false,
                    )?;
                    gpu.launch_rope_inplace(
                        k_step_rot.ptr(),
                        self.rope.cos.ptr(),
                        self.rope.sin.ptr(),
                        pos_offsets_dev.ptr(),
                        batch_size,
                        1,
                        h,
                        hd,
                        self.rope.max_len,
                        false,
                    )?;
                    gpu.launch_flash_attn_step_fwd(
                        q_step_rot.ptr(),
                        Some(k_step_rot.ptr()),
                        Some(v_step.ptr()),
                        kc_ptr,
                        vc_ptr,
                        pos_offsets_dev.ptr(),
                        Some(active_dev.ptr()),
                        batch_size,
                        cache_cap,
                        h,
                        hd,
                        1,
                        attn_scale,
                        attn_out_step.ptr(),
                        attn_lse_step.ptr(),
                        None,
                        None,
                    )?;
                }

                let o_proj_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let lora_o = linear_lora_fwd_bf16(
                    gpu,
                    attn_out_step.ptr(),
                    &blk.o_proj,
                    batch_size,
                    o_proj_out.ptr(),
                    lo,
                    training,
                    philox_seed,
                    philox_step,
                    &mut philox_offset,
                )?;

                let x_mid = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let mlp_norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let mlp_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), batch_size)?;
                // SAFETY: Residual add and MLP RMSNorm.
                unsafe {
                    gpu.launch_add_bf16(x_in_saved.ptr(), o_proj_out.ptr(), step_n, x_mid.ptr())?;
                    gpu.launch_rmsnorm_fwd(
                        x_mid.ptr(),
                        blk.mlp_norm.f32_master.ptr(),
                        batch_size,
                        d_model,
                        eps,
                        mlp_norm_out.ptr(),
                        mlp_inv_rms.ptr(),
                    )?;
                }

                let gate = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_ff_n)?;
                let up = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_ff_n)?;
                let swiglu_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_ff_n)?;
                let mlp_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                linear_fwd_bf16(
                    gpu,
                    mlp_norm_out.ptr(),
                    &blk.gate_proj,
                    batch_size,
                    gate.ptr(),
                )?;
                linear_fwd_bf16(gpu, mlp_norm_out.ptr(), &blk.up_proj, batch_size, up.ptr())?;
                // SAFETY: `gate`, `up`, `swiglu_out` hold `step_ff_n` BF16 elements.
                unsafe {
                    gpu.launch_swiglu_fwd(gate.ptr(), up.ptr(), step_ff_n, swiglu_out.ptr())?;
                }
                linear_fwd_bf16(
                    gpu,
                    swiglu_out.ptr(),
                    &blk.down_proj,
                    batch_size,
                    mlp_out.ptr(),
                )?;

                h_step = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                // SAFETY: Residual add and inactive row masking.
                unsafe {
                    gpu.launch_add_bf16(x_mid.ptr(), mlp_out.ptr(), step_n, h_step.ptr())?;
                    gpu.launch_mask_active_rows_bf16(
                        h_step.ptr(),
                        active_dev.ptr(),
                        batch_size,
                        d_model,
                    )?;
                }
                if return_mid && layer_idx == mid_idx {
                    let mid_copy = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                    // SAFETY: Save hidden state at mid layer for L2Norm & backward.
                    unsafe {
                        gpu.stream
                            .memcpy_d2d_async(mid_copy.ptr(), h_step.ptr(), step_n * 2)?;
                    }
                    h_mid_step = Some(mid_copy);
                }

                step_blocks.push(CudaStepBlockCache {
                    x_in: x_in_saved,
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
                let zm = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let zm_norm = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), batch_size)?;
                // SAFETY: L2-normalize `h_mid_step` and scatter active rows into `z_mid_rollout`.
                unsafe {
                    gpu.launch_l2_norm_fwd(
                        hm.ptr(),
                        batch_size,
                        d_model,
                        eps,
                        zm.ptr(),
                        zm_norm.ptr(),
                    )?;
                    if let Some(ref out_mid) = z_mid_rollout {
                        gpu.launch_scatter_rollout_step_bf16(
                            zm.ptr(),
                            active_dev.ptr(),
                            batch_size,
                            max_steps,
                            s,
                            d_model,
                            out_mid.ptr(),
                        )?;
                    }
                }
                z_mid_norm = Some(zm_norm);
            }

            let (z_enc_step, norm_f_cache) = self.hybrid_norm_fwd(gpu, &h_step, batch_size)?;
            let (p_step, pred_cache) = self.predictor_fwd(
                gpu,
                &z_enc_step,
                batch_size,
                lora,
                training,
                philox_seed,
                philox_step,
                &mut philox_offset,
            )?;

            // SAFETY: Scatter active step outputs into `[B, max_steps, D]` and update `z_cur`.
            unsafe {
                gpu.launch_scatter_rollout_step_bf16(
                    z_enc_step.ptr(),
                    active_dev.ptr(),
                    batch_size,
                    max_steps,
                    s,
                    d_model,
                    z_enc_rollout.ptr(),
                )?;
                gpu.launch_scatter_rollout_step_bf16(
                    p_step.ptr(),
                    active_dev.ptr(),
                    batch_size,
                    max_steps,
                    s,
                    d_model,
                    p_rollout.ptr(),
                )?;
                gpu.stream
                    .memcpy_d2d_async(z_cur.ptr(), p_step.ptr(), step_n * 2)?;
                gpu.launch_mask_active_rows_bf16(
                    z_cur.ptr(),
                    active_dev.ptr(),
                    batch_size,
                    d_model,
                )?;
            }

            steps_cache.push(CudaRolloutStepCache {
                active_dev,
                pos_offsets_dev,
                in_proj: in_proj_cache,
                blocks: step_blocks,
                h_mid: h_mid_step,
                z_mid_norm,
                norm_f: norm_f_cache,
                predictor: pred_cache,
            });
        }

        let prefix_blocks = match (saved_blocks, layer_inputs) {
            (Some(sb), None) => CudaPrefillBlockState::Saved(sb),
            (None, Some(ins)) => CudaPrefillBlockState::Checkpointed {
                layer_inputs: ins,
                layer_philox_offsets,
                training,
                philox_seed,
                philox_step,
            },
            _ => {
                return Err(AppError::InvalidInput(
                    "invalid prefill checkpoint state".to_string(),
                ));
            }
        };

        Ok((
            CudaRolloutOutput {
                z_enc_prefix,
                p_prefix,
                z_enc_rollout,
                p_rollout,
                z_mid_rollout,
                batch_size,
                t_max,
                max_steps,
            },
            CudaRolloutCache {
                batch_size,
                t_max,
                max_steps,
                cache_cap,
                return_mid,
                mid_idx,
                used_step_boundary_emb: use_step_boundary_emb,
                has_any_rollout,
                t0s_dev,
                has_rollout_dev,
                zero_pos_offsets,
                prefix_ids_dev,
                prefix_blocks,
                prefix_norm_f,
                prefix_predictor,
                steps: steps_cache,
            },
        ))
    }

    /// Backpropagates through uncheckpointed rollout BPTT and prefill (with optional recompute).
    /// Zero D2H syncs.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_rollout_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        cache: &CudaRolloutCache,
        d_z_enc_prefix_f32: Option<&DeviceBuf<f32>>,
        d_p_prefix_f32: Option<&DeviceBuf<f32>>,
        d_z_enc_rollout_f32: Option<&DeviceBuf<f32>>,
        d_p_rollout_f32: Option<&DeviceBuf<f32>>,
        d_z_mid_rollout_f32: Option<&DeviceBuf<f32>>,
        lora: Option<&mut CudaLoRAAdapter>,
    ) -> Result<()> {
        self.prefill_and_rollout_bwd_with_radial(
            gpu,
            cache,
            d_z_enc_prefix_f32,
            d_p_prefix_f32,
            d_z_enc_rollout_f32,
            d_p_rollout_f32,
            d_z_mid_rollout_f32,
            lora,
            None,
            None,
        )
    }

    /// Backpropagates through uncheckpointed rollout BPTT and prefill with optional pre-L2
    /// predictor radial gradients (`d_prefix_l2_norm [B*t_max]`, `d_rollout_l2_norm [B*max_steps]`).
    /// Zero D2H syncs.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_rollout_bwd_with_radial(
        &mut self,
        gpu: &mut CudaBackend,
        cache: &CudaRolloutCache,
        d_z_enc_prefix_f32: Option<&DeviceBuf<f32>>,
        d_p_prefix_f32: Option<&DeviceBuf<f32>>,
        d_z_enc_rollout_f32: Option<&DeviceBuf<f32>>,
        d_p_rollout_f32: Option<&DeviceBuf<f32>>,
        d_z_mid_rollout_f32: Option<&DeviceBuf<f32>>,
        mut lora: Option<&mut CudaLoRAAdapter>,
        d_prefix_l2_norm: Option<&DeviceBuf<f32>>,
        d_rollout_l2_norm: Option<&DeviceBuf<f32>>,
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
        let attn_scale = 1.0 / (hd as f32).sqrt();

        if d_z_mid_rollout_f32.is_some() && !cache.return_mid {
            return Err(AppError::InvalidInput(
                "CudaReasoner::prefill_and_rollout_bwd: d_z_mid set when return_mid=false"
                    .to_string(),
            ));
        }

        gpu.kv_arena.zero_grads_async()?;
        let kv_layer_elems = gpu.kv_arena.layout.max_batch_size * h * cache_cap * hd;
        let k_arena_base = gpu.kv_arena.k_cache.ptr();
        let v_arena_base = gpu.kv_arena.v_cache.ptr();
        let dk_arena_base = gpu.kv_arena.dk_cache.ptr();
        let dv_arena_base = gpu.kv_arena.dv_cache.ptr();

        let step_n = b * d_model;
        let step_ff_n = b * d_ff;
        let mut d_z_cur_next = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&gpu.stream), step_n)?;

        // 1. Reverse rollout BPTT (max_steps - 1 down to 0)
        for s in (0..max_steps).rev() {
            let sc = &cache.steps[s];
            let d_p_step = d_z_cur_next;
            // SAFETY: Combine carry-over `d_z_cur_next` with external `d_p_rollout[:, s, :]` and mask inactive.
            unsafe {
                if let Some(ext) = d_p_rollout_f32 {
                    gpu.launch_gather_add_rollout_step_f32_to_bf16(
                        ext.ptr(),
                        sc.active_dev.ptr(),
                        b,
                        max_steps,
                        s,
                        d_model,
                        d_p_step.ptr(),
                    )?;
                } else {
                    gpu.launch_mask_active_rows_bf16(
                        d_p_step.ptr(),
                        sc.active_dev.ptr(),
                        b,
                        d_model,
                    )?;
                }
            }

            let step_radial = d_rollout_l2_norm.map(|buf| (buf.ptr(), max_steps, s));
            let d_z_enc_step = self.predictor_bwd_with_radial(
                gpu,
                &d_p_step,
                &sc.predictor,
                b,
                accum_base,
                lora.as_deref_mut(),
                step_radial,
            )?;
            // SAFETY: Add external `d_z_enc_rollout[:, s, :]` and mask inactive rows.
            unsafe {
                if let Some(ext) = d_z_enc_rollout_f32 {
                    gpu.launch_gather_add_rollout_step_f32_to_bf16(
                        ext.ptr(),
                        sc.active_dev.ptr(),
                        b,
                        max_steps,
                        s,
                        d_model,
                        d_z_enc_step.ptr(),
                    )?;
                } else {
                    gpu.launch_mask_active_rows_bf16(
                        d_z_enc_step.ptr(),
                        sc.active_dev.ptr(),
                        b,
                        d_model,
                    )?;
                }
            }

            let mut d_h = self.hybrid_norm_bwd(gpu, &d_z_enc_step, &sc.norm_f, b, accum_base)?;
            // SAFETY: Zero inactive rows after final HybridNorm backward.
            unsafe {
                gpu.launch_mask_active_rows_bf16(d_h.ptr(), sc.active_dev.ptr(), b, d_model)?;
            }

            for layer_idx in (0..n_layers).rev() {
                if cache.return_mid && layer_idx == cache.mid_idx {
                    if let (Some(ext_mid), Some(hm), Some(zm_norm)) =
                        (d_z_mid_rollout_f32, &sc.h_mid, &sc.z_mid_norm)
                    {
                        let d_zm = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&gpu.stream), step_n)?;
                        let d_h_mid = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                        // SAFETY: Gather active `d_z_mid[:, s, :]`, backprop L2Norm, add to `d_h`.
                        unsafe {
                            gpu.launch_gather_add_rollout_step_f32_to_bf16(
                                ext_mid.ptr(),
                                sc.active_dev.ptr(),
                                b,
                                max_steps,
                                s,
                                d_model,
                                d_zm.ptr(),
                            )?;
                            gpu.launch_l2_norm_bwd(
                                d_zm.ptr(),
                                hm.ptr(),
                                zm_norm.ptr(),
                                b,
                                d_model,
                                eps,
                                d_h_mid.ptr(),
                            )?;
                            gpu.launch_mask_active_rows_bf16(
                                d_h_mid.ptr(),
                                sc.active_dev.ptr(),
                                b,
                                d_model,
                            )?;
                            gpu.launch_add_bf16(d_h.ptr(), d_h_mid.ptr(), step_n, d_h.ptr())?;
                        }
                    }
                }

                let bc = &sc.blocks[layer_idx];
                let blk = &mut self.blocks[layer_idx];

                // MLP backward
                let d_swiglu = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_ff_n)?;
                linear_bwd_bf16(
                    gpu,
                    d_h.ptr(),
                    bc.swiglu_out.ptr(),
                    &mut blk.down_proj,
                    b,
                    d_swiglu.ptr(),
                    accum_base,
                )?;
                let d_gate = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_ff_n)?;
                let d_up = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_ff_n)?;
                // SAFETY: SwiGLU backward over `step_ff_n` elements.
                unsafe {
                    gpu.launch_swiglu_bwd(
                        d_swiglu.ptr(),
                        bc.gate.ptr(),
                        bc.up.ptr(),
                        step_ff_n,
                        d_gate.ptr(),
                        d_up.ptr(),
                    )?;
                }
                let d_mlp_g = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let d_mlp_u = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                linear_bwd_bf16(
                    gpu,
                    d_gate.ptr(),
                    bc.mlp_norm_out.ptr(),
                    &mut blk.gate_proj,
                    b,
                    d_mlp_g.ptr(),
                    accum_base,
                )?;
                linear_bwd_bf16(
                    gpu,
                    d_up.ptr(),
                    bc.mlp_norm_out.ptr(),
                    &mut blk.up_proj,
                    b,
                    d_mlp_u.ptr(),
                    accum_base,
                )?;

                let d_x_mid = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let dw_mlp_ptr = if accum_base {
                    blk.mlp_norm.grad_ptr()?
                } else {
                    self.zero_norm_dw.ptr()
                };
                // SAFETY: Fused residual add `d_x_mid = rmsnorm_bwd(...) + d_h`.
                unsafe {
                    gpu.launch_add_bf16(d_mlp_g.ptr(), d_mlp_u.ptr(), step_n, d_mlp_g.ptr())?;
                    gpu.launch_rmsnorm_bwd(
                        d_mlp_g.ptr(),
                        bc.x_mid.ptr(),
                        blk.mlp_norm.f32_master.ptr(),
                        bc.mlp_inv_rms.ptr(),
                        Some(d_h.ptr()),
                        b,
                        d_model,
                        d_x_mid.ptr(),
                        dw_mlp_ptr,
                    )?;
                }

                // Attention o_proj backward
                let mut l_blk = lora.as_mut().and_then(|l| l.block_lora_mut(layer_idx));
                let lo = l_blk.as_mut().map(|t| &mut *t.3);
                let d_attn_out_step = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                linear_lora_bwd_bf16(
                    gpu,
                    d_x_mid.ptr(),
                    bc.attn_out_step.ptr(),
                    &mut blk.o_proj,
                    b,
                    d_attn_out_step.ptr(),
                    accum_base,
                    lo,
                    bc.lora_o.as_ref(),
                )?;

                let kc_ptr = bf16_ptr_offset(k_arena_base, layer_idx * kv_layer_elems)?;
                let vc_ptr = bf16_ptr_offset(v_arena_base, layer_idx * kv_layer_elems)?;
                let dk_ptr = f32_ptr_offset(dk_arena_base, layer_idx * kv_layer_elems)?;
                let dv_ptr = f32_ptr_offset(dv_arena_base, layer_idx * kv_layer_elems)?;
                let d_q_step = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let d_k_step = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let d_v_step = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;

                // SAFETY: `num_splits = 1` accumulates race-free into FP32 `StaticKvArena` dk/dv;
                // `gather_kv_pos_f32_to_bf16` extracts slot `pos = t0s[bi] + s` for active rows.
                unsafe {
                    gpu.launch_mask_active_rows_bf16(
                        d_attn_out_step.ptr(),
                        sc.active_dev.ptr(),
                        b,
                        d_model,
                    )?;
                    gpu.launch_flash_attn_step_bwd(
                        d_attn_out_step.ptr(),
                        bc.q_step_rot.ptr(),
                        kc_ptr,
                        vc_ptr,
                        bc.attn_out_step.ptr(),
                        bc.attn_lse_step.ptr(),
                        sc.pos_offsets_dev.ptr(),
                        Some(sc.active_dev.ptr()),
                        b,
                        cache_cap,
                        h,
                        hd,
                        1,
                        attn_scale,
                        d_q_step.ptr(),
                        None,
                        dk_ptr,
                        dv_ptr,
                    )?;
                    gpu.launch_gather_kv_pos_f32_to_bf16(
                        dk_ptr,
                        sc.pos_offsets_dev.ptr(),
                        Some(sc.active_dev.ptr()),
                        b,
                        h,
                        cache_cap,
                        hd,
                        d_k_step.ptr(),
                    )?;
                    gpu.launch_gather_kv_pos_f32_to_bf16(
                        dv_ptr,
                        sc.pos_offsets_dev.ptr(),
                        Some(sc.active_dev.ptr()),
                        b,
                        h,
                        cache_cap,
                        hd,
                        d_v_step.ptr(),
                    )?;
                    gpu.launch_rope_inplace(
                        d_q_step.ptr(),
                        self.rope.cos.ptr(),
                        self.rope.sin.ptr(),
                        sc.pos_offsets_dev.ptr(),
                        b,
                        1,
                        h,
                        hd,
                        self.rope.max_len,
                        true,
                    )?;
                    gpu.launch_rope_inplace(
                        d_k_step.ptr(),
                        self.rope.cos.ptr(),
                        self.rope.sin.ptr(),
                        sc.pos_offsets_dev.ptr(),
                        b,
                        1,
                        h,
                        hd,
                        self.rope.max_len,
                        true,
                    )?;
                }

                let (lq, lk, lv) = match l_blk.as_mut() {
                    Some((q, k, v, _)) => (Some(&mut **q), Some(&mut **k), Some(&mut **v)),
                    None => (None, None, None),
                };
                let d_an_q = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let d_an_k = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let d_an_v = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                linear_lora_bwd_bf16(
                    gpu,
                    d_q_step.ptr(),
                    bc.attn_norm_out.ptr(),
                    &mut blk.q_proj,
                    b,
                    d_an_q.ptr(),
                    accum_base,
                    lq,
                    bc.lora_q.as_ref(),
                )?;
                linear_lora_bwd_bf16(
                    gpu,
                    d_k_step.ptr(),
                    bc.attn_norm_out.ptr(),
                    &mut blk.k_proj,
                    b,
                    d_an_k.ptr(),
                    accum_base,
                    lk,
                    bc.lora_k.as_ref(),
                )?;
                linear_lora_bwd_bf16(
                    gpu,
                    d_v_step.ptr(),
                    bc.attn_norm_out.ptr(),
                    &mut blk.v_proj,
                    b,
                    d_an_v.ptr(),
                    accum_base,
                    lv,
                    bc.lora_v.as_ref(),
                )?;

                let d_x_in = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), step_n)?;
                let dw_attn_ptr = if accum_base {
                    blk.attn_norm.grad_ptr()?
                } else {
                    self.zero_norm_dw.ptr()
                };
                // SAFETY: Combine Q/K/V norm grads, fused residual add with `d_x_mid`, mask inactive.
                unsafe {
                    gpu.launch_add_bf16(d_an_q.ptr(), d_an_k.ptr(), step_n, d_an_q.ptr())?;
                    gpu.launch_add_bf16(d_an_q.ptr(), d_an_v.ptr(), step_n, d_an_q.ptr())?;
                    gpu.launch_rmsnorm_bwd(
                        d_an_q.ptr(),
                        bc.x_in.ptr(),
                        blk.attn_norm.f32_master.ptr(),
                        bc.attn_inv_rms.ptr(),
                        Some(d_x_mid.ptr()),
                        b,
                        d_model,
                        d_x_in.ptr(),
                        dw_attn_ptr,
                    )?;
                    gpu.launch_mask_active_rows_bf16(
                        d_x_in.ptr(),
                        sc.active_dev.ptr(),
                        b,
                        d_model,
                    )?;
                }
                d_h = d_x_in;
            }

            d_z_cur_next = self.latent_in_proj_bwd(
                gpu,
                &d_h,
                &sc.in_proj,
                b,
                accum_base,
                lora.as_deref_mut(),
            )?;
            // SAFETY: Mask inactive rows before carrying gradient back to previous step/prefix.
            unsafe {
                gpu.launch_mask_active_rows_bf16(
                    d_z_cur_next.ptr(),
                    sc.active_dev.ptr(),
                    b,
                    d_model,
                )?;
            }
            if cache.used_step_boundary_emb && accum_base {
                if let Some(ref mut sh) = self.step_heads {
                    // SAFETY: `d_z_cur_next` holds `[b, d_model]` half/BF16,
                    // `step_boundary_emb.grad` covers `(s + 1) * d_model` FP32,
                    // `sc.active_dev` holds `b` `i32` flags.
                    unsafe {
                        gpu.launch_step_emb_grad_reduce_f32(
                            d_z_cur_next.ptr(),
                            Some(sc.active_dev.ptr()),
                            sh.step_boundary_emb.grad_ptr()?,
                            b,
                            d_model,
                            s,
                        )?;
                    }
                }
            }
        }

        // 2. Prefill backward (combining KV-cache [0..t0s[bi]] prefix slices only!)
        let prefix_rows = b * t_max;
        let prefix_n = prefix_rows * d_model;
        let d_p_prefix = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&gpu.stream), prefix_n)?;
        // SAFETY: Convert optional external `d_p_prefix_f32`, mask tail, scatter `d_z_cur_next`.
        unsafe {
            if let Some(ext) = d_p_prefix_f32 {
                gpu.launch_f32_to_bf16(ext.ptr(), prefix_n, d_p_prefix.ptr())?;
                gpu.launch_mask_prefix_rows_bf16(
                    d_p_prefix.ptr(),
                    cache.t0s_dev.ptr(),
                    b,
                    t_max,
                    d_model,
                )?;
            }
            if cache.has_any_rollout.iter().any(|&a| a) {
                gpu.launch_mask_active_rows_bf16(
                    d_z_cur_next.ptr(),
                    cache.has_rollout_dev.ptr(),
                    b,
                    d_model,
                )?;
                gpu.launch_scatter_add_prefix_last_bf16(
                    d_z_cur_next.ptr(),
                    cache.t0s_dev.ptr(),
                    b,
                    t_max,
                    d_model,
                    d_p_prefix.ptr(),
                )?;
            }
        }

        let pref_radial = d_prefix_l2_norm.map(|buf| (buf.ptr(), 1usize, 0usize));
        let d_z_enc_prefix = self.predictor_bwd_with_radial(
            gpu,
            &d_p_prefix,
            &cache.prefix_predictor,
            prefix_rows,
            accum_base,
            lora.as_deref_mut(),
            pref_radial,
        )?;
        // SAFETY: Add optional external `d_z_enc_prefix_f32` and mask padded tail rows.
        unsafe {
            if let Some(ext) = d_z_enc_prefix_f32 {
                gpu.launch_add_scaled_f32_to_bf16(
                    d_z_enc_prefix.ptr(),
                    ext.ptr(),
                    1.0,
                    prefix_n,
                    d_z_enc_prefix.ptr(),
                )?;
            }
            gpu.launch_mask_prefix_rows_bf16(
                d_z_enc_prefix.ptr(),
                cache.t0s_dev.ptr(),
                b,
                t_max,
                d_model,
            )?;
        }

        let mut d_x = self.hybrid_norm_bwd(
            gpu,
            &d_z_enc_prefix,
            &cache.prefix_norm_f,
            prefix_rows,
            accum_base,
        )?;
        // SAFETY: Mask padded tail rows after HybridNorm backward.
        unsafe {
            gpu.launch_mask_prefix_rows_bf16(d_x.ptr(), cache.t0s_dev.ptr(), b, t_max, d_model)?;
        }

        for layer_idx in (0..n_layers).rev() {
            let dk_ptr = f32_ptr_offset(dk_arena_base, layer_idx * kv_layer_elems)?;
            let dv_ptr = f32_ptr_offset(dv_arena_base, layer_idx * kv_layer_elems)?;
            d_x = match &cache.prefix_blocks {
                CudaPrefillBlockState::Saved(sb) => {
                    let l_blk = lora.as_mut().and_then(|l| l.block_lora_mut(layer_idx));
                    self.blocks[layer_idx].backward_prefill(
                        gpu,
                        &d_x,
                        &sb[layer_idx],
                        b,
                        t_max,
                        h,
                        hd,
                        d_ff,
                        true,
                        Some(&cache.t0s_dev),
                        &self.rope,
                        &cache.zero_pos_offsets,
                        Some(dk_ptr),
                        Some(dv_ptr),
                        cache_cap,
                        accum_base,
                        &self.zero_norm_dw,
                        l_blk,
                    )?
                }
                CudaPrefillBlockState::Checkpointed {
                    layer_inputs,
                    layer_philox_offsets,
                    training,
                    philox_seed,
                    philox_step,
                } => {
                    let mut recompute_off = layer_philox_offsets[layer_idx];
                    let recomputed = {
                        let l_blk_ref = lora.as_deref().and_then(|l| l.block_lora(layer_idx));
                        let (_, bc) = self.blocks[layer_idx].forward_prefill(
                            gpu,
                            &layer_inputs[layer_idx],
                            b,
                            t_max,
                            h,
                            hd,
                            d_ff,
                            eps,
                            true,
                            Some(&cache.t0s_dev),
                            &self.rope,
                            &cache.zero_pos_offsets,
                            0,
                            None,
                            None,
                            l_blk_ref,
                            *training,
                            *philox_seed,
                            *philox_step,
                            &mut recompute_off,
                        )?;
                        bc
                    };
                    let l_blk_mut = lora.as_mut().and_then(|l| l.block_lora_mut(layer_idx));
                    self.blocks[layer_idx].backward_prefill(
                        gpu,
                        &d_x,
                        &recomputed,
                        b,
                        t_max,
                        h,
                        hd,
                        d_ff,
                        true,
                        Some(&cache.t0s_dev),
                        &self.rope,
                        &cache.zero_pos_offsets,
                        Some(dk_ptr),
                        Some(dv_ptr),
                        cache_cap,
                        accum_base,
                        &self.zero_norm_dw,
                        l_blk_mut,
                    )?
                }
            };
        }

        if accum_base {
            let emb_g_ptr = self.tok_emb.grad_ptr()?;
            // SAFETY: Padded tail rows in `d_x` are zero and `prefix_ids_dev` holds safe token ids.
            unsafe {
                gpu.launch_mask_prefix_rows_bf16(
                    d_x.ptr(),
                    cache.t0s_dev.ptr(),
                    b,
                    t_max,
                    d_model,
                )?;
                gpu.launch_embedding_bwd(
                    d_x.ptr(),
                    cache.prefix_ids_dev.ptr(),
                    self.cfg.vocab_size,
                    prefix_rows,
                    d_model,
                    emb_g_ptr,
                )?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shared chunked vocab CE helper (zero D2H sync, avoids [B*T, V] FP32 alloc)
// ---------------------------------------------------------------------------

fn count_and_validate_targets(targets_host: &[i32], vocab: usize, caller: &str) -> Result<usize> {
    let mut total_valid = 0usize;
    for (i, &t) in targets_host.iter().enumerate() {
        if t == IGNORE_INDEX {
            continue;
        }
        if t < 0 || (t as usize) >= vocab {
            return Err(AppError::InvalidInput(format!(
                "{caller}: target[{i}]={t} out of bounds for vocab_size={vocab}"
            )));
        }
        total_valid += 1;
    }
    Ok(total_valid)
}

#[allow(clippy::too_many_arguments)]
fn chunked_lm_head_ce_loss_only(
    gpu: &mut CudaBackend,
    norm_out: &DeviceBuf<u16>,
    lm_head: &CudaParam,
    n_tokens: usize,
    d_model: usize,
    vocab: usize,
    targets_host: &[i32],
) -> Result<(f64, usize)> {
    let total_valid =
        count_and_validate_targets(targets_host, vocab, "chunked_lm_head_ce_loss_only")?;
    if total_valid == 0 || n_tokens == 0 {
        return Ok((0.0, 0));
    }

    let max_chunk = n_tokens.min(CE_TOKEN_CHUNK);
    let logits_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), max_chunk * vocab)?;
    let logits_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), max_chunk * vocab)?;
    let nll_dev = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), 1)?;

    let mut tok_start = 0usize;
    while tok_start < n_tokens {
        let tok_end = (tok_start + CE_TOKEN_CHUNK).min(n_tokens);
        let c_len = tok_end - tok_start;
        let t_slice = &targets_host[tok_start..tok_end];
        let c_valid: usize = t_slice.iter().filter(|&&t| t != IGNORE_INDEX).count();
        if c_valid == 0 {
            tok_start = tok_end;
            continue;
        }
        let targets_chunk_dev = upload_i32_buf(&gpu.stream, t_slice)?;
        let norm_chunk_ptr = bf16_ptr_offset(norm_out.ptr(), tok_start * d_model)?;
        let c_elems = c_len * vocab;

        linear_fwd_bf16(gpu, norm_chunk_ptr, lm_head, c_len, logits_bf16.ptr())?;
        // SAFETY: `grad_scale = c_valid` cancels `1 / c_valid` inside `chunked_ce_fwd_bwd_kernel`
        // so `nll_dev` accumulates the exact unsmoothed chunk NLL sum without touching `gpu.metrics`.
        unsafe {
            gpu.launch_bf16_to_f32(logits_bf16.ptr(), c_elems, logits_f32.ptr())?;
            gpu.launch_chunked_ce_fwd_bwd(
                logits_f32.ptr(),
                targets_chunk_dev.ptr(),
                c_len,
                vocab,
                IGNORE_INDEX,
                0.0,
                c_valid as f32,
                logits_f32.ptr(),
                Some(nll_dev.ptr()),
                None,
                None,
                None,
                None,
            )?;
        }
        tok_start = tok_end;
    }

    let mut nll_host = [0.0f32; 1];
    nll_dev.download(&mut nll_host)?;
    Ok((nll_host[0] as f64, total_valid))
}

#[allow(clippy::too_many_arguments)]
fn chunked_lm_head_ce_bwd(
    gpu: &mut CudaBackend,
    norm_out: &DeviceBuf<u16>,
    lm_head: &mut CudaParam,
    n_tokens: usize,
    d_model: usize,
    vocab: usize,
    targets_host: &[i32],
    label_smoothing: f32,
    grad_scale: f32,
    with_metrics: bool,
    metric_loss_slot: Option<MetricSlot>,
    metric_valid_slot: Option<MetricSlot>,
) -> Result<(usize, DeviceBuf<u16>)> {
    let total_valid = count_and_validate_targets(targets_host, vocab, "chunked_lm_head_ce_bwd")?;
    let d_norm_out = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&gpu.stream), n_tokens * d_model)?;
    if total_valid == 0 || n_tokens == 0 {
        return Ok((0, d_norm_out));
    }

    let max_chunk = n_tokens.min(CE_TOKEN_CHUNK);
    let logits_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), max_chunk * vocab)?;
    let logits_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), max_chunk * vocab)?;
    let d_logits_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), max_chunk * vocab)?;

    let mut tok_start = 0usize;
    while tok_start < n_tokens {
        let tok_end = (tok_start + CE_TOKEN_CHUNK).min(n_tokens);
        let c_len = tok_end - tok_start;
        let t_slice = &targets_host[tok_start..tok_end];
        let c_valid: usize = t_slice.iter().filter(|&&t| t != IGNORE_INDEX).count();
        if c_valid == 0 {
            tok_start = tok_end;
            continue;
        }
        let targets_chunk_dev = upload_i32_buf(&gpu.stream, t_slice)?;
        let norm_chunk_ptr = bf16_ptr_offset(norm_out.ptr(), tok_start * d_model)?;
        let d_norm_chunk_ptr = bf16_ptr_offset(d_norm_out.ptr(), tok_start * d_model)?;
        let c_elems = c_len * vocab;
        // Exact global-mean CE scaling with zero D2H sync!
        let chunk_scale = grad_scale * ((c_valid as f32) / (total_valid as f32));

        linear_fwd_bf16(gpu, norm_chunk_ptr, lm_head, c_len, logits_bf16.ptr())?;
        // SAFETY: Buffers hold `c_elems` elements; in-place `d_logits == logits_f32`.
        unsafe {
            gpu.launch_bf16_to_f32(logits_bf16.ptr(), c_elems, logits_f32.ptr())?;
            gpu.launch_chunked_ce_fwd_bwd(
                logits_f32.ptr(),
                targets_chunk_dev.ptr(),
                c_len,
                vocab,
                IGNORE_INDEX,
                label_smoothing,
                chunk_scale,
                logits_f32.ptr(),
                None,
                None,
                with_metrics.then_some(&gpu.metrics),
                metric_loss_slot,
                metric_valid_slot,
            )?;
            gpu.launch_f32_to_bf16(logits_f32.ptr(), c_elems, d_logits_bf16.ptr())?;
        }
        linear_bwd_bf16(
            gpu,
            d_logits_bf16.ptr(),
            norm_chunk_ptr,
            lm_head,
            c_len,
            d_norm_chunk_ptr,
            true,
        )?;
        tok_start = tok_end;
    }

    Ok((total_valid, d_norm_out))
}

// ---------------------------------------------------------------------------
// GPU-resident ReasonerPhase1
// ---------------------------------------------------------------------------

pub struct CudaReasonerPhase1 {
    pub cfg: ModelConfig,
    pub tok_emb: CudaParam,
    pub blocks: Vec<CudaTransformerBlock>,
    pub norm_f_weight: CudaParam,
    pub lm_head: Option<CudaParam>,
    rope: CudaRopeTables,
    zero_norm_dw: DeviceBuf<f32>,
}

impl CudaReasonerPhase1 {
    pub fn from_cpu(gpu: &CudaBackend, cpu: &ReasonerPhase1) -> Result<Self> {
        let head_dim = cpu.cfg.d_model / cpu.cfg.n_heads;
        let tok_emb = CudaParam::from_param(gpu, &cpu.tok_emb, true, true)?;
        let mut blocks = Vec::with_capacity(cpu.blocks.len());
        for blk in &cpu.blocks {
            blocks.push(CudaTransformerBlock::from_cpu(gpu, blk, true)?);
        }
        let norm_f_weight = CudaParam::from_param(gpu, &cpu.norm_f_weight, false, true)?;
        let lm_head = match &cpu.lm_head {
            Some(lh) => Some(CudaParam::from_param(gpu, lh, true, true)?),
            None => None,
        };
        let rope = CudaRopeTables::new(
            &gpu.stream,
            cpu.cfg.ctx_len,
            head_dim,
            cpu.cfg.rope_theta as f32,
        )?;
        let zero_norm_dw = DeviceBuf::alloc_zeroed(Rc::clone(&gpu.stream), cpu.cfg.d_model)?;
        Ok(Self {
            cfg: cpu.cfg.clone(),
            tok_emb,
            blocks,
            norm_f_weight,
            lm_head,
            rope,
            zero_norm_dw,
        })
    }

    pub fn sync_to_cpu(&self, dst: &mut ReasonerPhase1) -> Result<()> {
        self.tok_emb.download_to_param(&mut dst.tok_emb)?;
        for (sb, db) in self.blocks.iter().zip(dst.blocks.iter_mut()) {
            sb.sync_to_cpu(db)?;
        }
        self.norm_f_weight
            .download_to_param(&mut dst.norm_f_weight)?;
        if let (Some(slh), Some(dlh)) = (&self.lm_head, &mut dst.lm_head) {
            slh.download_to_param(dlh)?;
        }
        Ok(())
    }

    pub fn params(&self) -> Vec<&CudaParam> {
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

    pub fn params_mut(&mut self) -> Vec<&mut CudaParam> {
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

    pub fn zero_grad_async(&self) -> Result<()> {
        for p in self.params() {
            p.zero_grad_async()?;
        }
        self.zero_norm_dw.zero_async()
    }

    /// Forward-only chunked next-token CE evaluation returning `(total_nll, total_valid_tokens)`.
    /// Does not write gradients or mutate `gpu.metrics`.
    pub fn forward_loss_only(
        &mut self,
        gpu: &mut CudaBackend,
        input_ids: &[u32],
        targets_host: &[i32],
        batch_size: usize,
        seq_len: usize,
        _prefill_checkpoint: bool,
    ) -> Result<(f64, usize)> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let rows = batch_size.checked_mul(seq_len).ok_or_else(|| {
            AppError::InvalidInput("CudaReasonerPhase1 rows overflow".to_string())
        })?;
        if input_ids.len() != rows || targets_host.len() != rows {
            return Err(AppError::ShapeMismatch {
                name: "CudaReasonerPhase1::forward_loss_only.input_ids/targets".to_string(),
                expected: vec![batch_size, seq_len],
                got: vec![input_ids.len(), targets_host.len()],
            });
        }
        let n = rows.checked_mul(d_model).ok_or_else(|| {
            AppError::InvalidInput("CudaReasonerPhase1 activation size overflow".to_string())
        })?;
        if rows == 0 {
            return Ok((0.0, 0));
        }

        self.rope.ensure_len(&gpu.stream, seq_len)?;
        let input_ids_dev = upload_u32_buf(&gpu.stream, input_ids)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let emb_ptr = self.tok_emb.bf16_ptr()?;
        // SAFETY: Embedding lookup `[vocab, d_model] x [rows]` in BF16.
        unsafe {
            gpu.launch_embedding_fwd(emb_ptr, input_ids_dev.ptr(), vocab, rows, d_model, x.ptr())?;
        }

        let mut dummy_off = 0u64;
        for blk in &self.blocks {
            let (next, _bc) = blk.forward_prefill(
                gpu,
                &x,
                batch_size,
                seq_len,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                true,
                None,
                &self.rope,
                &zero_pos_offsets,
                0,
                None,
                None,
                None,
                false,
                0,
                0,
                &mut dummy_off,
            )?;
            x = next;
        }

        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        // SAFETY: Final RMSNorm over `[rows, d_model]`.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                rows,
                d_model,
                eps,
                norm_out.ptr(),
                inv_rms.ptr(),
            )?;
        }

        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        chunked_lm_head_ce_loss_only(gpu, &norm_out, head_w, rows, d_model, vocab, targets_host)
    }

    /// Chunked forward + backward pass for next-token CE (`label_smoothing = 0.0`).
    /// Supports both uncheckpointed caches and block-boundary gradient checkpointing.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        input_ids: &[u32],
        targets_host: &[i32],
        batch_size: usize,
        seq_len: usize,
        loss_scale: f32,
        prefill_checkpoint: bool,
        with_metrics: bool,
    ) -> Result<usize> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let rows = batch_size.checked_mul(seq_len).ok_or_else(|| {
            AppError::InvalidInput("CudaReasonerPhase1 rows overflow".to_string())
        })?;
        if input_ids.len() != rows || targets_host.len() != rows {
            return Err(AppError::ShapeMismatch {
                name: "CudaReasonerPhase1::forward_bwd.input_ids/targets".to_string(),
                expected: vec![batch_size, seq_len],
                got: vec![input_ids.len(), targets_host.len()],
            });
        }
        if !loss_scale.is_finite() {
            return Err(AppError::InvalidInput(format!(
                "CudaReasonerPhase1::forward_bwd: loss_scale must be finite, got {loss_scale}"
            )));
        }
        let n = rows.checked_mul(d_model).ok_or_else(|| {
            AppError::InvalidInput("CudaReasonerPhase1 activation size overflow".to_string())
        })?;
        if rows == 0 {
            return Ok(0);
        }

        self.rope.ensure_len(&gpu.stream, seq_len)?;
        let input_ids_dev = upload_u32_buf(&gpu.stream, input_ids)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let emb_ptr = self.tok_emb.bf16_ptr()?;
        // SAFETY: Embedding lookup `[vocab, d_model] x [rows]` in BF16.
        unsafe {
            gpu.launch_embedding_fwd(emb_ptr, input_ids_dev.ptr(), vocab, rows, d_model, x.ptr())?;
        }

        let mut block_caches = if prefill_checkpoint {
            None
        } else {
            Some(Vec::with_capacity(self.blocks.len()))
        };
        let mut block_inputs = if prefill_checkpoint {
            Some(Vec::with_capacity(self.blocks.len()))
        } else {
            None
        };
        let mut dummy_off = 0u64;
        for blk in &self.blocks {
            if let Some(ref mut ins) = block_inputs {
                let copy = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
                // SAFETY: Save block input BF16 boundary for checkpointed recompute.
                unsafe {
                    gpu.stream.memcpy_d2d_async(copy.ptr(), x.ptr(), n * 2)?;
                }
                ins.push(copy);
            }
            let (next, bc) = blk.forward_prefill(
                gpu,
                &x,
                batch_size,
                seq_len,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                true,
                None,
                &self.rope,
                &zero_pos_offsets,
                0,
                None,
                None,
                None,
                false,
                0,
                0,
                &mut dummy_off,
            )?;
            x = next;
            if let Some(ref mut caches) = block_caches {
                caches.push(bc);
            }
        }

        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        // SAFETY: Final RMSNorm over `[rows, d_model]`.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                rows,
                d_model,
                eps,
                norm_out.ptr(),
                inv_rms.ptr(),
            )?;
        }

        let head_w = self.lm_head.as_mut().unwrap_or(&mut self.tok_emb);
        let (valid_tokens, d_norm_out) = chunked_lm_head_ce_bwd(
            gpu,
            &norm_out,
            head_w,
            rows,
            d_model,
            vocab,
            targets_host,
            0.0,
            loss_scale,
            with_metrics,
            Some(MetricSlot::CeLoss),
            Some(MetricSlot::ValidTokens),
        )?;
        if valid_tokens == 0 {
            return Ok(0);
        }

        let mut d_x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let nf_g = self.norm_f_weight.grad_ptr()?;
        // SAFETY: Final RMSNorm backward.
        unsafe {
            gpu.launch_rmsnorm_bwd(
                d_norm_out.ptr(),
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                inv_rms.ptr(),
                None,
                rows,
                d_model,
                d_x.ptr(),
                nf_g,
            )?;
        }

        for layer_idx in (0..self.blocks.len()).rev() {
            d_x = if let Some(ref caches) = block_caches {
                self.blocks[layer_idx].backward_prefill(
                    gpu,
                    &d_x,
                    &caches[layer_idx],
                    batch_size,
                    seq_len,
                    h,
                    hd,
                    self.cfg.d_ff,
                    true,
                    None,
                    &self.rope,
                    &zero_pos_offsets,
                    None,
                    None,
                    0,
                    true,
                    &self.zero_norm_dw,
                    None,
                )?
            } else {
                let blk_in = &block_inputs.as_ref().ok_or_else(|| {
                    AppError::InvalidInput("missing Phase 1 checkpoint inputs".to_string())
                })?[layer_idx];
                let (_next, bc) = self.blocks[layer_idx].forward_prefill(
                    gpu,
                    blk_in,
                    batch_size,
                    seq_len,
                    h,
                    hd,
                    self.cfg.d_ff,
                    eps,
                    true,
                    None,
                    &self.rope,
                    &zero_pos_offsets,
                    0,
                    None,
                    None,
                    None,
                    false,
                    0,
                    0,
                    &mut dummy_off,
                )?;
                self.blocks[layer_idx].backward_prefill(
                    gpu,
                    &d_x,
                    &bc,
                    batch_size,
                    seq_len,
                    h,
                    hd,
                    self.cfg.d_ff,
                    true,
                    None,
                    &self.rope,
                    &zero_pos_offsets,
                    None,
                    None,
                    0,
                    true,
                    &self.zero_norm_dw,
                    None,
                )?
            };
        }

        let emb_g_ptr = self.tok_emb.grad_ptr()?;
        // SAFETY: Accumulate embedding gradients into tied/untied `tok_emb.grad_f32`.
        unsafe {
            gpu.launch_embedding_bwd(
                d_x.ptr(),
                input_ids_dev.ptr(),
                vocab,
                rows,
                d_model,
                emb_g_ptr,
            )?;
        }

        Ok(valid_tokens)
    }

    /// Dedicated parity trace forward+backward pass (zero overhead on `forward_bwd`).
    /// Returns `(stages, valid_tokens)` with `embed`, `blocks.{i}.post_attn`,
    /// `blocks.{i}.post_mlp`, `norm_f`, `logits`, `loss`.
    pub fn trace_forward_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        input_ids: &[u32],
        targets_host: &[i32],
        batch_size: usize,
        seq_len: usize,
        loss_scale: f32,
    ) -> Result<(super::NamedTraceStages, usize)> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let rows = batch_size * seq_len;
        let n = rows * d_model;
        let mut stages: Vec<(String, Vec<f32>)> = Vec::with_capacity(4 + self.blocks.len() * 2);

        gpu.metrics.zero_async()?;
        self.rope.ensure_len(&gpu.stream, seq_len)?;
        let input_ids_dev = upload_u32_buf(&gpu.stream, input_ids)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let emb_ptr = self.tok_emb.bf16_ptr()?;
        // SAFETY: Embedding lookup `[vocab, d_model] x [rows]` in BF16.
        unsafe {
            gpu.launch_embedding_fwd(emb_ptr, input_ids_dev.ptr(), vocab, rows, d_model, x.ptr())?;
        }
        stages.push(("embed".to_string(), download_bf16_to_f32(&x)?));

        let mut block_caches = Vec::with_capacity(self.blocks.len());
        let mut dummy_off = 0u64;
        for (i, blk) in self.blocks.iter().enumerate() {
            let (next, bc) = blk.forward_prefill(
                gpu,
                &x,
                batch_size,
                seq_len,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                true,
                None,
                &self.rope,
                &zero_pos_offsets,
                0,
                None,
                None,
                None,
                false,
                0,
                0,
                &mut dummy_off,
            )?;
            stages.push((
                format!("blocks.{i}.post_attn"),
                download_bf16_to_f32(&bc.x_mid)?,
            ));
            stages.push((format!("blocks.{i}.post_mlp"), download_bf16_to_f32(&next)?));
            x = next;
            block_caches.push(bc);
        }

        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        // SAFETY: Final RMSNorm over `[rows, d_model]`.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                rows,
                d_model,
                eps,
                norm_out.ptr(),
                inv_rms.ptr(),
            )?;
        }
        stages.push(("norm_f".to_string(), download_bf16_to_f32(&norm_out)?));

        let logits_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * vocab)?;
        {
            let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
            linear_fwd_bf16(gpu, norm_out.ptr(), head_w, rows, logits_bf16.ptr())?;
        }
        stages.push(("logits".to_string(), download_bf16_to_f32(&logits_bf16)?));

        let head_w = self.lm_head.as_mut().unwrap_or(&mut self.tok_emb);
        let (valid_tokens, d_norm_out) = chunked_lm_head_ce_bwd(
            gpu,
            &norm_out,
            head_w,
            rows,
            d_model,
            vocab,
            targets_host,
            0.0,
            loss_scale,
            true,
            Some(MetricSlot::CeLoss),
            Some(MetricSlot::ValidTokens),
        )?;
        let m_host = gpu.metrics.read_host()?;
        let ce_loss = m_host[MetricSlot::CeLoss as usize];
        stages.push(("loss".to_string(), vec![ce_loss]));

        if valid_tokens == 0 {
            return Ok((stages, 0));
        }

        let mut d_x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), n)?;
        let nf_g = self.norm_f_weight.grad_ptr()?;
        // SAFETY: Final RMSNorm backward.
        unsafe {
            gpu.launch_rmsnorm_bwd(
                d_norm_out.ptr(),
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                inv_rms.ptr(),
                None,
                rows,
                d_model,
                d_x.ptr(),
                nf_g,
            )?;
        }

        for layer_idx in (0..self.blocks.len()).rev() {
            d_x = self.blocks[layer_idx].backward_prefill(
                gpu,
                &d_x,
                &block_caches[layer_idx],
                batch_size,
                seq_len,
                h,
                hd,
                self.cfg.d_ff,
                true,
                None,
                &self.rope,
                &zero_pos_offsets,
                None,
                None,
                0,
                true,
                &self.zero_norm_dw,
                None,
            )?;
        }

        let emb_g_ptr = self.tok_emb.grad_ptr()?;
        // SAFETY: Accumulate embedding gradients into tied/untied `tok_emb.grad_f32`.
        unsafe {
            gpu.launch_embedding_bwd(
                d_x.ptr(),
                input_ids_dev.ptr(),
                vocab,
                rows,
                d_model,
                emb_g_ptr,
            )?;
        }

        Ok((stages, valid_tokens))
    }
}

// ---------------------------------------------------------------------------
// GPU-resident MonoTalker
// ---------------------------------------------------------------------------

pub struct CudaMonoTalker {
    pub cfg: ModelConfig,
    pub blocks: Vec<CudaTransformerBlock>,
    pub norm_f_weight: CudaParam,
    pub lm_head: CudaParam,
    rope: CudaRopeTables,
    zero_norm_dw: DeviceBuf<f32>,
}

impl CudaMonoTalker {
    pub fn from_cpu(gpu: &CudaBackend, cpu: &MonoTalker) -> Result<Self> {
        let head_dim = cpu.cfg.d_model / cpu.cfg.n_heads;
        let mut blocks = Vec::with_capacity(cpu.blocks.len());
        for blk in &cpu.blocks {
            blocks.push(CudaTransformerBlock::from_cpu(gpu, blk, true)?);
        }
        let norm_f_weight = CudaParam::from_param(gpu, &cpu.norm_f_weight, false, true)?;
        let lm_head = CudaParam::from_param(gpu, &cpu.lm_head, true, true)?;
        let rope_len = cpu.cfg.ctx_len.max(cpu.cfg.latent_steps);
        let rope = CudaRopeTables::new(&gpu.stream, rope_len, head_dim, cpu.cfg.rope_theta as f32)?;
        let zero_norm_dw = DeviceBuf::alloc_zeroed(Rc::clone(&gpu.stream), cpu.cfg.d_model)?;
        Ok(Self {
            cfg: cpu.cfg.clone(),
            blocks,
            norm_f_weight,
            lm_head,
            rope,
            zero_norm_dw,
        })
    }

    pub fn sync_to_cpu(&self, dst: &mut MonoTalker) -> Result<()> {
        for (sb, db) in self.blocks.iter().zip(dst.blocks.iter_mut()) {
            sb.sync_to_cpu(db)?;
        }
        self.norm_f_weight
            .download_to_param(&mut dst.norm_f_weight)?;
        self.lm_head.download_to_param(&mut dst.lm_head)
    }

    pub fn params(&self) -> Vec<&CudaParam> {
        let mut out = Vec::with_capacity(self.blocks.len() * 9 + 2);
        for blk in &self.blocks {
            out.extend_from_slice(&blk.params());
        }
        out.push(&self.norm_f_weight);
        out.push(&self.lm_head);
        out
    }

    pub fn params_mut(&mut self) -> Vec<&mut CudaParam> {
        let mut out = Vec::with_capacity(self.blocks.len() * 9 + 2);
        for blk in &mut self.blocks {
            out.extend(blk.params_mut());
        }
        out.push(&mut self.norm_f_weight);
        out.push(&mut self.lm_head);
        out
    }

    pub fn zero_grad_async(&self) -> Result<()> {
        for p in self.params() {
            p.zero_grad_async()?;
        }
        self.zero_norm_dw.zero_async()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        latents_bf16: &DeviceBuf<u16>,
        batch_size: usize,
        m_steps: usize,
        targets_host: &[i32],
        t_tgt: usize,
        grad_scale: f32,
        d_latents_out: Option<&mut DeviceBuf<f32>>,
        with_metrics: bool,
    ) -> Result<usize> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let rows = batch_size * m_steps;
        if latents_bf16.len() != rows * d_model {
            return Err(AppError::ShapeMismatch {
                name: "CudaMonoTalker::forward_bwd.latents".to_string(),
                expected: vec![batch_size, m_steps, d_model],
                got: vec![latents_bf16.len()],
            });
        }
        if t_tgt > m_steps || targets_host.len() != batch_size * t_tgt {
            return Err(AppError::InvalidInput(format!(
                "CudaMonoTalker::forward_bwd invalid target dims: t_tgt={t_tgt}, m_steps={m_steps}, targets={}",
                targets_host.len()
            )));
        }

        self.rope.ensure_len(&gpu.stream, m_steps)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * d_model)?;
        // SAFETY: Copy input latents `[B, M, D]` BF16.
        unsafe {
            gpu.stream
                .memcpy_d2d_async(x.ptr(), latents_bf16.ptr(), rows * d_model * 2)?;
        }

        let mut caches = Vec::with_capacity(self.blocks.len());
        let mut dummy_off = 0u64;
        for blk in &self.blocks {
            let (next, bc) = blk.forward_prefill(
                gpu,
                &x,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                true,
                None,
                &self.rope,
                &zero_pos_offsets,
                0,
                None,
                None,
                None,
                false,
                0,
                0,
                &mut dummy_off,
            )?;
            x = next;
            caches.push(bc);
        }

        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * d_model)?;
        let inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        // SAFETY: Final RMSNorm over `[rows, d_model]`.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                rows,
                d_model,
                eps,
                norm_out.ptr(),
                inv_rms.ptr(),
            )?;
        }

        let (valid_tokens, d_norm_out) = if t_tgt == m_steps {
            chunked_lm_head_ce_bwd(
                gpu,
                &norm_out,
                &mut self.lm_head,
                rows,
                d_model,
                vocab,
                targets_host,
                0.0,
                grad_scale,
                with_metrics,
                Some(MetricSlot::CeLoss),
                Some(MetricSlot::ValidTokens),
            )?
        } else {
            let sliced_n = batch_size * t_tgt;
            let norm_sliced = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), sliced_n * d_model)?;
            let row_bytes = t_tgt * d_model * 2;
            for bi in 0..batch_size {
                let src_p = bf16_ptr_offset(norm_out.ptr(), bi * m_steps * d_model)?;
                let dst_p = bf16_ptr_offset(norm_sliced.ptr(), bi * t_tgt * d_model)?;
                // SAFETY: Non-overlapping `[bi, 0..t_tgt]` slice copy.
                unsafe { gpu.stream.memcpy_d2d_async(dst_p, src_p, row_bytes)? };
            }
            let (vc, d_sliced) = chunked_lm_head_ce_bwd(
                gpu,
                &norm_sliced,
                &mut self.lm_head,
                sliced_n,
                d_model,
                vocab,
                targets_host,
                0.0,
                grad_scale,
                with_metrics,
                Some(MetricSlot::CeLoss),
                Some(MetricSlot::ValidTokens),
            )?;
            let d_full = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&gpu.stream), rows * d_model)?;
            for bi in 0..batch_size {
                let src_p = bf16_ptr_offset(d_sliced.ptr(), bi * t_tgt * d_model)?;
                let dst_p = bf16_ptr_offset(d_full.ptr(), bi * m_steps * d_model)?;
                // SAFETY: Scatter gradient back to `[bi, 0..t_tgt]`, leaving `[t_tgt..m_steps]` zero.
                unsafe { gpu.stream.memcpy_d2d_async(dst_p, src_p, row_bytes)? };
            }
            (vc, d_full)
        };

        if valid_tokens == 0 {
            if let Some(dl) = d_latents_out {
                dl.zero_async()?;
            }
            return Ok(0);
        }

        let mut d_x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * d_model)?;
        let nf_g = self.norm_f_weight.grad_ptr()?;
        // SAFETY: Final RMSNorm backward.
        unsafe {
            gpu.launch_rmsnorm_bwd(
                d_norm_out.ptr(),
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                inv_rms.ptr(),
                None,
                rows,
                d_model,
                d_x.ptr(),
                nf_g,
            )?;
        }

        for layer_idx in (0..self.blocks.len()).rev() {
            d_x = self.blocks[layer_idx].backward_prefill(
                gpu,
                &d_x,
                &caches[layer_idx],
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                true,
                None,
                &self.rope,
                &zero_pos_offsets,
                None,
                None,
                0,
                true,
                &self.zero_norm_dw,
                None,
            )?;
        }

        if let Some(dl) = d_latents_out {
            // SAFETY: Convert BF16 `d_x` into FP32 `d_latents_out`.
            unsafe { gpu.launch_bf16_to_f32(d_x.ptr(), rows * d_model, dl.ptr())? };
        }
        Ok(valid_tokens)
    }

    /// Dedicated parity trace forward+backward pass (zero overhead on `forward_bwd`).
    /// Returns `(stages, valid_tokens)` with `latent_in`, `blocks.{i}.post_attn`,
    /// `blocks.{i}.post_mlp`, `logits`, `loss`.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_forward_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        latents_bf16: &DeviceBuf<u16>,
        batch_size: usize,
        m_steps: usize,
        targets_host: &[i32],
        t_tgt: usize,
        grad_scale: f32,
    ) -> Result<(super::NamedTraceStages, usize)> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let rows = batch_size * m_steps;
        let mut stages: Vec<(String, Vec<f32>)> = Vec::with_capacity(3 + self.blocks.len() * 2);

        gpu.metrics.zero_async()?;
        self.rope.ensure_len(&gpu.stream, m_steps)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * d_model)?;
        // SAFETY: Copy input latents `[B, M, D]` BF16.
        unsafe {
            gpu.stream
                .memcpy_d2d_async(x.ptr(), latents_bf16.ptr(), rows * d_model * 2)?;
        }
        stages.push(("latent_in".to_string(), download_bf16_to_f32(&x)?));

        let mut caches = Vec::with_capacity(self.blocks.len());
        let mut dummy_off = 0u64;
        for (i, blk) in self.blocks.iter().enumerate() {
            let (next, bc) = blk.forward_prefill(
                gpu,
                &x,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                true,
                None,
                &self.rope,
                &zero_pos_offsets,
                0,
                None,
                None,
                None,
                false,
                0,
                0,
                &mut dummy_off,
            )?;
            stages.push((
                format!("blocks.{i}.post_attn"),
                download_bf16_to_f32(&bc.x_mid)?,
            ));
            stages.push((format!("blocks.{i}.post_mlp"), download_bf16_to_f32(&next)?));
            x = next;
            caches.push(bc);
        }

        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * d_model)?;
        let inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), rows)?;
        // SAFETY: Final RMSNorm over `[rows, d_model]`.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                rows,
                d_model,
                eps,
                norm_out.ptr(),
                inv_rms.ptr(),
            )?;
        }
        let logits_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * vocab)?;
        linear_fwd_bf16(gpu, norm_out.ptr(), &self.lm_head, rows, logits_bf16.ptr())?;
        stages.push(("logits".to_string(), download_bf16_to_f32(&logits_bf16)?));

        let (valid_tokens, d_norm_out) = if t_tgt == m_steps {
            chunked_lm_head_ce_bwd(
                gpu,
                &norm_out,
                &mut self.lm_head,
                rows,
                d_model,
                vocab,
                targets_host,
                0.0,
                grad_scale,
                true,
                Some(MetricSlot::CeLoss),
                Some(MetricSlot::ValidTokens),
            )?
        } else {
            let sliced_n = batch_size * t_tgt;
            let norm_sliced = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), sliced_n * d_model)?;
            let row_bytes = t_tgt * d_model * 2;
            for bi in 0..batch_size {
                let src_p = bf16_ptr_offset(norm_out.ptr(), bi * m_steps * d_model)?;
                let dst_p = bf16_ptr_offset(norm_sliced.ptr(), bi * t_tgt * d_model)?;
                // SAFETY: Non-overlapping `[bi, 0..t_tgt]` slice copy.
                unsafe { gpu.stream.memcpy_d2d_async(dst_p, src_p, row_bytes)? };
            }
            let (vc, d_sliced) = chunked_lm_head_ce_bwd(
                gpu,
                &norm_sliced,
                &mut self.lm_head,
                sliced_n,
                d_model,
                vocab,
                targets_host,
                0.0,
                grad_scale,
                true,
                Some(MetricSlot::CeLoss),
                Some(MetricSlot::ValidTokens),
            )?;
            let d_full = DeviceBuf::<u16>::alloc_zeroed(Rc::clone(&gpu.stream), rows * d_model)?;
            for bi in 0..batch_size {
                let src_p = bf16_ptr_offset(d_sliced.ptr(), bi * t_tgt * d_model)?;
                let dst_p = bf16_ptr_offset(d_full.ptr(), bi * m_steps * d_model)?;
                // SAFETY: Scatter gradient back to `[bi, 0..t_tgt]`, leaving `[t_tgt..m_steps]` zero.
                unsafe { gpu.stream.memcpy_d2d_async(dst_p, src_p, row_bytes)? };
            }
            (vc, d_full)
        };
        let m_host = gpu.metrics.read_host()?;
        let ce_loss = m_host[MetricSlot::CeLoss as usize];
        stages.push(("loss".to_string(), vec![ce_loss]));

        if valid_tokens == 0 {
            return Ok((stages, 0));
        }

        let mut d_x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), rows * d_model)?;
        let nf_g = self.norm_f_weight.grad_ptr()?;
        // SAFETY: Final RMSNorm backward.
        unsafe {
            gpu.launch_rmsnorm_bwd(
                d_norm_out.ptr(),
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                inv_rms.ptr(),
                None,
                rows,
                d_model,
                d_x.ptr(),
                nf_g,
            )?;
        }

        for layer_idx in (0..self.blocks.len()).rev() {
            d_x = self.blocks[layer_idx].backward_prefill(
                gpu,
                &d_x,
                &caches[layer_idx],
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                true,
                None,
                &self.rope,
                &zero_pos_offsets,
                None,
                None,
                0,
                true,
                &self.zero_norm_dw,
                None,
            )?;
        }
        Ok((stages, valid_tokens))
    }
}

// ---------------------------------------------------------------------------
// GPU-resident CrossDecoderBlock & DualTalker
// ---------------------------------------------------------------------------

pub struct CudaCrossDecoderBlock {
    pub self_attn_norm: CudaParam,
    pub self_q_proj: CudaParam,
    pub self_k_proj: CudaParam,
    pub self_v_proj: CudaParam,
    pub self_o_proj: CudaParam,
    pub cross_attn_norm: CudaParam,
    pub cross_q_proj: CudaParam,
    pub cross_k_proj: CudaParam,
    pub cross_v_proj: CudaParam,
    pub cross_o_proj: CudaParam,
    pub mlp_norm: CudaParam,
    pub gate_proj: CudaParam,
    pub up_proj: CudaParam,
    pub down_proj: CudaParam,
}

struct CudaCrossDecoderCache {
    x_in: DeviceBuf<u16>,
    self_norm_out: DeviceBuf<u16>,
    self_inv_rms: DeviceBuf<f32>,
    self_q_rot: DeviceBuf<u16>,
    self_k_rot: DeviceBuf<u16>,
    self_v_bhsd: DeviceBuf<u16>,
    self_attn_bhsd: DeviceBuf<u16>,
    self_lse: DeviceBuf<f32>,
    self_attn_bshd: DeviceBuf<u16>,
    x_after_self: DeviceBuf<u16>,
    cross_norm_out: DeviceBuf<u16>,
    cross_inv_rms: DeviceBuf<f32>,
    cross_q_bhsd: DeviceBuf<u16>,
    cross_k_bhsd: DeviceBuf<u16>,
    cross_v_bhsd: DeviceBuf<u16>,
    cross_attn_bhsd: DeviceBuf<u16>,
    cross_lse: DeviceBuf<f32>,
    cross_attn_bshd: DeviceBuf<u16>,
    x_after_cross: DeviceBuf<u16>,
    mlp_norm_out: DeviceBuf<u16>,
    mlp_inv_rms: DeviceBuf<f32>,
    gate: DeviceBuf<u16>,
    up: DeviceBuf<u16>,
    swiglu_out: DeviceBuf<u16>,
}

impl CudaCrossDecoderBlock {
    fn from_cpu(gpu: &CudaBackend, blk: &CrossDecoderBlock) -> Result<Self> {
        Ok(Self {
            self_attn_norm: CudaParam::from_param(gpu, &blk.self_attn_norm, false, true)?,
            self_q_proj: CudaParam::from_param(gpu, &blk.self_q_proj, true, true)?,
            self_k_proj: CudaParam::from_param(gpu, &blk.self_k_proj, true, true)?,
            self_v_proj: CudaParam::from_param(gpu, &blk.self_v_proj, true, true)?,
            self_o_proj: CudaParam::from_param(gpu, &blk.self_o_proj, true, true)?,
            cross_attn_norm: CudaParam::from_param(gpu, &blk.cross_attn_norm, false, true)?,
            cross_q_proj: CudaParam::from_param(gpu, &blk.cross_q_proj, true, true)?,
            cross_k_proj: CudaParam::from_param(gpu, &blk.cross_k_proj, true, true)?,
            cross_v_proj: CudaParam::from_param(gpu, &blk.cross_v_proj, true, true)?,
            cross_o_proj: CudaParam::from_param(gpu, &blk.cross_o_proj, true, true)?,
            mlp_norm: CudaParam::from_param(gpu, &blk.mlp_norm, false, true)?,
            gate_proj: CudaParam::from_param(gpu, &blk.gate_proj, true, true)?,
            up_proj: CudaParam::from_param(gpu, &blk.up_proj, true, true)?,
            down_proj: CudaParam::from_param(gpu, &blk.down_proj, true, true)?,
        })
    }

    fn sync_to_cpu(&self, dst: &mut CrossDecoderBlock) -> Result<()> {
        self.self_attn_norm
            .download_to_param(&mut dst.self_attn_norm)?;
        self.self_q_proj.download_to_param(&mut dst.self_q_proj)?;
        self.self_k_proj.download_to_param(&mut dst.self_k_proj)?;
        self.self_v_proj.download_to_param(&mut dst.self_v_proj)?;
        self.self_o_proj.download_to_param(&mut dst.self_o_proj)?;
        self.cross_attn_norm
            .download_to_param(&mut dst.cross_attn_norm)?;
        self.cross_q_proj.download_to_param(&mut dst.cross_q_proj)?;
        self.cross_k_proj.download_to_param(&mut dst.cross_k_proj)?;
        self.cross_v_proj.download_to_param(&mut dst.cross_v_proj)?;
        self.cross_o_proj.download_to_param(&mut dst.cross_o_proj)?;
        self.mlp_norm.download_to_param(&mut dst.mlp_norm)?;
        self.gate_proj.download_to_param(&mut dst.gate_proj)?;
        self.up_proj.download_to_param(&mut dst.up_proj)?;
        self.down_proj.download_to_param(&mut dst.down_proj)
    }

    fn params(&self) -> [&CudaParam; 14] {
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

    fn params_mut(&mut self) -> [&mut CudaParam; 14] {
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
    fn forward(
        &self,
        gpu: &mut CudaBackend,
        x_in: &DeviceBuf<u16>,
        h_lat: &DeviceBuf<u16>,
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        d_ff: usize,
        eps: f32,
        dec_rope: &CudaRopeTables,
        zero_pos_offsets: &DeviceBuf<i32>,
    ) -> Result<(DeviceBuf<u16>, CudaCrossDecoderCache)> {
        let d_model = h * hd;
        let q_rows = b * t_q;
        let kv_rows = b * m_kv;
        let qn = q_rows * d_model;
        let kvn = kv_rows * d_model;
        let q_ff_n = q_rows * d_ff;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        let x_in_saved = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let self_norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let self_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), q_rows)?;
        // SAFETY: Save input and apply self-attention RMSNorm.
        unsafe {
            gpu.stream
                .memcpy_d2d_async(x_in_saved.ptr(), x_in.ptr(), qn * 2)?;
            gpu.launch_rmsnorm_fwd(
                x_in.ptr(),
                self.self_attn_norm.f32_master.ptr(),
                q_rows,
                d_model,
                eps,
                self_norm_out.ptr(),
                self_inv_rms.ptr(),
            )?;
        }

        // 1. Causal self-attention
        let sq = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let sk = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let sv = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        linear_fwd_bf16(
            gpu,
            self_norm_out.ptr(),
            &self.self_q_proj,
            q_rows,
            sq.ptr(),
        )?;
        linear_fwd_bf16(
            gpu,
            self_norm_out.ptr(),
            &self.self_k_proj,
            q_rows,
            sk.ptr(),
        )?;
        linear_fwd_bf16(
            gpu,
            self_norm_out.ptr(),
            &self.self_v_proj,
            q_rows,
            sv.ptr(),
        )?;

        let self_q_rot = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let self_k_rot = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let self_v_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let self_attn_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let self_lse = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), b * h * t_q)?;
        let self_attn_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        // SAFETY: Causal self-attention with RoPE.
        unsafe {
            gpu.launch_bshd_to_bhsd_bf16(sq.ptr(), b, t_q, h, hd, self_q_rot.ptr())?;
            gpu.launch_bshd_to_bhsd_bf16(sk.ptr(), b, t_q, h, hd, self_k_rot.ptr())?;
            gpu.launch_bshd_to_bhsd_bf16(sv.ptr(), b, t_q, h, hd, self_v_bhsd.ptr())?;
            gpu.launch_rope_inplace(
                self_q_rot.ptr(),
                dec_rope.cos.ptr(),
                dec_rope.sin.ptr(),
                zero_pos_offsets.ptr(),
                b,
                t_q,
                h,
                hd,
                dec_rope.max_len,
                false,
            )?;
            gpu.launch_rope_inplace(
                self_k_rot.ptr(),
                dec_rope.cos.ptr(),
                dec_rope.sin.ptr(),
                zero_pos_offsets.ptr(),
                b,
                t_q,
                h,
                hd,
                dec_rope.max_len,
                false,
            )?;
            gpu.launch_flash_attn_prefill_fwd(
                self_q_rot.ptr(),
                self_k_rot.ptr(),
                self_v_bhsd.ptr(),
                b,
                t_q,
                h,
                hd,
                true,
                None,
                0,
                None,
                None,
                attn_scale,
                self_attn_bhsd.ptr(),
                self_lse.ptr(),
            )?;
            gpu.launch_bhsd_to_bshd_bf16(
                self_attn_bhsd.ptr(),
                b,
                h,
                t_q,
                hd,
                self_attn_bshd.ptr(),
            )?;
        }

        let self_o = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        linear_fwd_bf16(
            gpu,
            self_attn_bshd.ptr(),
            &self.self_o_proj,
            q_rows,
            self_o.ptr(),
        )?;
        let x_after_self = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let cross_norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let cross_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), q_rows)?;
        // SAFETY: Residual add and cross-attention RMSNorm.
        unsafe {
            gpu.launch_add_bf16(x_in.ptr(), self_o.ptr(), qn, x_after_self.ptr())?;
            gpu.launch_rmsnorm_fwd(
                x_after_self.ptr(),
                self.cross_attn_norm.f32_master.ptr(),
                q_rows,
                d_model,
                eps,
                cross_norm_out.ptr(),
                cross_inv_rms.ptr(),
            )?;
        }

        // 2. Non-causal cross-attention (no RoPE)
        let cq = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let ck = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let cv = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        linear_fwd_bf16(
            gpu,
            cross_norm_out.ptr(),
            &self.cross_q_proj,
            q_rows,
            cq.ptr(),
        )?;
        linear_fwd_bf16(gpu, h_lat.ptr(), &self.cross_k_proj, kv_rows, ck.ptr())?;
        linear_fwd_bf16(gpu, h_lat.ptr(), &self.cross_v_proj, kv_rows, cv.ptr())?;

        let cross_q_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let cross_k_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let cross_v_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let cross_attn_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let cross_lse = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), b * h * t_q)?;
        let cross_attn_bshd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        // SAFETY: Non-causal cross-attention over `[B, H, t_q, hd]` x `[B, H, m_kv, hd]`.
        unsafe {
            gpu.launch_bshd_to_bhsd_bf16(cq.ptr(), b, t_q, h, hd, cross_q_bhsd.ptr())?;
            gpu.launch_bshd_to_bhsd_bf16(ck.ptr(), b, m_kv, h, hd, cross_k_bhsd.ptr())?;
            gpu.launch_bshd_to_bhsd_bf16(cv.ptr(), b, m_kv, h, hd, cross_v_bhsd.ptr())?;
            gpu.launch_cross_attn_fwd(
                cross_q_bhsd.ptr(),
                cross_k_bhsd.ptr(),
                cross_v_bhsd.ptr(),
                b,
                t_q,
                m_kv,
                h,
                hd,
                attn_scale,
                cross_attn_bhsd.ptr(),
                cross_lse.ptr(),
            )?;
            gpu.launch_bhsd_to_bshd_bf16(
                cross_attn_bhsd.ptr(),
                b,
                h,
                t_q,
                hd,
                cross_attn_bshd.ptr(),
            )?;
        }

        let cross_o = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        linear_fwd_bf16(
            gpu,
            cross_attn_bshd.ptr(),
            &self.cross_o_proj,
            q_rows,
            cross_o.ptr(),
        )?;
        let x_after_cross = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let mlp_norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let mlp_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), q_rows)?;
        // SAFETY: Residual add and MLP RMSNorm.
        unsafe {
            gpu.launch_add_bf16(x_after_self.ptr(), cross_o.ptr(), qn, x_after_cross.ptr())?;
            gpu.launch_rmsnorm_fwd(
                x_after_cross.ptr(),
                self.mlp_norm.f32_master.ptr(),
                q_rows,
                d_model,
                eps,
                mlp_norm_out.ptr(),
                mlp_inv_rms.ptr(),
            )?;
        }

        // 3. SwiGLU MLP
        let gate = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), q_ff_n)?;
        let up = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), q_ff_n)?;
        let swiglu_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), q_ff_n)?;
        let mlp_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        linear_fwd_bf16(gpu, mlp_norm_out.ptr(), &self.gate_proj, q_rows, gate.ptr())?;
        linear_fwd_bf16(gpu, mlp_norm_out.ptr(), &self.up_proj, q_rows, up.ptr())?;
        // SAFETY: SwiGLU forward over `q_ff_n` elements.
        unsafe {
            gpu.launch_swiglu_fwd(gate.ptr(), up.ptr(), q_ff_n, swiglu_out.ptr())?;
        }
        linear_fwd_bf16(
            gpu,
            swiglu_out.ptr(),
            &self.down_proj,
            q_rows,
            mlp_out.ptr(),
        )?;

        let x_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        // SAFETY: Final residual add.
        unsafe {
            gpu.launch_add_bf16(x_after_cross.ptr(), mlp_out.ptr(), qn, x_out.ptr())?;
        }

        Ok((
            x_out,
            CudaCrossDecoderCache {
                x_in: x_in_saved,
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
    fn backward(
        &mut self,
        gpu: &mut CudaBackend,
        d_x_out: &DeviceBuf<u16>,
        h_lat: &DeviceBuf<u16>,
        cache: &CudaCrossDecoderCache,
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        d_ff: usize,
        dec_rope: &CudaRopeTables,
        zero_pos_offsets: &DeviceBuf<i32>,
        d_h_lat_accum_f32: &DeviceBuf<f32>,
    ) -> Result<DeviceBuf<u16>> {
        let d_model = h * hd;
        let q_rows = b * t_q;
        let kv_rows = b * m_kv;
        let qn = q_rows * d_model;
        let kvn = kv_rows * d_model;
        let q_ff_n = q_rows * d_ff;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        // 3. MLP backward
        let d_swiglu = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), q_ff_n)?;
        linear_bwd_bf16(
            gpu,
            d_x_out.ptr(),
            cache.swiglu_out.ptr(),
            &mut self.down_proj,
            q_rows,
            d_swiglu.ptr(),
            true,
        )?;
        let d_gate = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), q_ff_n)?;
        let d_up = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), q_ff_n)?;
        // SAFETY: SwiGLU backward.
        unsafe {
            gpu.launch_swiglu_bwd(
                d_swiglu.ptr(),
                cache.gate.ptr(),
                cache.up.ptr(),
                q_ff_n,
                d_gate.ptr(),
                d_up.ptr(),
            )?;
        }
        let d_mg = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_mu = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        linear_bwd_bf16(
            gpu,
            d_gate.ptr(),
            cache.mlp_norm_out.ptr(),
            &mut self.gate_proj,
            q_rows,
            d_mg.ptr(),
            true,
        )?;
        linear_bwd_bf16(
            gpu,
            d_up.ptr(),
            cache.mlp_norm_out.ptr(),
            &mut self.up_proj,
            q_rows,
            d_mu.ptr(),
            true,
        )?;
        let d_x_after_cross = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let mlp_norm_g = self.mlp_norm.grad_ptr()?;
        // SAFETY: Sum gate/up grads and fused residual add with `d_x_out`.
        unsafe {
            gpu.launch_add_bf16(d_mg.ptr(), d_mu.ptr(), qn, d_mg.ptr())?;
            gpu.launch_rmsnorm_bwd(
                d_mg.ptr(),
                cache.x_after_cross.ptr(),
                self.mlp_norm.f32_master.ptr(),
                cache.mlp_inv_rms.ptr(),
                Some(d_x_out.ptr()),
                q_rows,
                d_model,
                d_x_after_cross.ptr(),
                mlp_norm_g,
            )?;
        }

        // 2. Cross-attention backward
        let d_co = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        linear_bwd_bf16(
            gpu,
            d_x_after_cross.ptr(),
            cache.cross_attn_bshd.ptr(),
            &mut self.cross_o_proj,
            q_rows,
            d_co.ptr(),
            true,
        )?;
        let d_co_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_cq_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_ck_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), kvn)?;
        let d_cv_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), kvn)?;
        let d_ck_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let d_cv_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let d_cq = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_ck = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let d_cv = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        // SAFETY: Non-causal cross-attention backward; `d_ck_f32`/`d_cv_f32` zeroed before `atomicAdd`.
        unsafe {
            gpu.launch_bshd_to_bhsd_bf16(d_co.ptr(), b, t_q, h, hd, d_co_bhsd.ptr())?;
            gpu.launch_cross_attn_bwd(
                d_co_bhsd.ptr(),
                cache.cross_q_bhsd.ptr(),
                cache.cross_k_bhsd.ptr(),
                cache.cross_v_bhsd.ptr(),
                cache.cross_attn_bhsd.ptr(),
                cache.cross_lse.ptr(),
                b,
                t_q,
                m_kv,
                h,
                hd,
                attn_scale,
                d_cq_bhsd.ptr(),
                d_ck_f32.ptr(),
                d_cv_f32.ptr(),
            )?;
            gpu.launch_f32_to_bf16(d_ck_f32.ptr(), kvn, d_ck_bf16.ptr())?;
            gpu.launch_f32_to_bf16(d_cv_f32.ptr(), kvn, d_cv_bf16.ptr())?;
            gpu.launch_bhsd_to_bshd_bf16(d_cq_bhsd.ptr(), b, h, t_q, hd, d_cq.ptr())?;
            gpu.launch_bhsd_to_bshd_bf16(d_ck_bf16.ptr(), b, h, m_kv, hd, d_ck.ptr())?;
            gpu.launch_bhsd_to_bshd_bf16(d_cv_bf16.ptr(), b, h, m_kv, hd, d_cv.ptr())?;
        }

        let d_cross_norm = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_hlat_k = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let d_hlat_v = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let d_hlat_tmp_f32 = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), kvn)?;
        linear_bwd_bf16(
            gpu,
            d_cq.ptr(),
            cache.cross_norm_out.ptr(),
            &mut self.cross_q_proj,
            q_rows,
            d_cross_norm.ptr(),
            true,
        )?;
        linear_bwd_bf16(
            gpu,
            d_ck.ptr(),
            h_lat.ptr(),
            &mut self.cross_k_proj,
            kv_rows,
            d_hlat_k.ptr(),
            true,
        )?;
        linear_bwd_bf16(
            gpu,
            d_cv.ptr(),
            h_lat.ptr(),
            &mut self.cross_v_proj,
            kv_rows,
            d_hlat_v.ptr(),
            true,
        )?;
        let d_x_after_self = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let cross_norm_g = self.cross_attn_norm.grad_ptr()?;
        // SAFETY: Accumulate `d_h_lat_accum_f32` in FP32 across decoder layers; residual add on `x`.
        unsafe {
            gpu.launch_add_bf16(d_hlat_k.ptr(), d_hlat_v.ptr(), kvn, d_hlat_k.ptr())?;
            gpu.launch_bf16_to_f32(d_hlat_k.ptr(), kvn, d_hlat_tmp_f32.ptr())?;
            gpu.launch_add_scaled_f32(d_h_lat_accum_f32.ptr(), d_hlat_tmp_f32.ptr(), 1.0, kvn)?;
            gpu.launch_rmsnorm_bwd(
                d_cross_norm.ptr(),
                cache.x_after_self.ptr(),
                self.cross_attn_norm.f32_master.ptr(),
                cache.cross_inv_rms.ptr(),
                Some(d_x_after_cross.ptr()),
                q_rows,
                d_model,
                d_x_after_self.ptr(),
                cross_norm_g,
            )?;
        }

        // 1. Causal self-attention backward
        let d_so = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        linear_bwd_bf16(
            gpu,
            d_x_after_self.ptr(),
            cache.self_attn_bshd.ptr(),
            &mut self.self_o_proj,
            q_rows,
            d_so.ptr(),
            true,
        )?;
        let d_so_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_sq_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_sk_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), qn)?;
        let d_sv_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), qn)?;
        let d_sk_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_sv_bhsd = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_sq = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_sk = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_sv = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        // SAFETY: Causal self-attention backward + inverse RoPE.
        unsafe {
            gpu.launch_bshd_to_bhsd_bf16(d_so.ptr(), b, t_q, h, hd, d_so_bhsd.ptr())?;
            gpu.launch_flash_attn_prefill_bwd(
                d_so_bhsd.ptr(),
                cache.self_q_rot.ptr(),
                cache.self_k_rot.ptr(),
                cache.self_v_bhsd.ptr(),
                cache.self_attn_bhsd.ptr(),
                cache.self_lse.ptr(),
                b,
                t_q,
                h,
                hd,
                true,
                None,
                t_q,
                attn_scale,
                d_sq_bhsd.ptr(),
                d_sk_f32.ptr(),
                d_sv_f32.ptr(),
            )?;
            gpu.launch_f32_to_bf16(d_sk_f32.ptr(), qn, d_sk_bhsd.ptr())?;
            gpu.launch_f32_to_bf16(d_sv_f32.ptr(), qn, d_sv_bhsd.ptr())?;
            gpu.launch_rope_inplace(
                d_sq_bhsd.ptr(),
                dec_rope.cos.ptr(),
                dec_rope.sin.ptr(),
                zero_pos_offsets.ptr(),
                b,
                t_q,
                h,
                hd,
                dec_rope.max_len,
                true,
            )?;
            gpu.launch_rope_inplace(
                d_sk_bhsd.ptr(),
                dec_rope.cos.ptr(),
                dec_rope.sin.ptr(),
                zero_pos_offsets.ptr(),
                b,
                t_q,
                h,
                hd,
                dec_rope.max_len,
                true,
            )?;
            gpu.launch_bhsd_to_bshd_bf16(d_sq_bhsd.ptr(), b, h, t_q, hd, d_sq.ptr())?;
            gpu.launch_bhsd_to_bshd_bf16(d_sk_bhsd.ptr(), b, h, t_q, hd, d_sk.ptr())?;
            gpu.launch_bhsd_to_bshd_bf16(d_sv_bhsd.ptr(), b, h, t_q, hd, d_sv.ptr())?;
        }

        let d_sn_q = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_sn_k = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let d_sn_v = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        linear_bwd_bf16(
            gpu,
            d_sq.ptr(),
            cache.self_norm_out.ptr(),
            &mut self.self_q_proj,
            q_rows,
            d_sn_q.ptr(),
            true,
        )?;
        linear_bwd_bf16(
            gpu,
            d_sk.ptr(),
            cache.self_norm_out.ptr(),
            &mut self.self_k_proj,
            q_rows,
            d_sn_k.ptr(),
            true,
        )?;
        linear_bwd_bf16(
            gpu,
            d_sv.ptr(),
            cache.self_norm_out.ptr(),
            &mut self.self_v_proj,
            q_rows,
            d_sn_v.ptr(),
            true,
        )?;

        let d_x_in = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let self_norm_g = self.self_attn_norm.grad_ptr()?;
        // SAFETY: Sum Q/K/V norm grads and fused residual add with `d_x_after_self`.
        unsafe {
            gpu.launch_add_bf16(d_sn_q.ptr(), d_sn_k.ptr(), qn, d_sn_q.ptr())?;
            gpu.launch_add_bf16(d_sn_q.ptr(), d_sn_v.ptr(), qn, d_sn_q.ptr())?;
            gpu.launch_rmsnorm_bwd(
                d_sn_q.ptr(),
                cache.x_in.ptr(),
                self.self_attn_norm.f32_master.ptr(),
                cache.self_inv_rms.ptr(),
                Some(d_x_after_self.ptr()),
                q_rows,
                d_model,
                d_x_in.ptr(),
                self_norm_g,
            )?;
        }
        Ok(d_x_in)
    }
}

pub struct CudaDualTalker {
    pub cfg: ModelConfig,
    pub tok_emb: CudaParam,
    pub enc_blocks: Vec<CudaTransformerBlock>,
    pub enc_norm_weight: CudaParam,
    pub decoder_blocks: Vec<CudaCrossDecoderBlock>,
    pub norm_f_weight: CudaParam,
    pub lm_head: Option<CudaParam>,
    pub step_slot_emb: Option<CudaParam>,
    enc_rope: CudaRopeTables,
    dec_rope: CudaRopeTables,
    zero_norm_dw: DeviceBuf<f32>,
}

impl CudaDualTalker {
    pub fn from_cpu(gpu: &CudaBackend, cpu: &DualTalker) -> Result<Self> {
        let head_dim = cpu.cfg.d_model / cpu.cfg.n_heads;
        let tok_emb = CudaParam::from_param(gpu, &cpu.tok_emb, true, true)?;
        let mut enc_blocks = Vec::with_capacity(cpu.enc_blocks.len());
        for blk in &cpu.enc_blocks {
            enc_blocks.push(CudaTransformerBlock::from_cpu(gpu, blk, true)?);
        }
        let enc_norm_weight = CudaParam::from_param(gpu, &cpu.enc_norm_weight, false, true)?;
        let mut decoder_blocks = Vec::with_capacity(cpu.decoder_blocks.len());
        for blk in &cpu.decoder_blocks {
            decoder_blocks.push(CudaCrossDecoderBlock::from_cpu(gpu, blk)?);
        }
        let norm_f_weight = CudaParam::from_param(gpu, &cpu.norm_f_weight, false, true)?;
        let lm_head = match &cpu.lm_head {
            Some(lh) => Some(CudaParam::from_param(gpu, lh, true, true)?),
            None => None,
        };
        let step_slot_emb = match &cpu.step_slot_emb {
            Some(se) => Some(CudaParam::from_param(gpu, se, false, true)?),
            None => None,
        };
        let enc_len = cpu.cfg.ctx_len.max(cpu.cfg.latent_steps);
        let enc_rope =
            CudaRopeTables::new(&gpu.stream, enc_len, head_dim, cpu.cfg.rope_theta as f32)?;
        let dec_rope = CudaRopeTables::new(
            &gpu.stream,
            cpu.cfg.ctx_len,
            head_dim,
            cpu.cfg.rope_theta as f32,
        )?;
        let zero_norm_dw = DeviceBuf::alloc_zeroed(Rc::clone(&gpu.stream), cpu.cfg.d_model)?;
        Ok(Self {
            cfg: cpu.cfg.clone(),
            tok_emb,
            enc_blocks,
            enc_norm_weight,
            decoder_blocks,
            norm_f_weight,
            lm_head,
            step_slot_emb,
            enc_rope,
            dec_rope,
            zero_norm_dw,
        })
    }

    pub fn sync_to_cpu(&self, dst: &mut DualTalker) -> Result<()> {
        self.tok_emb.download_to_param(&mut dst.tok_emb)?;
        for (sb, db) in self.enc_blocks.iter().zip(dst.enc_blocks.iter_mut()) {
            sb.sync_to_cpu(db)?;
        }
        self.enc_norm_weight
            .download_to_param(&mut dst.enc_norm_weight)?;
        for (sb, db) in self
            .decoder_blocks
            .iter()
            .zip(dst.decoder_blocks.iter_mut())
        {
            sb.sync_to_cpu(db)?;
        }
        self.norm_f_weight
            .download_to_param(&mut dst.norm_f_weight)?;
        if let (Some(slh), Some(dlh)) = (&self.lm_head, &mut dst.lm_head) {
            slh.download_to_param(dlh)?;
        }
        if let (Some(sse), Some(dse)) = (&self.step_slot_emb, &mut dst.step_slot_emb) {
            sse.download_to_param(dse)?;
        }
        Ok(())
    }

    pub fn params(&self) -> Vec<&CudaParam> {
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

    pub fn params_mut(&mut self) -> Vec<&mut CudaParam> {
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

    pub fn zero_grad_async(&self) -> Result<()> {
        for p in self.params() {
            p.zero_grad_async()?;
        }
        self.zero_norm_dw.zero_async()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        ctx_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        latents_bf16: &DeviceBuf<u16>,
        m_steps: usize,
        targets_host: &[i32],
        prompt_mask_u8: Option<&[u8]>,
        context_dropout_p: f32,
        label_smoothing: f32,
        training: bool,
        philox_seed: u64,
        philox_step: u64,
        philox_offset: &mut u64,
        grad_scale: f32,
        d_latents_out: Option<&mut DeviceBuf<f32>>,
        with_metrics: bool,
        checkpoint_blocks: bool,
    ) -> Result<usize> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let q_rows = batch_size * seq_len;
        let kv_rows = batch_size * m_steps;
        let qn = q_rows * d_model;
        let kvn = kv_rows * d_model;

        if ctx_ids.len() != q_rows || targets_host.len() != q_rows {
            return Err(AppError::ShapeMismatch {
                name: "CudaDualTalker::forward_bwd.ctx_ids/targets".to_string(),
                expected: vec![batch_size, seq_len],
                got: vec![ctx_ids.len(), targets_host.len()],
            });
        }
        if let Some(pm) = prompt_mask_u8 {
            if pm.len() != q_rows {
                return Err(AppError::ShapeMismatch {
                    name: "CudaDualTalker::forward_bwd.prompt_mask".to_string(),
                    expected: vec![batch_size, seq_len],
                    got: vec![pm.len()],
                });
            }
        }
        if latents_bf16.len() != kvn {
            return Err(AppError::ShapeMismatch {
                name: "CudaDualTalker::forward_bwd.latents".to_string(),
                expected: vec![batch_size, m_steps, d_model],
                got: vec![latents_bf16.len()],
            });
        }
        self.enc_rope.ensure_len(&gpu.stream, m_steps)?;
        self.dec_rope.ensure_len(&gpu.stream, seq_len)?;

        let ctx_ids_dev = upload_u32_buf(&gpu.stream, ctx_ids)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let do_ctx_drop = training && context_dropout_p > 0.0;
        let drop_offset = *philox_offset;
        if do_ctx_drop {
            // `context_dropout_bf16_kernel` consumes both `offset` and `offset + 1`.
            *philox_offset = philox_offset.wrapping_add(2);
        }
        let pm_dev = if do_ctx_drop {
            match prompt_mask_u8 {
                Some(pm) => {
                    let mut buf = DeviceBuf::<u8>::alloc(Rc::clone(&gpu.stream), pm.len())?;
                    buf.upload(pm)?;
                    Some(buf)
                }
                None => None,
            }
        } else {
            None
        };
        let tgt_full_dev = if do_ctx_drop && pm_dev.is_none() {
            Some(upload_i32_buf(&gpu.stream, targets_host)?)
        } else {
            None
        };

        // 1. Token embeddings + optional deterministic context dropout
        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let emb_ptr = self.tok_emb.bf16_ptr()?;
        // SAFETY: Embedding lookup `[vocab, d_model] x [q_rows]`.
        unsafe {
            gpu.launch_embedding_fwd(emb_ptr, ctx_ids_dev.ptr(), vocab, q_rows, d_model, x.ptr())?;
            if do_ctx_drop {
                gpu.launch_context_dropout_bf16(
                    x.ptr(),
                    pm_dev.as_ref().map(DeviceBuf::ptr),
                    tgt_full_dev.as_ref().map(DeviceBuf::ptr),
                    None,
                    batch_size,
                    seq_len,
                    d_model,
                    context_dropout_p,
                    philox_seed,
                    philox_step,
                    drop_offset,
                )?;
            }
        }

        // 2. Bidirectional LatentEncoder with RoPE
        let mut h_lat = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        // SAFETY: Copy input latents `[B, M, D]` BF16.
        unsafe {
            gpu.stream
                .memcpy_d2d_async(h_lat.ptr(), latents_bf16.ptr(), kvn * 2)?;
        }
        let mut enc_caches = if checkpoint_blocks {
            None
        } else {
            Some(Vec::with_capacity(self.enc_blocks.len()))
        };
        let mut enc_inputs = if checkpoint_blocks {
            Some(Vec::with_capacity(self.enc_blocks.len()))
        } else {
            None
        };
        let mut dummy_off = 0u64;
        for blk in &self.enc_blocks {
            if let Some(ref mut ins) = enc_inputs {
                let copy = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
                // SAFETY: Save encoder block input BF16 boundary for checkpointed recompute.
                unsafe {
                    gpu.stream
                        .memcpy_d2d_async(copy.ptr(), h_lat.ptr(), kvn * 2)?;
                }
                ins.push(copy);
            }
            let (next, bc) = blk.forward_prefill(
                gpu,
                &h_lat,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                false,
                None,
                &self.enc_rope,
                &zero_pos_offsets,
                0,
                None,
                None,
                None,
                false,
                0,
                0,
                &mut dummy_off,
            )?;
            h_lat = next;
            if let Some(ref mut caches) = enc_caches {
                caches.push(bc);
            }
        }
        let h_lat_norm = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let enc_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), kv_rows)?;
        // SAFETY: LatentEncoder final RMSNorm.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                h_lat.ptr(),
                self.enc_norm_weight.f32_master.ptr(),
                kv_rows,
                d_model,
                eps,
                h_lat_norm.ptr(),
                enc_inv_rms.ptr(),
            )?;
        }

        // 3. Causal Cross-Attention Decoder
        let mut dec_caches = if checkpoint_blocks {
            None
        } else {
            Some(Vec::with_capacity(self.decoder_blocks.len()))
        };
        let mut dec_inputs = if checkpoint_blocks {
            Some(Vec::with_capacity(self.decoder_blocks.len()))
        } else {
            None
        };
        for blk in &self.decoder_blocks {
            if let Some(ref mut ins) = dec_inputs {
                let copy = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
                // SAFETY: Save decoder block input BF16 boundary for checkpointed recompute.
                unsafe {
                    gpu.stream.memcpy_d2d_async(copy.ptr(), x.ptr(), qn * 2)?;
                }
                ins.push(copy);
            }
            let (next, bc) = blk.forward(
                gpu,
                &x,
                &h_lat_norm,
                batch_size,
                seq_len,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                &self.dec_rope,
                &zero_pos_offsets,
            )?;
            x = next;
            if let Some(ref mut caches) = dec_caches {
                caches.push(bc);
            }
        }

        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let norm_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), q_rows)?;
        // SAFETY: Final decoder RMSNorm.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                q_rows,
                d_model,
                eps,
                norm_out.ptr(),
                norm_inv_rms.ptr(),
            )?;
        }

        let effective_ls = if training { label_smoothing } else { 0.0 };
        let head_w = self.lm_head.as_mut().unwrap_or(&mut self.tok_emb);
        let (valid_tokens, d_norm_out) = chunked_lm_head_ce_bwd(
            gpu,
            &norm_out,
            head_w,
            q_rows,
            d_model,
            vocab,
            targets_host,
            effective_ls,
            grad_scale,
            with_metrics,
            Some(MetricSlot::CeLoss),
            Some(MetricSlot::ValidTokens),
        )?;

        if valid_tokens == 0 {
            if let Some(dl) = d_latents_out {
                dl.zero_async()?;
            }
            return Ok(0);
        }

        // 4. Backward pass
        let mut d_x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let nf_g = self.norm_f_weight.grad_ptr()?;
        // SAFETY: Final decoder RMSNorm backward.
        unsafe {
            gpu.launch_rmsnorm_bwd(
                d_norm_out.ptr(),
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                norm_inv_rms.ptr(),
                None,
                q_rows,
                d_model,
                d_x.ptr(),
                nf_g,
            )?;
        }

        let d_h_lat_norm_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), kvn)?;
        for layer_idx in (0..self.decoder_blocks.len()).rev() {
            d_x = if let Some(ref caches) = dec_caches {
                self.decoder_blocks[layer_idx].backward(
                    gpu,
                    &d_x,
                    &h_lat_norm,
                    &caches[layer_idx],
                    batch_size,
                    seq_len,
                    m_steps,
                    h,
                    hd,
                    self.cfg.d_ff,
                    &self.dec_rope,
                    &zero_pos_offsets,
                    &d_h_lat_norm_f32,
                )?
            } else {
                let dec_in = &dec_inputs.as_ref().ok_or_else(|| {
                    AppError::InvalidInput("missing decoder checkpoint inputs".to_string())
                })?[layer_idx];
                let (_next, bc) = self.decoder_blocks[layer_idx].forward(
                    gpu,
                    dec_in,
                    &h_lat_norm,
                    batch_size,
                    seq_len,
                    m_steps,
                    h,
                    hd,
                    self.cfg.d_ff,
                    eps,
                    &self.dec_rope,
                    &zero_pos_offsets,
                )?;
                self.decoder_blocks[layer_idx].backward(
                    gpu,
                    &d_x,
                    &h_lat_norm,
                    &bc,
                    batch_size,
                    seq_len,
                    m_steps,
                    h,
                    hd,
                    self.cfg.d_ff,
                    &self.dec_rope,
                    &zero_pos_offsets,
                    &d_h_lat_norm_f32,
                )?
            };
        }
        drop(dec_caches);
        drop(dec_inputs);

        // Embedding backward (replay exact Philox context dropout mask on `d_x`!)
        let emb_g_ptr = self.tok_emb.grad_ptr()?;
        // SAFETY: Re-apply exact forward dropout mask before `embedding_bwd` into tied/untied `tok_emb`.
        unsafe {
            if do_ctx_drop {
                gpu.launch_context_dropout_bf16(
                    d_x.ptr(),
                    pm_dev.as_ref().map(DeviceBuf::ptr),
                    tgt_full_dev.as_ref().map(DeviceBuf::ptr),
                    None,
                    batch_size,
                    seq_len,
                    d_model,
                    context_dropout_p,
                    philox_seed,
                    philox_step,
                    drop_offset,
                )?;
            }
            gpu.launch_embedding_bwd(
                d_x.ptr(),
                ctx_ids_dev.ptr(),
                vocab,
                q_rows,
                d_model,
                emb_g_ptr,
            )?;
        }

        // LatentEncoder backward
        let d_h_lat_norm_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let mut d_h_lat = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let enc_nf_g = self.enc_norm_weight.grad_ptr()?;
        // SAFETY: Cast accumulated FP32 `d_h_lat_norm` to BF16 and backprop encoder final RMSNorm.
        unsafe {
            gpu.launch_f32_to_bf16(d_h_lat_norm_f32.ptr(), kvn, d_h_lat_norm_bf16.ptr())?;
            gpu.launch_rmsnorm_bwd(
                d_h_lat_norm_bf16.ptr(),
                h_lat.ptr(),
                self.enc_norm_weight.f32_master.ptr(),
                enc_inv_rms.ptr(),
                None,
                kv_rows,
                d_model,
                d_h_lat.ptr(),
                enc_nf_g,
            )?;
        }

        for layer_idx in (0..self.enc_blocks.len()).rev() {
            d_h_lat = if let Some(ref caches) = enc_caches {
                self.enc_blocks[layer_idx].backward_prefill(
                    gpu,
                    &d_h_lat,
                    &caches[layer_idx],
                    batch_size,
                    m_steps,
                    h,
                    hd,
                    self.cfg.d_ff,
                    false,
                    None,
                    &self.enc_rope,
                    &zero_pos_offsets,
                    None,
                    None,
                    0,
                    true,
                    &self.zero_norm_dw,
                    None,
                )?
            } else {
                let enc_in = &enc_inputs.as_ref().ok_or_else(|| {
                    AppError::InvalidInput("missing encoder checkpoint inputs".to_string())
                })?[layer_idx];
                let (_next, bc) = self.enc_blocks[layer_idx].forward_prefill(
                    gpu,
                    enc_in,
                    batch_size,
                    m_steps,
                    h,
                    hd,
                    self.cfg.d_ff,
                    eps,
                    false,
                    None,
                    &self.enc_rope,
                    &zero_pos_offsets,
                    0,
                    None,
                    None,
                    None,
                    false,
                    0,
                    0,
                    &mut dummy_off,
                )?;
                self.enc_blocks[layer_idx].backward_prefill(
                    gpu,
                    &d_h_lat,
                    &bc,
                    batch_size,
                    m_steps,
                    h,
                    hd,
                    self.cfg.d_ff,
                    false,
                    None,
                    &self.enc_rope,
                    &zero_pos_offsets,
                    None,
                    None,
                    0,
                    true,
                    &self.zero_norm_dw,
                    None,
                )?
            };
        }

        if let Some(dl) = d_latents_out {
            // SAFETY: Convert BF16 `d_h_lat` into FP32 `d_latents_out`.
            unsafe { gpu.launch_bf16_to_f32(d_h_lat.ptr(), kvn, dl.ptr())? };
        }
        Ok(valid_tokens)
    }

    /// Dedicated parity trace forward+backward pass with `context_dropout_p = 0.0`.
    /// Returns `(stages, valid_tokens)` with `enc_out`, `dec_blocks.{i}.post_attn`,
    /// `dec_blocks.{i}.post_cross_attn`, `dec_blocks.{i}.post_mlp`, `logits`, `loss`.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_forward_bwd(
        &mut self,
        gpu: &mut CudaBackend,
        ctx_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        latents_bf16: &DeviceBuf<u16>,
        m_steps: usize,
        targets_host: &[i32],
        label_smoothing: f32,
        training: bool,
        grad_scale: f32,
    ) -> Result<(super::NamedTraceStages, usize)> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let q_rows = batch_size * seq_len;
        let kv_rows = batch_size * m_steps;
        let qn = q_rows * d_model;
        let kvn = kv_rows * d_model;
        let mut stages: Vec<(String, Vec<f32>)> =
            Vec::with_capacity(3 + self.decoder_blocks.len() * 3);

        gpu.metrics.zero_async()?;
        self.enc_rope.ensure_len(&gpu.stream, m_steps)?;
        self.dec_rope.ensure_len(&gpu.stream, seq_len)?;

        let ctx_ids_dev = upload_u32_buf(&gpu.stream, ctx_ids)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let emb_ptr = self.tok_emb.bf16_ptr()?;
        // SAFETY: Embedding lookup `[vocab, d_model] x [q_rows]` (`context_dropout_p = 0.0`).
        unsafe {
            gpu.launch_embedding_fwd(emb_ptr, ctx_ids_dev.ptr(), vocab, q_rows, d_model, x.ptr())?;
        }

        let mut h_lat = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        // SAFETY: Copy input latents `[B, M, D]` BF16.
        unsafe {
            gpu.stream
                .memcpy_d2d_async(h_lat.ptr(), latents_bf16.ptr(), kvn * 2)?;
        }
        let mut enc_caches = Vec::with_capacity(self.enc_blocks.len());
        let mut dummy_off = 0u64;
        for blk in &self.enc_blocks {
            let (next, bc) = blk.forward_prefill(
                gpu,
                &h_lat,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                false,
                None,
                &self.enc_rope,
                &zero_pos_offsets,
                0,
                None,
                None,
                None,
                false,
                0,
                0,
                &mut dummy_off,
            )?;
            h_lat = next;
            enc_caches.push(bc);
        }
        let h_lat_norm = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let enc_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), kv_rows)?;
        // SAFETY: LatentEncoder final RMSNorm.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                h_lat.ptr(),
                self.enc_norm_weight.f32_master.ptr(),
                kv_rows,
                d_model,
                eps,
                h_lat_norm.ptr(),
                enc_inv_rms.ptr(),
            )?;
        }
        stages.push(("enc_out".to_string(), download_bf16_to_f32(&h_lat_norm)?));

        let mut dec_caches = Vec::with_capacity(self.decoder_blocks.len());
        for (i, blk) in self.decoder_blocks.iter().enumerate() {
            let (next, bc) = blk.forward(
                gpu,
                &x,
                &h_lat_norm,
                batch_size,
                seq_len,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                &self.dec_rope,
                &zero_pos_offsets,
            )?;
            stages.push((
                format!("dec_blocks.{i}.post_attn"),
                download_bf16_to_f32(&bc.x_after_self)?,
            ));
            stages.push((
                format!("dec_blocks.{i}.post_cross_attn"),
                download_bf16_to_f32(&bc.x_after_cross)?,
            ));
            stages.push((
                format!("dec_blocks.{i}.post_mlp"),
                download_bf16_to_f32(&next)?,
            ));
            x = next;
            dec_caches.push(bc);
        }

        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let norm_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), q_rows)?;
        // SAFETY: Final decoder RMSNorm.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                q_rows,
                d_model,
                eps,
                norm_out.ptr(),
                norm_inv_rms.ptr(),
            )?;
        }

        let logits_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), q_rows * vocab)?;
        {
            let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
            linear_fwd_bf16(gpu, norm_out.ptr(), head_w, q_rows, logits_bf16.ptr())?;
        }
        stages.push(("logits".to_string(), download_bf16_to_f32(&logits_bf16)?));

        let effective_ls = if training { label_smoothing } else { 0.0 };
        let head_w = self.lm_head.as_mut().unwrap_or(&mut self.tok_emb);
        let (valid_tokens, d_norm_out) = chunked_lm_head_ce_bwd(
            gpu,
            &norm_out,
            head_w,
            q_rows,
            d_model,
            vocab,
            targets_host,
            effective_ls,
            grad_scale,
            true,
            Some(MetricSlot::CeLoss),
            Some(MetricSlot::ValidTokens),
        )?;
        let m_host = gpu.metrics.read_host()?;
        let ce_loss = m_host[MetricSlot::CeLoss as usize];
        stages.push(("loss".to_string(), vec![ce_loss]));

        if valid_tokens == 0 {
            return Ok((stages, 0));
        }

        let mut d_x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let nf_g = self.norm_f_weight.grad_ptr()?;
        // SAFETY: Final decoder RMSNorm backward.
        unsafe {
            gpu.launch_rmsnorm_bwd(
                d_norm_out.ptr(),
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                norm_inv_rms.ptr(),
                None,
                q_rows,
                d_model,
                d_x.ptr(),
                nf_g,
            )?;
        }

        let d_h_lat_norm_f32 = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&gpu.stream), kvn)?;
        for layer_idx in (0..self.decoder_blocks.len()).rev() {
            d_x = self.decoder_blocks[layer_idx].backward(
                gpu,
                &d_x,
                &h_lat_norm,
                &dec_caches[layer_idx],
                batch_size,
                seq_len,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                &self.dec_rope,
                &zero_pos_offsets,
                &d_h_lat_norm_f32,
            )?;
        }

        let emb_g_ptr = self.tok_emb.grad_ptr()?;
        // SAFETY: Embedding backward into tied/untied `tok_emb`.
        unsafe {
            gpu.launch_embedding_bwd(
                d_x.ptr(),
                ctx_ids_dev.ptr(),
                vocab,
                q_rows,
                d_model,
                emb_g_ptr,
            )?;
        }

        let d_h_lat_norm_bf16 = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let mut d_h_lat = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let enc_nf_g = self.enc_norm_weight.grad_ptr()?;
        // SAFETY: Cast accumulated FP32 `d_h_lat_norm` to BF16 and backprop encoder final RMSNorm.
        unsafe {
            gpu.launch_f32_to_bf16(d_h_lat_norm_f32.ptr(), kvn, d_h_lat_norm_bf16.ptr())?;
            gpu.launch_rmsnorm_bwd(
                d_h_lat_norm_bf16.ptr(),
                h_lat.ptr(),
                self.enc_norm_weight.f32_master.ptr(),
                enc_inv_rms.ptr(),
                None,
                kv_rows,
                d_model,
                d_h_lat.ptr(),
                enc_nf_g,
            )?;
        }

        for layer_idx in (0..self.enc_blocks.len()).rev() {
            d_h_lat = self.enc_blocks[layer_idx].backward_prefill(
                gpu,
                &d_h_lat,
                &enc_caches[layer_idx],
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                false,
                None,
                &self.enc_rope,
                &zero_pos_offsets,
                None,
                None,
                0,
                true,
                &self.zero_norm_dw,
                None,
            )?;
        }

        Ok((stages, valid_tokens))
    }

    /// Forward-only evaluation returning `(nll_sum, valid_tokens)` with zero backward compute,
    /// zero gradient writes, and zero mutation to `gpu.metrics`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_loss_only(
        &mut self,
        gpu: &mut CudaBackend,
        ctx_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        latents_bf16: &DeviceBuf<u16>,
        m_steps: usize,
        targets_host: &[i32],
    ) -> Result<(f64, usize)> {
        let d_model = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let h = self.cfg.n_heads;
        let hd = d_model / h;
        let eps = self.cfg.norm_eps as f32;
        let q_rows = batch_size * seq_len;
        let kv_rows = batch_size * m_steps;
        let qn = q_rows * d_model;
        let kvn = kv_rows * d_model;

        if ctx_ids.len() != q_rows || targets_host.len() != q_rows {
            return Err(AppError::ShapeMismatch {
                name: "CudaDualTalker::forward_loss_only.ctx_ids/targets".to_string(),
                expected: vec![batch_size, seq_len],
                got: vec![ctx_ids.len(), targets_host.len()],
            });
        }
        if latents_bf16.len() != kvn {
            return Err(AppError::ShapeMismatch {
                name: "CudaDualTalker::forward_loss_only.latents".to_string(),
                expected: vec![batch_size, m_steps, d_model],
                got: vec![latents_bf16.len()],
            });
        }
        self.enc_rope.ensure_len(&gpu.stream, m_steps)?;
        self.dec_rope.ensure_len(&gpu.stream, seq_len)?;

        let ctx_ids_dev = upload_u32_buf(&gpu.stream, ctx_ids)?;
        let zero_pos_offsets = upload_i32_buf(&gpu.stream, &vec![0i32; batch_size])?;

        let mut x = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let emb_ptr = self.tok_emb.bf16_ptr()?;
        // SAFETY: Embedding lookup `[vocab, d_model] x [q_rows]` in eval mode (no dropout).
        unsafe {
            gpu.launch_embedding_fwd(emb_ptr, ctx_ids_dev.ptr(), vocab, q_rows, d_model, x.ptr())?;
        }

        let mut h_lat = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        // SAFETY: Copy input latents `[B, M, D]` BF16.
        unsafe {
            gpu.stream
                .memcpy_d2d_async(h_lat.ptr(), latents_bf16.ptr(), kvn * 2)?;
        }
        let mut dummy_off = 0u64;
        for blk in &self.enc_blocks {
            let (next, _bc) = blk.forward_prefill(
                gpu,
                &h_lat,
                batch_size,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                false,
                None,
                &self.enc_rope,
                &zero_pos_offsets,
                0,
                None,
                None,
                None,
                false,
                0,
                0,
                &mut dummy_off,
            )?;
            h_lat = next;
        }
        let h_lat_norm = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), kvn)?;
        let enc_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), kv_rows)?;
        // SAFETY: LatentEncoder final RMSNorm.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                h_lat.ptr(),
                self.enc_norm_weight.f32_master.ptr(),
                kv_rows,
                d_model,
                eps,
                h_lat_norm.ptr(),
                enc_inv_rms.ptr(),
            )?;
        }

        for blk in &self.decoder_blocks {
            let (next, _bc) = blk.forward(
                gpu,
                &x,
                &h_lat_norm,
                batch_size,
                seq_len,
                m_steps,
                h,
                hd,
                self.cfg.d_ff,
                eps,
                &self.dec_rope,
                &zero_pos_offsets,
            )?;
            x = next;
        }

        let norm_out = DeviceBuf::<u16>::alloc(Rc::clone(&gpu.stream), qn)?;
        let norm_inv_rms = DeviceBuf::<f32>::alloc(Rc::clone(&gpu.stream), q_rows)?;
        // SAFETY: Final decoder RMSNorm.
        unsafe {
            gpu.launch_rmsnorm_fwd(
                x.ptr(),
                self.norm_f_weight.f32_master.ptr(),
                q_rows,
                d_model,
                eps,
                norm_out.ptr(),
                norm_inv_rms.ptr(),
            )?;
        }

        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        chunked_lm_head_ce_loss_only(gpu, &norm_out, head_w, q_rows, d_model, vocab, targets_host)
    }
}
