use std::collections::BTreeMap;

use half::bf16;

use crate::config::{OptimizerKind, TrainConfig};
use crate::error::{AppError, Result};
use crate::io::safetensors::{DType, TensorData};
use crate::optim::adamw::{AdamWState, ParamGroupMeta, adamw_step, clip_grad_norm};

pub const OPT_META_KIND_KEY: &str = "__meta__.optimizer_kind";
const OPT_META_STEP_KEY: &str = "__meta__.step";
const OPT_META_STEPS_KEY: &str = "__meta__.steps";

const NS_A: f32 = 3.4445;
const NS_B: f32 = -4.7750;
const NS_C: f32 = 2.0315;
const H_NORM_EPS: f64 = 1e-7;
const Y_NORM_EPS: f64 = 1e-12;
const W_NORM_FLOOR_COEF: f64 = 1e-4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamOptimKind {
    AdamW,
    AsmMuon,
    AfVocabLmo,
    AfRms1d,
}

pub fn classify_param_optimizer(name: &str, shape: &[usize]) -> ParamOptimKind {
    let is_2d_matrix = shape.len() == 2 && shape[0] >= 2 && shape[1] >= 2;
    let is_v4_adamw = name == "step_boundary_emb.weight"
        || name == "step_slot_emb.weight"
        || name.starts_with("halting_head.")
        || (name.starts_with("inv_dynamics.") && name != "inv_dynamics.fc1.weight");
    let is_excluded = name == "tok_emb.weight"
        || name == "lm_head.weight"
        || name.contains("lora_")
        || is_v4_adamw;
    if is_2d_matrix && !is_excluded {
        ParamOptimKind::AsmMuon
    } else {
        ParamOptimKind::AdamW
    }
}

pub fn classify_param_af_muon(name: &str, shape: &[usize]) -> ParamOptimKind {
    let is_vocab = name == "tok_emb.weight"
        || name == "lm_head.weight"
        || name == "step_boundary_emb.weight"
        || name == "step_slot_emb.weight";
    let is_v4_rms1d = name.starts_with("halting_head.")
        || (name.starts_with("inv_dynamics.") && name != "inv_dynamics.fc1.weight");
    if is_vocab && shape.len() == 2 && shape[0] >= 1 && shape[1] >= 1 {
        ParamOptimKind::AfVocabLmo
    } else if is_v4_rms1d {
        ParamOptimKind::AfRms1d
    } else if shape.len() == 2 && shape[0] >= 2 && shape[1] >= 2 && !name.contains("lora_") {
        ParamOptimKind::AsmMuon
    } else {
        ParamOptimKind::AfRms1d
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuonHyperparams {
    pub momentum: f32,
    pub nesterov: bool,
    pub ns_steps: usize,
    pub theta_peak: f32,
    pub af_cap: f32,
    pub af_eps: f32,
    pub af_aux_lr_scale: f32,
}

impl Default for MuonHyperparams {
    fn default() -> Self {
        let cfg = TrainConfig::default();
        Self::from_train_config(&cfg)
    }
}

impl MuonHyperparams {
    pub fn from_train_config(cfg: &TrainConfig) -> Self {
        Self {
            momentum: cfg.muon_momentum as f32,
            nesterov: cfg.muon_nesterov,
            ns_steps: cfg.muon_ns_steps,
            theta_peak: cfg.muon_theta_peak as f32,
            af_cap: cfg.af_muon_cap as f32,
            af_eps: cfg.af_muon_eps as f32,
            af_aux_lr_scale: cfg.af_muon_aux_lr_scale as f32,
        }
    }
}

/// Support-aware finite-cap Linear Minimization Oracle (AF-Muon, arXiv:2610.01395).
///
/// Solves `argmax_{||u||_2 <= sqrt(d), ||u||_inf <= cap} <h, u>` on the active support of `h`
/// using exact 28-step KKT bisection in `f64` for the interior finite-cap regime.
pub fn finite_cap_lmo_row_cpu(h: &[f32], cap: f32, eps: f32, out: &mut [f32]) {
    assert_eq!(
        h.len(),
        out.len(),
        "finite_cap_lmo_row_cpu: h.len() {} != out.len() {}",
        h.len(),
        out.len()
    );
    let d = h.len();
    if d == 0 {
        return;
    }

    let mut support = 0usize;
    let mut sum_sq = 0.0f64;
    let mut amax = 0.0f64;
    for &v in h {
        let av = (v as f64).abs();
        if av > 0.0 {
            support += 1;
            sum_sq += av * av;
            if av > amax {
                amax = av;
            }
        }
    }

    let d_f64 = d as f64;
    let rms = (sum_sq / d_f64).sqrt();
    if support == 0 || !rms.is_finite() || rms <= 1e-30 {
        out.fill(0.0);
        return;
    }

    if cap <= 1.0 {
        for (o, &v) in out.iter_mut().zip(h.iter()) {
            *o = if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            };
        }
        return;
    }

    let cap_d = cap as f64;
    let tau0 = 1.0 / rms.max(eps as f64);
    if tau0 * amax <= cap_d {
        for (o, &v) in out.iter_mut().zip(h.iter()) {
            *o = ((v as f64) * tau0) as f32;
        }
        return;
    }

    if (support as f64) * cap_d * cap_d <= d_f64 {
        for (o, &v) in out.iter_mut().zip(h.iter()) {
            *o = if v > 0.0 {
                cap
            } else if v < 0.0 {
                -cap
            } else {
                0.0
            };
        }
        return;
    }

    let eval_f = |tau: f64| -> f64 {
        let mut s = 0.0f64;
        for &v in h {
            let av = (v as f64).abs();
            if av > 0.0 {
                let c = (tau * av).min(cap_d);
                s += c * c;
            }
        }
        s
    };

    let mut lo = tau0;
    let mut hi = (tau0 * 2.0).max((cap_d / amax.max(1e-30)) * 2.0);
    for _ in 0..64 {
        if eval_f(hi) >= d_f64 {
            break;
        }
        hi *= 2.0;
    }

    for _ in 0..28 {
        let mid = 0.5 * (lo + hi);
        if eval_f(mid) < d_f64 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let tau = 0.5 * (lo + hi);
    for (o, &v) in out.iter_mut().zip(h.iter()) {
        if v == 0.0 {
            *o = 0.0;
        } else {
            let mag = (tau * (v as f64).abs()).min(cap_d) as f32;
            *o = if v > 0.0 { mag } else { -mag };
        }
    }
}

/// Quintic Newton-Schulz orthogonalization with BF16 operand rounding and FP32 accumulation.
///
/// Uses the short-side Gram matrix (`rows <= cols` -> `X @ X^T`; `rows > cols` -> `X^T @ X`)
/// to match the CUDA `cuBLASLt` precision contract.
pub fn newton_schulz_bf16_cpu(h: &[f32], rows: usize, cols: usize, ns_steps: usize) -> Vec<f32> {
    assert_eq!(
        h.len(),
        rows * cols,
        "newton_schulz_bf16_cpu: h.len() {} != {rows} * {cols}",
        h.len()
    );
    if rows == 0 || cols == 0 {
        return Vec::new();
    }

    let h_norm_sq: f64 = h.iter().map(|&v| (v as f64) * (v as f64)).sum();
    if h_norm_sq == 0.0 || !h_norm_sq.is_finite() {
        return vec![0.0f32; rows * cols];
    }

    let inv_norm = 1.0 / (h_norm_sq.sqrt() + H_NORM_EPS);
    let mut x: Vec<bf16> = h
        .iter()
        .map(|&v| bf16::from_f32(((v as f64) * inv_norm) as f32))
        .collect();

    let s = rows.min(cols);
    let mut gram_a = vec![bf16::ZERO; s * s];
    let mut gram_b = vec![bf16::ZERO; s * s];
    let mut acc_s = vec![0.0f32; s * s];
    let mut acc_x = vec![0.0f32; rows * cols];
    let mut x_next = vec![bf16::ZERO; rows * cols];

    for _ in 0..ns_steps {
        if rows <= cols {
            // A = X @ X^T  [rows, rows]
            for i in 0..rows {
                let row_i = &x[i * cols..(i + 1) * cols];
                for j in 0..rows {
                    let row_j = &x[j * cols..(j + 1) * cols];
                    let mut sum = 0.0f32;
                    for k in 0..cols {
                        sum += row_i[k].to_f32() * row_j[k].to_f32();
                    }
                    gram_a[i * rows + j] = bf16::from_f32(sum);
                }
            }
            // B = c * (A @ A) + b * A  [rows, rows]
            compute_gram_poly(&gram_a, rows, &mut acc_s, &mut gram_b);
            // X_next = B @ X + a * X  [rows, cols]
            acc_x.fill(0.0);
            for i in 0..rows {
                let out_row = &mut acc_x[i * cols..(i + 1) * cols];
                for k in 0..rows {
                    let bik = gram_b[i * rows + k].to_f32();
                    let xk = &x[k * cols..(k + 1) * cols];
                    for j in 0..cols {
                        out_row[j] += bik * xk[j].to_f32();
                    }
                }
            }
            for i in 0..(rows * cols) {
                x_next[i] = bf16::from_f32(acc_x[i] + NS_A * x[i].to_f32());
            }
        } else {
            // A = X^T @ X  [cols, cols]
            acc_s.fill(0.0);
            for r in 0..rows {
                let xr = &x[r * cols..(r + 1) * cols];
                for i in 0..cols {
                    let xi = xr[i].to_f32();
                    let out_row = &mut acc_s[i * cols..(i + 1) * cols];
                    for j in 0..cols {
                        out_row[j] += xi * xr[j].to_f32();
                    }
                }
            }
            for i in 0..(cols * cols) {
                gram_a[i] = bf16::from_f32(acc_s[i]);
            }
            // B = c * (A @ A) + b * A  [cols, cols]
            compute_gram_poly(&gram_a, cols, &mut acc_s, &mut gram_b);
            // X_next = X @ B + a * X  [rows, cols]
            acc_x.fill(0.0);
            for i in 0..rows {
                let xi = &x[i * cols..(i + 1) * cols];
                let out_row = &mut acc_x[i * cols..(i + 1) * cols];
                for k in 0..cols {
                    let xik = xi[k].to_f32();
                    let bk = &gram_b[k * cols..(k + 1) * cols];
                    for j in 0..cols {
                        out_row[j] += xik * bk[j].to_f32();
                    }
                }
            }
            for i in 0..(rows * cols) {
                x_next[i] = bf16::from_f32(acc_x[i] + NS_A * x[i].to_f32());
            }
        }
        std::mem::swap(&mut x, &mut x_next);
    }

    x.into_iter().map(bf16::to_f32).collect()
}

fn compute_gram_poly(gram_a: &[bf16], s: usize, acc_s: &mut [f32], gram_b: &mut [bf16]) {
    acc_s.fill(0.0);
    for i in 0..s {
        let out_row = &mut acc_s[i * s..(i + 1) * s];
        for k in 0..s {
            let aik = gram_a[i * s + k].to_f32();
            let ak = &gram_a[k * s..(k + 1) * s];
            for j in 0..s {
                out_row[j] += aik * ak[j].to_f32();
            }
        }
    }
    for i in 0..(s * s) {
        gram_b[i] = bf16::from_f32(NS_C * acc_s[i] + NS_B * gram_a[i].to_f32());
    }
}

fn resolve_param_kinds(
    kind: OptimizerKind,
    named_shapes: &[(&str, &[usize])],
) -> Vec<ParamOptimKind> {
    match kind {
        OptimizerKind::AdamW => vec![ParamOptimKind::AdamW; named_shapes.len()],
        OptimizerKind::AsmMuon => named_shapes
            .iter()
            .map(|&(name, shape)| classify_param_optimizer(name, shape))
            .collect(),
        OptimizerKind::AfMuon => named_shapes
            .iter()
            .map(|&(name, shape)| classify_param_af_muon(name, shape))
            .collect(),
    }
}

#[derive(Debug, Clone)]
pub struct HybridOptimizerState {
    pub step: u64,
    pub steps: Vec<u64>,
    pub kind: OptimizerKind,
    pub meta: Vec<ParamGroupMeta>,
    pub param_kinds: Vec<ParamOptimKind>,
    pub shapes: Vec<Vec<usize>>,
    pub muon_hp: MuonHyperparams,
    /// Non-empty iff `param_kinds[i] == ParamOptimKind::AdamW`.
    pub adamw_m: Vec<Vec<f32>>,
    /// Non-empty iff `param_kinds[i] == ParamOptimKind::AdamW`.
    pub adamw_v: Vec<Vec<f32>>,
    /// Non-empty iff `param_kinds[i] == ParamOptimKind::AsmMuon`.
    pub muon_m: Vec<Vec<f32>>,
    /// Non-empty iff `param_kinds[i]` is `AfVocabLmo` or `AfRms1d`.
    pub af_m: Vec<Vec<f32>>,
}

impl HybridOptimizerState {
    pub fn new(
        named_shapes: &[(&str, &[usize])],
        params: &[&[f32]],
        meta: Vec<ParamGroupMeta>,
        kind: OptimizerKind,
        muon_hp: MuonHyperparams,
    ) -> Self {
        let n = named_shapes.len();
        assert_eq!(
            params.len(),
            n,
            "HybridOptimizerState::new: params.len() {} != named_shapes.len() {n}",
            params.len()
        );
        assert_eq!(
            meta.len(),
            n,
            "HybridOptimizerState::new: meta.len() {} != named_shapes.len() {n}",
            meta.len()
        );

        let param_kinds = resolve_param_kinds(kind, named_shapes);
        let shapes: Vec<Vec<usize>> = named_shapes.iter().map(|&(_, s)| s.to_vec()).collect();
        let mut adamw_m = Vec::with_capacity(n);
        let mut adamw_v = Vec::with_capacity(n);
        let mut muon_m = Vec::with_capacity(n);
        let mut af_m = Vec::with_capacity(n);
        for (i, p) in params.iter().enumerate() {
            match param_kinds[i] {
                ParamOptimKind::AdamW => {
                    adamw_m.push(vec![0.0f32; p.len()]);
                    adamw_v.push(vec![0.0f32; p.len()]);
                    muon_m.push(Vec::new());
                    af_m.push(Vec::new());
                }
                ParamOptimKind::AsmMuon => {
                    adamw_m.push(Vec::new());
                    adamw_v.push(Vec::new());
                    muon_m.push(vec![0.0f32; p.len()]);
                    af_m.push(Vec::new());
                }
                ParamOptimKind::AfVocabLmo | ParamOptimKind::AfRms1d => {
                    adamw_m.push(Vec::new());
                    adamw_v.push(Vec::new());
                    muon_m.push(Vec::new());
                    af_m.push(vec![0.0f32; p.len()]);
                }
            }
        }

        Self {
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
        }
    }

    pub fn step_all(
        &mut self,
        params: &mut [&mut [f32]],
        grads: &mut [&mut [f32]],
        lr_mult: f32,
        base_lr: f32,
        max_grad_norm: f32,
    ) -> Result<f32> {
        let active = vec![true; params.len()];
        self.step_masked(params, grads, &active, lr_mult, base_lr, max_grad_norm)
    }

    pub fn step_masked(
        &mut self,
        params: &mut [&mut [f32]],
        grads: &mut [&mut [f32]],
        active: &[bool],
        lr_mult: f32,
        base_lr: f32,
        max_grad_norm: f32,
    ) -> Result<f32> {
        let n = params.len();
        if grads.len() != n
            || active.len() != n
            || self.meta.len() != n
            || self.steps.len() != n
            || self.param_kinds.len() != n
            || self.shapes.len() != n
        {
            return Err(AppError::InvalidInput(
                "HybridOptimizerState::step_masked: slice lengths must match".to_string(),
            ));
        }

        let mut active_indices = Vec::new();
        for (i, &is_active) in active.iter().enumerate() {
            if is_active {
                active_indices.push(i);
            }
        }
        if active_indices.is_empty() {
            return Ok(0.0);
        }

        // Global L2 gradient clipping across ALL active parameters (AdamW + AsmMuon).
        let norm = if active_indices.len() == n {
            clip_grad_norm(grads, max_grad_norm)
        } else {
            let mut g_slots: Vec<Option<&mut [f32]>> =
                grads.iter_mut().map(|s| Some(&mut **s)).collect();
            let mut active_grads: Vec<&mut [f32]> = Vec::with_capacity(active_indices.len());
            for &i in &active_indices {
                if let Some(g) = g_slots[i].take() {
                    active_grads.push(g);
                }
            }
            clip_grad_norm(&mut active_grads, max_grad_norm)
        };

        let mut p_slots: Vec<Option<&mut [f32]>> =
            params.iter_mut().map(|s| Some(&mut **s)).collect();
        let mut g_slots: Vec<Option<&[f32]>> = grads.iter().map(|s| Some(&**s)).collect();

        // Partition active indices for AdamW vs ASM-Muon vs AF-Muon auxiliary updates.
        let mut adamw_indices = Vec::new();
        let mut muon_indices = Vec::new();
        let mut af_vocab_indices = Vec::new();
        let mut af_rms1d_indices = Vec::new();
        for &i in &active_indices {
            match self.param_kinds[i] {
                ParamOptimKind::AdamW => adamw_indices.push(i),
                ParamOptimKind::AsmMuon => muon_indices.push(i),
                ParamOptimKind::AfVocabLmo => af_vocab_indices.push(i),
                ParamOptimKind::AfRms1d => af_rms1d_indices.push(i),
            }
        }

        if !adamw_indices.is_empty() {
            let mut sub_steps = Vec::with_capacity(adamw_indices.len());
            let mut sub_meta = Vec::with_capacity(adamw_indices.len());
            let mut sub_m = Vec::with_capacity(adamw_indices.len());
            let mut sub_v = Vec::with_capacity(adamw_indices.len());
            let mut sub_params: Vec<&mut [f32]> = Vec::with_capacity(adamw_indices.len());
            let mut sub_grads: Vec<&[f32]> = Vec::with_capacity(adamw_indices.len());

            for &i in &adamw_indices {
                sub_steps.push(self.steps[i]);
                sub_meta.push(self.meta[i]);
                sub_m.push(std::mem::take(&mut self.adamw_m[i]));
                sub_v.push(std::mem::take(&mut self.adamw_v[i]));
                if let Some(p) = p_slots[i].take() {
                    sub_params.push(p);
                }
                if let Some(g) = g_slots[i].take() {
                    sub_grads.push(g);
                }
            }

            let sub_max_step = sub_steps.iter().copied().max().unwrap_or(0);
            let mut sub_state = AdamWState {
                step: sub_max_step,
                steps: sub_steps,
                meta: sub_meta,
                m: sub_m,
                v: sub_v,
            };
            adamw_step(
                &mut sub_params,
                &sub_grads,
                &mut sub_state,
                lr_mult,
                base_lr,
            );

            for (&i, (st, (mb, vb))) in adamw_indices.iter().zip(
                sub_state
                    .steps
                    .into_iter()
                    .zip(sub_state.m.into_iter().zip(sub_state.v)),
            ) {
                self.steps[i] = st;
                self.adamw_m[i] = mb;
                self.adamw_v[i] = vb;
            }
        }

        let mu = self.muon_hp.momentum;
        let one_minus_mu = 1.0f32 - mu;
        let nesterov = self.muon_hp.nesterov;
        let ns_steps = self.muon_hp.ns_steps;
        let theta_peak = self.muon_hp.theta_peak as f64;
        let base_lr_f64 = base_lr as f64;
        let lr_mult_f64 = lr_mult as f64;

        for i in muon_indices {
            let p = p_slots[i].take().ok_or_else(|| {
                AppError::InvalidInput("missing param slice for ASM-Muon update".to_string())
            })?;
            let g = g_slots[i].take().ok_or_else(|| {
                AppError::InvalidInput("missing grad slice for ASM-Muon update".to_string())
            })?;
            let shape = &self.shapes[i];
            if shape.len() != 2 || shape[0] * shape[1] != p.len() || p.len() != g.len() {
                return Err(AppError::ShapeMismatch {
                    name: format!("muon_param[{i}]"),
                    expected: shape.clone(),
                    got: vec![p.len()],
                });
            }
            let (rows, cols) = (shape[0], shape[1]);
            let m_buf = &mut self.muon_m[i];
            if m_buf.len() != p.len() {
                return Err(AppError::InvalidInput(format!(
                    "muon_m[{i}] length {} != param length {}",
                    m_buf.len(),
                    p.len()
                )));
            }

            self.steps[i] += 1;

            // 1. Momentum & optional Nesterov lookahead (FP32).
            let mut h = Vec::with_capacity(p.len());
            for j in 0..p.len() {
                let mj = mu * m_buf[j] + one_minus_mu * g[j];
                m_buf[j] = mj;
                let hj = if nesterov {
                    mu * mj + one_minus_mu * g[j]
                } else {
                    mj
                };
                h.push(hj);
            }

            // 2-3. Frobenius normalize to BF16 + quintic Newton-Schulz orthogonalization.
            let y = newton_schulz_bf16_cpu(&h, rows, cols, ns_steps);

            // 4. Explicit angle-scheduled update & decoupled weight decay (FP32 master).
            let w_norm_sq: f64 = p.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let y_norm_sq: f64 = y.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let w_norm_floor = W_NORM_FLOOR_COEF * (p.len() as f64).sqrt();
            let w_norm_eff = w_norm_sq.sqrt().max(w_norm_floor);
            let y_norm = y_norm_sq.sqrt();

            let meta = self.meta[i];
            let lr_scale_clamped = (meta.lr_scale as f64).clamp(0.0, 10.0);
            let theta = theta_peak * lr_mult_f64 * lr_scale_clamped;
            let lr_eff = base_lr_f64 * lr_mult_f64 * (meta.lr_scale as f64);
            let decay_factor = 1.0 - lr_eff * (meta.weight_decay as f64);

            if y_norm <= Y_NORM_EPS || !y_norm.is_finite() {
                for pj in p.iter_mut() {
                    *pj = ((*pj as f64) * decay_factor) as f32;
                }
            } else {
                let step_scale = theta * (w_norm_eff / y_norm);
                for (pj, &yj) in p.iter_mut().zip(y.iter()) {
                    *pj = ((*pj as f64) * decay_factor - step_scale * (yj as f64)) as f32;
                }
            }
        }

        let af_cap = self.muon_hp.af_cap;
        let af_eps = self.muon_hp.af_eps;
        let af_aux_lr_scale = self.muon_hp.af_aux_lr_scale as f64;

        for i in af_vocab_indices {
            let p = p_slots[i].take().ok_or_else(|| {
                AppError::InvalidInput("missing param slice for AfVocabLmo update".to_string())
            })?;
            let g = g_slots[i].take().ok_or_else(|| {
                AppError::InvalidInput("missing grad slice for AfVocabLmo update".to_string())
            })?;
            let shape = &self.shapes[i];
            if shape.len() != 2 || shape[0] * shape[1] != p.len() || p.len() != g.len() {
                return Err(AppError::ShapeMismatch {
                    name: format!("af_vocab_param[{i}]"),
                    expected: shape.clone(),
                    got: vec![p.len()],
                });
            }
            let (rows, cols) = (shape[0], shape[1]);
            let m_buf = &mut self.af_m[i];
            if m_buf.len() != p.len() {
                return Err(AppError::InvalidInput(format!(
                    "af_m[{i}] length {} != param length {}",
                    m_buf.len(),
                    p.len()
                )));
            }

            self.steps[i] += 1;
            let meta = self.meta[i];
            let lr_eff = base_lr_f64 * lr_mult_f64 * (meta.lr_scale as f64) * af_aux_lr_scale;
            let decay_factor = 1.0 - lr_eff * (meta.weight_decay as f64);

            let mut h_row = vec![0.0f32; cols];
            let mut u_row = vec![0.0f32; cols];
            for r in 0..rows {
                let start = r * cols;
                for j in 0..cols {
                    let gj = g[start + j];
                    let mj = mu * m_buf[start + j] + one_minus_mu * gj;
                    m_buf[start + j] = mj;
                    h_row[j] = if nesterov {
                        mu * mj + one_minus_mu * gj
                    } else {
                        mj
                    };
                }
                finite_cap_lmo_row_cpu(&h_row, af_cap, af_eps, &mut u_row);
                for j in 0..cols {
                    let p_old = p[start + j] as f64;
                    p[start + j] = (p_old * decay_factor - lr_eff * (u_row[j] as f64)) as f32;
                }
            }
        }

        for i in af_rms1d_indices {
            let p = p_slots[i].take().ok_or_else(|| {
                AppError::InvalidInput("missing param slice for AfRms1d update".to_string())
            })?;
            let g = g_slots[i].take().ok_or_else(|| {
                AppError::InvalidInput("missing grad slice for AfRms1d update".to_string())
            })?;
            if p.len() != g.len() {
                return Err(AppError::ShapeMismatch {
                    name: format!("af_rms1d_param[{i}]"),
                    expected: vec![p.len()],
                    got: vec![g.len()],
                });
            }
            let m_buf = &mut self.af_m[i];
            if m_buf.len() != p.len() {
                return Err(AppError::InvalidInput(format!(
                    "af_m[{i}] length {} != param length {}",
                    m_buf.len(),
                    p.len()
                )));
            }

            self.steps[i] += 1;
            if p.is_empty() {
                continue;
            }
            let mut h = Vec::with_capacity(p.len());
            let mut sum_sq = 0.0f64;
            for j in 0..p.len() {
                let gj = g[j];
                let mj = mu * m_buf[j] + one_minus_mu * gj;
                m_buf[j] = mj;
                let hj = if nesterov {
                    mu * mj + one_minus_mu * gj
                } else {
                    mj
                };
                h.push(hj);
                sum_sq += (hj as f64) * (hj as f64);
            }
            let rms = (sum_sq / (p.len() as f64)).sqrt();
            let meta = self.meta[i];
            let lr_eff = base_lr_f64 * lr_mult_f64 * (meta.lr_scale as f64) * af_aux_lr_scale;
            let decay_factor = 1.0 - lr_eff * (meta.weight_decay as f64);
            if rms > 0.0 && rms.is_finite() {
                let inv_denom = 1.0 / rms.max(af_eps as f64);
                for (pj, &hj) in p.iter_mut().zip(h.iter()) {
                    *pj = ((*pj as f64) * decay_factor - lr_eff * (hj as f64) * inv_denom) as f32;
                }
            } else {
                for pj in p.iter_mut() {
                    *pj = ((*pj as f64) * decay_factor) as f32;
                }
            }
        }

        self.step = self.steps.iter().copied().max().unwrap_or(0);
        Ok(norm)
    }

    pub fn to_safetensors(&self, param_names: &[&str]) -> Result<BTreeMap<String, TensorData>> {
        let n = param_names.len();
        if self.steps.len() != n
            || self.param_kinds.len() != n
            || self.adamw_m.len() != n
            || self.adamw_v.len() != n
            || self.muon_m.len() != n
            || self.af_m.len() != n
        {
            return Err(AppError::InvalidInput(format!(
                "hybrid optimizer state length mismatch: {n} names vs {} steps / {} kinds",
                self.steps.len(),
                self.param_kinds.len()
            )));
        }

        let mut out = BTreeMap::new();
        let step_i64 = i64::try_from(self.step).map_err(|_| {
            AppError::InvalidInput(format!("optimizer step overflow: {}", self.step))
        })?;
        out.insert(
            OPT_META_STEP_KEY.to_string(),
            TensorData {
                dtype: DType::I64,
                shape: vec![1],
                bytes: step_i64.to_le_bytes().to_vec(),
            },
        );
        let mut steps_bytes = Vec::with_capacity(n * 8);
        for &s in &self.steps {
            let s_i64 = i64::try_from(s).map_err(|_| {
                AppError::InvalidInput(format!("optimizer per-param step overflow: {s}"))
            })?;
            steps_bytes.extend_from_slice(&s_i64.to_le_bytes());
        }
        out.insert(
            OPT_META_STEPS_KEY.to_string(),
            TensorData {
                dtype: DType::I64,
                shape: vec![n],
                bytes: steps_bytes,
            },
        );
        // Omit __meta__.optimizer_kind in AdamW mode for v0.1.0 byte-level compatibility.
        if self.kind != OptimizerKind::AdamW {
            out.insert(
                OPT_META_KIND_KEY.to_string(),
                TensorData {
                    dtype: DType::I64,
                    shape: vec![1],
                    bytes: self.kind.id().to_le_bytes().to_vec(),
                },
            );
        }

        for (i, &name) in param_names.iter().enumerate() {
            match self.param_kinds[i] {
                ParamOptimKind::AdamW => {
                    out.insert(
                        format!("{name}.m"),
                        TensorData::from_f32(
                            vec![self.adamw_m[i].len()],
                            &self.adamw_m[i],
                            DType::F32,
                        )?,
                    );
                    out.insert(
                        format!("{name}.v"),
                        TensorData::from_f32(
                            vec![self.adamw_v[i].len()],
                            &self.adamw_v[i],
                            DType::F32,
                        )?,
                    );
                }
                ParamOptimKind::AsmMuon => {
                    out.insert(
                        format!("{name}.muon_m"),
                        TensorData::from_f32(
                            vec![self.muon_m[i].len()],
                            &self.muon_m[i],
                            DType::F32,
                        )?,
                    );
                }
                ParamOptimKind::AfVocabLmo | ParamOptimKind::AfRms1d => {
                    out.insert(
                        format!("{name}.af_m"),
                        TensorData::from_f32(vec![self.af_m[i].len()], &self.af_m[i], DType::F32)?,
                    );
                }
            }
        }
        Ok(out)
    }

    pub fn load_from_safetensors(
        tensors: &BTreeMap<String, TensorData>,
        param_names: &[&str],
        meta: Vec<ParamGroupMeta>,
        expected_lens: &[usize],
        shapes: &[&[usize]],
        expected_kind: OptimizerKind,
        muon_hp: MuonHyperparams,
    ) -> Result<Self> {
        let n = param_names.len();
        if meta.len() != n || expected_lens.len() != n || shapes.len() != n {
            return Err(AppError::InvalidInput(
                "hybrid optimizer load metadata lengths do not match".to_string(),
            ));
        }

        let saved_kind = match tensors.get(OPT_META_KIND_KEY) {
            None => OptimizerKind::AdamW,
            Some(td) => {
                if td.dtype != DType::I64 || td.shape != [1] || td.bytes.len() != 8 {
                    return Err(AppError::Format(format!(
                        "unsupported dtype/shape for '{OPT_META_KIND_KEY}': {:?} {:?}",
                        td.dtype, td.shape
                    )));
                }
                let arr: [u8; 8] = td.bytes[..8].try_into().map_err(|_| {
                    AppError::Format("invalid __meta__.optimizer_kind byte length".to_string())
                })?;
                OptimizerKind::from_id(i64::from_le_bytes(arr))?
            }
        };
        if saved_kind != expected_kind {
            return Err(AppError::InvalidInput(format!(
                "optimizer kind mismatch in optimizer.safetensors: checkpoint uses '{}', config expects '{}' — set train.optimizer: {} or resume with --warm-resume-weights",
                saved_kind.as_str(),
                expected_kind.as_str(),
                saved_kind.as_str()
            )));
        }

        let step_td = tensors.get(OPT_META_STEP_KEY).ok_or_else(|| {
            AppError::Format(format!(
                "optimizer.safetensors missing '{OPT_META_STEP_KEY}'"
            ))
        })?;
        let step = match step_td.dtype {
            DType::I64 if step_td.bytes.len() == 8 => {
                let arr: [u8; 8] = step_td.bytes[..8].try_into().map_err(|_| {
                    AppError::Format("invalid __meta__.step byte length".to_string())
                })?;
                let val = i64::from_le_bytes(arr);
                if val < 0 {
                    return Err(AppError::Format(format!(
                        "negative optimizer step {val} in optimizer.safetensors"
                    )));
                }
                val as u64
            }
            DType::F32 if step_td.bytes.len() == 4 => {
                let v = step_td.to_f32_vec()?[0];
                if !v.is_finite() || v < 0.0 {
                    return Err(AppError::Format(format!(
                        "invalid optimizer step {v} in optimizer.safetensors"
                    )));
                }
                v.round() as u64
            }
            other => {
                return Err(AppError::Format(format!(
                    "unsupported dtype/size for '{OPT_META_STEP_KEY}': {other:?} ({} bytes)",
                    step_td.bytes.len()
                )));
            }
        };

        let named_shapes: Vec<(&str, &[usize])> = param_names
            .iter()
            .copied()
            .zip(shapes.iter().copied())
            .collect();
        let param_kinds = resolve_param_kinds(expected_kind, &named_shapes);
        let shapes_owned: Vec<Vec<usize>> = shapes.iter().map(|s| s.to_vec()).collect();

        let mut adamw_m = Vec::with_capacity(n);
        let mut adamw_v = Vec::with_capacity(n);
        let mut muon_m = Vec::with_capacity(n);
        let mut af_m = Vec::with_capacity(n);

        for (i, &name) in param_names.iter().enumerate() {
            match param_kinds[i] {
                ParamOptimKind::AdamW => {
                    let m_key = format!("{name}.m");
                    let v_key = format!("{name}.v");
                    let m_vec = tensors
                        .get(&m_key)
                        .ok_or_else(|| {
                            AppError::Format(format!("optimizer.safetensors missing '{m_key}'"))
                        })?
                        .to_f32_vec()?;
                    let v_vec = tensors
                        .get(&v_key)
                        .ok_or_else(|| {
                            AppError::Format(format!("optimizer.safetensors missing '{v_key}'"))
                        })?
                        .to_f32_vec()?;
                    if m_vec.len() != expected_lens[i] {
                        return Err(AppError::ShapeMismatch {
                            name: m_key,
                            expected: vec![expected_lens[i]],
                            got: vec![m_vec.len()],
                        });
                    }
                    if v_vec.len() != expected_lens[i] {
                        return Err(AppError::ShapeMismatch {
                            name: v_key,
                            expected: vec![expected_lens[i]],
                            got: vec![v_vec.len()],
                        });
                    }
                    adamw_m.push(m_vec);
                    adamw_v.push(v_vec);
                    muon_m.push(Vec::new());
                    af_m.push(Vec::new());
                }
                ParamOptimKind::AsmMuon => {
                    let mm_key = format!("{name}.muon_m");
                    let mm_vec = tensors
                        .get(&mm_key)
                        .ok_or_else(|| {
                            AppError::Format(format!("optimizer.safetensors missing '{mm_key}'"))
                        })?
                        .to_f32_vec()?;
                    if mm_vec.len() != expected_lens[i] {
                        return Err(AppError::ShapeMismatch {
                            name: mm_key,
                            expected: vec![expected_lens[i]],
                            got: vec![mm_vec.len()],
                        });
                    }
                    adamw_m.push(Vec::new());
                    adamw_v.push(Vec::new());
                    muon_m.push(mm_vec);
                    af_m.push(Vec::new());
                }
                ParamOptimKind::AfVocabLmo | ParamOptimKind::AfRms1d => {
                    let af_key = format!("{name}.af_m");
                    let af_vec = tensors
                        .get(&af_key)
                        .ok_or_else(|| {
                            AppError::Format(format!("optimizer.safetensors missing '{af_key}'"))
                        })?
                        .to_f32_vec()?;
                    if af_vec.len() != expected_lens[i] {
                        return Err(AppError::ShapeMismatch {
                            name: af_key,
                            expected: vec![expected_lens[i]],
                            got: vec![af_vec.len()],
                        });
                    }
                    adamw_m.push(Vec::new());
                    adamw_v.push(Vec::new());
                    muon_m.push(Vec::new());
                    af_m.push(af_vec);
                }
            }
        }

        let steps = match tensors.get(OPT_META_STEPS_KEY) {
            Some(steps_td) => {
                if steps_td.dtype != DType::I64 || steps_td.bytes.len() != n * 8 {
                    return Err(AppError::Format(format!(
                        "unsupported dtype/size for '{OPT_META_STEPS_KEY}': {:?} ({} bytes, expected {n} I64)",
                        steps_td.dtype,
                        steps_td.bytes.len()
                    )));
                }
                if steps_td.shape != [n] {
                    return Err(AppError::ShapeMismatch {
                        name: OPT_META_STEPS_KEY.to_string(),
                        expected: vec![n],
                        got: steps_td.shape.clone(),
                    });
                }
                let mut parsed = Vec::with_capacity(n);
                for chunk in steps_td.bytes.chunks_exact(8) {
                    let arr: [u8; 8] = chunk.try_into().map_err(|_| {
                        AppError::Format("invalid __meta__.steps chunk".to_string())
                    })?;
                    let val = i64::from_le_bytes(arr);
                    if val < 0 {
                        return Err(AppError::Format(format!(
                            "negative per-param optimizer step {val} in optimizer.safetensors"
                        )));
                    }
                    parsed.push(val as u64);
                }
                parsed
            }
            None => vec![step; n],
        };

        Ok(Self {
            step,
            steps,
            kind: expected_kind,
            meta,
            param_kinds,
            shapes: shapes_owned,
            muon_hp,
            adamw_m,
            adamw_v,
            muon_m,
            af_m,
        })
    }
}
