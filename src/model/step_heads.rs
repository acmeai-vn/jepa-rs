use crate::config::ModelConfig;
use crate::error::Result;
use crate::io::qa_pack::STEP_QA_IGNORE_LABEL;
use crate::losses::step_jepa::small_ce_masked_fwd_bwd;
use crate::model::{Param, silu_bwd, silu_fwd};
use crate::rng::ChaCha20Rng;

/// Returns `true` for student-only v0.4.0 step-head parameters excluded from EMA target models.
pub fn is_v4_step_head_param(name: &str) -> bool {
    name.starts_with("step_boundary_emb.")
        || name.starts_with("halting_head.")
        || name.starts_with("inv_dynamics.")
}

/// Lean forward cache for `StepHeads::halting_fwd`.
#[derive(Debug, Clone, Default)]
pub struct HaltingCache {
    pub rows: usize,
}

/// Forward trace cache for `StepHeads::inv_dyn_fwd_bwd` (used for parity inspection).
#[derive(Debug, Clone, Default)]
pub struct InvDynCache {
    pub norm_h: Vec<f32>,
    pub domain_logits: Option<Vec<f32>>,
    pub constraint_logits: Option<Vec<f32>>,
    pub action_logits: Option<Vec<f32>>,
}

/// Discrete supervision labels for the inverse-dynamics heads.
#[derive(Debug, Clone, Copy)]
pub struct InvDynLabels<'a> {
    pub domain: &'a [u16],
    pub constraint: &'a [u16],
    pub action: &'a [u16],
}

/// CPU-resident student-only `StepJEPA` / `A²-JEPA` heads.
#[derive(Debug, Clone)]
pub struct StepHeads {
    pub step_boundary_emb: Param,
    pub halting_weight: Param,
    pub halting_bias: Param,
    pub inv_fc1: Option<Param>,
    pub inv_norm: Option<Param>,
    pub domain_weight: Option<Param>,
    pub domain_bias: Option<Param>,
    pub constraint_weight: Option<Param>,
    pub constraint_bias: Option<Param>,
    pub action_weight: Option<Param>,
    pub action_bias: Option<Param>,
}

impl StepHeads {
    pub fn new(cfg: &ModelConfig, rng: &mut ChaCha20Rng) -> Result<Option<Self>> {
        if !cfg.has_step_jepa() {
            return Ok(None);
        }
        let d = cfg.d_model;
        let std = 0.02f32;

        let step_boundary_emb = Param::normal(
            "step_boundary_emb.weight",
            vec![cfg.step_max_k, d],
            std,
            rng,
        )?;
        let halting_weight = Param::normal("halting_head.weight", vec![1, d], std, rng)?;
        let halting_bias = Param::zeros("halting_head.bias", vec![1])?;

        let (inv_fc1, inv_norm) = if cfg.has_inv_dynamics() {
            (
                Some(Param::normal(
                    "inv_dynamics.fc1.weight",
                    vec![d, 3 * d],
                    std,
                    rng,
                )?),
                Some(Param::ones("inv_dynamics.norm.weight", vec![d])?),
            )
        } else {
            (None, None)
        };

        let (domain_weight, domain_bias) = if cfg.domain_classes > 0 {
            (
                Some(Param::normal(
                    "inv_dynamics.domain_head.weight",
                    vec![cfg.domain_classes, d],
                    std,
                    rng,
                )?),
                Some(Param::zeros(
                    "inv_dynamics.domain_head.bias",
                    vec![cfg.domain_classes],
                )?),
            )
        } else {
            (None, None)
        };

        let (constraint_weight, constraint_bias) = if cfg.constraint_classes > 0 {
            (
                Some(Param::normal(
                    "inv_dynamics.constraint_head.weight",
                    vec![cfg.constraint_classes, d],
                    std,
                    rng,
                )?),
                Some(Param::zeros(
                    "inv_dynamics.constraint_head.bias",
                    vec![cfg.constraint_classes],
                )?),
            )
        } else {
            (None, None)
        };

        let (action_weight, action_bias) = if cfg.action_classes > 0 {
            (
                Some(Param::normal(
                    "inv_dynamics.action_head.weight",
                    vec![cfg.action_classes, d],
                    std,
                    rng,
                )?),
                Some(Param::zeros(
                    "inv_dynamics.action_head.bias",
                    vec![cfg.action_classes],
                )?),
            )
        } else {
            (None, None)
        };

        Ok(Some(Self {
            step_boundary_emb,
            halting_weight,
            halting_bias,
            inv_fc1,
            inv_norm,
            domain_weight,
            domain_bias,
            constraint_weight,
            constraint_bias,
            action_weight,
            action_bias,
        }))
    }

    pub fn has_inv_dynamics(&self) -> bool {
        self.inv_fc1.is_some()
            && self.inv_norm.is_some()
            && (self.domain_weight.is_some()
                || self.constraint_weight.is_some()
                || self.action_weight.is_some())
    }

    pub fn params(&self) -> Vec<&Param> {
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

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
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

    pub fn zero_grad(&mut self) {
        for p in self.params_mut() {
            p.zero_grad();
        }
    }

    pub fn halting_fwd(&self, p_step: &[f32], rows: usize) -> (Vec<f32>, HaltingCache) {
        let d = self.halting_weight.shape[1];
        assert_eq!(
            p_step.len(),
            rows * d,
            "StepHeads::halting_fwd: p_step len {} != {rows} * {d}",
            p_step.len()
        );
        let w = &self.halting_weight.data;
        let b = self.halting_bias.data[0] as f64;
        let mut logits = Vec::with_capacity(rows);
        for r in 0..rows {
            let off = r * d;
            let mut acc = b;
            for j in 0..d {
                acc += (p_step[off + j] as f64) * (w[j] as f64);
            }
            logits.push(acc as f32);
        }
        (logits, HaltingCache { rows })
    }

    pub fn halting_bwd(&mut self, p_step: &[f32], d_logits: &[f32], rows: usize) -> Vec<f32> {
        let d = self.halting_weight.shape[1];
        assert_eq!(
            p_step.len(),
            rows * d,
            "StepHeads::halting_bwd: p_step len {} != {rows} * {d}",
            p_step.len()
        );
        assert_eq!(
            d_logits.len(),
            rows,
            "StepHeads::halting_bwd: d_logits len {} != rows {rows}",
            d_logits.len()
        );

        let w = &self.halting_weight.data;
        let mut d_p_step = vec![0.0f32; rows * d];
        let mut db = 0.0f64;
        let mut dw = vec![0.0f64; d];
        for (r, &dl_f32) in d_logits.iter().enumerate().take(rows) {
            let dl = dl_f32 as f64;
            db += dl;
            let off = r * d;
            for j in 0..d {
                dw[j] += dl * (p_step[off + j] as f64);
                d_p_step[off + j] = (dl * (w[j] as f64)) as f32;
            }
        }
        for (j, &dwj) in dw.iter().enumerate().take(d) {
            self.halting_weight.grad[j] += dwj as f32;
        }
        self.halting_bias.grad[0] += db as f32;
        d_p_step
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inv_dyn_fwd_bwd(
        &mut self,
        z_q: &[f32],
        p0: &[f32],
        labels: InvDynLabels<'_>,
        batch_size: usize,
        lambda_inv: f32,
        loss_scale: f32,
        norm_eps: f32,
    ) -> (f32, Vec<f32>, Vec<f32>, InvDynCache) {
        if !self.has_inv_dynamics() || lambda_inv == 0.0 || batch_size == 0 {
            return (
                0.0,
                vec![0.0f32; z_q.len()],
                vec![0.0f32; p0.len()],
                InvDynCache::default(),
            );
        }

        let (d, feat_dim) = {
            let fc1 = self.inv_fc1.as_ref().expect("inv_fc1 checked above");
            (fc1.shape[0], fc1.shape[1])
        };
        debug_assert_eq!(feat_dim, 3 * d);
        assert_eq!(
            z_q.len(),
            batch_size * d,
            "StepHeads::inv_dyn_fwd_bwd: z_q len {} != {batch_size} * {d}",
            z_q.len()
        );
        assert_eq!(
            p0.len(),
            batch_size * d,
            "StepHeads::inv_dyn_fwd_bwd: p0 len {} != {batch_size} * {d}",
            p0.len()
        );

        // 1. Build concat(z_q, p0, p0 - z_q) in strict FP32.
        let mut feat = vec![0.0f32; batch_size * feat_dim];
        for bi in 0..batch_size {
            let z_off = bi * d;
            let f_off = bi * feat_dim;
            for j in 0..d {
                let zj = z_q[z_off + j];
                let pj = p0[z_off + j];
                feat[f_off + j] = zj;
                feat[f_off + d + j] = pj;
                feat[f_off + 2 * d + j] = pj - zj;
            }
        }

        // 2. h1 = feat @ fc1^T, a1 = silu(h1)
        let mut h1 = vec![0.0f32; batch_size * d];
        {
            let fc1_w = &self.inv_fc1.as_ref().expect("inv_fc1").data;
            for bi in 0..batch_size {
                let f_row = &feat[bi * feat_dim..(bi + 1) * feat_dim];
                let h_off = bi * d;
                for o in 0..d {
                    let w_row = &fc1_w[o * feat_dim..(o + 1) * feat_dim];
                    let mut acc = 0.0f64;
                    for k in 0..feat_dim {
                        acc += (f_row[k] as f64) * (w_row[k] as f64);
                    }
                    h1[h_off + o] = acc as f32;
                }
            }
        }
        let mut a1 = vec![0.0f32; batch_size * d];
        silu_fwd(&h1, &mut a1);

        // 3. norm_h = rmsnorm(a1, inv_norm, norm_eps) (matches CPU backend convention)
        let mut norm_h = vec![0.0f32; batch_size * d];
        let mut inv_rms = vec![0.0f32; batch_size];
        {
            let nw = &self.inv_norm.as_ref().expect("inv_norm").data;
            let eps_f64 = norm_eps as f64;
            for (bi, inv_slot) in inv_rms.iter_mut().enumerate().take(batch_size) {
                let off = bi * d;
                let mut sum_sq = 0.0f64;
                for j in 0..d {
                    let v = a1[off + j] as f64;
                    sum_sq += v * v;
                }
                let inv = 1.0 / (sum_sq / (d as f64) + eps_f64).sqrt();
                *inv_slot = inv as f32;
                for j in 0..d {
                    norm_h[off + j] = ((a1[off + j] as f64) * inv * (nw[j] as f64)) as f32;
                }
            }
        }

        // 4. Per-head logits + masked CE. Reported loss is weighted by lambda_inv only;
        //    gradients are scaled by lambda_inv * loss_scale.
        let mut total_loss = 0.0f64;
        let mut total_valid = 0usize;
        let mut d_norm_h = vec![0.0f32; batch_size * d];

        let run_head = |head_w: &mut Param,
                        head_b: &mut Param,
                        head_labels: &[u16],
                        norm_h: &[f32],
                        d_norm_h: &mut [f32],
                        accum_grads: bool|
         -> (Vec<f32>, f32, usize) {
            let classes = head_w.shape[0];
            assert_eq!(
                head_labels.len(),
                batch_size,
                "StepHeads::inv_dyn_fwd_bwd: {} labels len {} != batch_size {batch_size}",
                head_w.name,
                head_labels.len()
            );
            let mut logits = vec![0.0f32; batch_size * classes];
            for bi in 0..batch_size {
                let h_row = &norm_h[bi * d..(bi + 1) * d];
                let l_off = bi * classes;
                for c in 0..classes {
                    let w_row = &head_w.data[c * d..(c + 1) * d];
                    let mut acc = head_b.data[c] as f64;
                    for j in 0..d {
                        acc += (h_row[j] as f64) * (w_row[j] as f64);
                    }
                    logits[l_off + c] = acc as f32;
                }
            }

            let (head_loss, valid, mut d_logits) = small_ce_masked_fwd_bwd(
                &logits,
                head_labels,
                batch_size,
                classes,
                STEP_QA_IGNORE_LABEL,
                lambda_inv,
            );
            if accum_grads && valid > 0 && loss_scale != 0.0 {
                if loss_scale != 1.0 {
                    for g in &mut d_logits {
                        *g *= loss_scale;
                    }
                }
                for bi in 0..batch_size {
                    let l_off = bi * classes;
                    let h_off = bi * d;
                    for c in 0..classes {
                        let dl = d_logits[l_off + c] as f64;
                        if dl == 0.0 {
                            continue;
                        }
                        head_b.grad[c] += dl as f32;
                        let w_row = &head_w.data[c * d..(c + 1) * d];
                        let dw_row = &mut head_w.grad[c * d..(c + 1) * d];
                        for j in 0..d {
                            dw_row[j] += (dl * (norm_h[h_off + j] as f64)) as f32;
                            d_norm_h[h_off + j] += (dl * (w_row[j] as f64)) as f32;
                        }
                    }
                }
            }
            (logits, head_loss, valid)
        };

        let accum_grads = loss_scale != 0.0;
        let domain_logits = if let (Some(w), Some(b)) =
            (self.domain_weight.as_mut(), self.domain_bias.as_mut())
        {
            let (lg, loss, valid) = run_head(
                w,
                b,
                labels.domain,
                &norm_h,
                &mut d_norm_h,
                accum_grads,
            );
            total_loss += loss as f64;
            total_valid += valid;
            Some(lg)
        } else {
            None
        };
        let constraint_logits = if let (Some(w), Some(b)) = (
            self.constraint_weight.as_mut(),
            self.constraint_bias.as_mut(),
        ) {
            let (lg, loss, valid) = run_head(
                w,
                b,
                labels.constraint,
                &norm_h,
                &mut d_norm_h,
                accum_grads,
            );
            total_loss += loss as f64;
            total_valid += valid;
            Some(lg)
        } else {
            None
        };
        let action_logits = if let (Some(w), Some(b)) =
            (self.action_weight.as_mut(), self.action_bias.as_mut())
        {
            let (lg, loss, valid) = run_head(
                w,
                b,
                labels.action,
                &norm_h,
                &mut d_norm_h,
                accum_grads,
            );
            total_loss += loss as f64;
            total_valid += valid;
            Some(lg)
        } else {
            None
        };

        let cache = InvDynCache {
            norm_h,
            domain_logits,
            constraint_logits,
            action_logits,
        };

        if total_valid == 0 || !accum_grads {
            return (
                total_loss as f32,
                vec![0.0f32; batch_size * d],
                vec![0.0f32; batch_size * d],
                cache,
            );
        }

        // 5. RMSNorm backward -> d_a1, accumulate inv_norm.grad
        let mut d_a1 = vec![0.0f32; batch_size * d];
        {
            let nw_param = self.inv_norm.as_mut().expect("inv_norm");
            let mut dw_acc = vec![0.0f64; d];
            for (bi, &inv_f32) in inv_rms.iter().enumerate().take(batch_size) {
                let off = bi * d;
                let inv = inv_f32 as f64;
                let mut mean_g_xhat = 0.0f64;
                for j in 0..d {
                    let x_hat = (a1[off + j] as f64) * inv;
                    let dy = d_norm_h[off + j] as f64;
                    dw_acc[j] += dy * x_hat;
                    mean_g_xhat += dy * (nw_param.data[j] as f64) * x_hat;
                }
                mean_g_xhat /= d as f64;
                for j in 0..d {
                    let x_hat = (a1[off + j] as f64) * inv;
                    let dy = d_norm_h[off + j] as f64;
                    d_a1[off + j] = (inv * (dy * (nw_param.data[j] as f64) - x_hat * mean_g_xhat))
                        as f32;
                }
            }
            for (j, &dwj) in dw_acc.iter().enumerate().take(d) {
                nw_param.grad[j] += dwj as f32;
            }
        }

        // 6. SiLU backward -> d_h1
        let mut d_h1 = vec![0.0f32; batch_size * d];
        silu_bwd(&d_a1, &h1, &mut d_h1);

        // 7. Linear backward through inv_fc1 -> d_feat, accumulate inv_fc1.grad
        let mut d_feat = vec![0.0f32; batch_size * feat_dim];
        {
            let fc1 = self.inv_fc1.as_mut().expect("inv_fc1");
            for bi in 0..batch_size {
                let h_off = bi * d;
                let f_off = bi * feat_dim;
                for o in 0..d {
                    let dh = d_h1[h_off + o] as f64;
                    if dh == 0.0 {
                        continue;
                    }
                    let w_row = &fc1.data[o * feat_dim..(o + 1) * feat_dim];
                    let dw_row = &mut fc1.grad[o * feat_dim..(o + 1) * feat_dim];
                    for k in 0..feat_dim {
                        dw_row[k] += (dh * (feat[f_off + k] as f64)) as f32;
                        d_feat[f_off + k] += (dh * (w_row[k] as f64)) as f32;
                    }
                }
            }
        }

        // 8. Split d_feat = [d0 | d1 | d2] into d_z_q = d0 - d2 and d_p0 = d1 + d2.
        let mut d_z_q = vec![0.0f32; batch_size * d];
        let mut d_p0 = vec![0.0f32; batch_size * d];
        for bi in 0..batch_size {
            let z_off = bi * d;
            let f_off = bi * feat_dim;
            for j in 0..d {
                let d0 = d_feat[f_off + j];
                let d1 = d_feat[f_off + d + j];
                let d2 = d_feat[f_off + 2 * d + j];
                d_z_q[z_off + j] = d0 - d2;
                d_p0[z_off + j] = d1 + d2;
            }
        }

        (total_loss as f32, d_z_q, d_p0, cache)
    }
}
