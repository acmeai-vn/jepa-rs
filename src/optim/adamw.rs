const ADAMW_BETA1: f64 = 0.9;
const ADAMW_BETA2: f64 = 0.95;
const ADAMW_EPS: f64 = 1e-8;
const CLIP_EPS: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamGroupMeta {
    pub lr_scale: f32,
    pub weight_decay: f32,
}

#[derive(Debug, Clone)]
pub struct AdamWState {
    pub step: u64,
    pub steps: Vec<u64>,
    pub meta: Vec<ParamGroupMeta>,
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl AdamWState {
    pub fn new(params: &[&[f32]], meta: Vec<ParamGroupMeta>) -> Self {
        assert_eq!(
            params.len(),
            meta.len(),
            "AdamWState::new: params.len() {} != meta.len() {}",
            params.len(),
            meta.len()
        );
        let steps = vec![0u64; params.len()];
        let m = params.iter().map(|p| vec![0.0f32; p.len()]).collect();
        let v = params.iter().map(|p| vec![0.0f32; p.len()]).collect();
        Self {
            step: 0,
            steps,
            meta,
            m,
            v,
        }
    }
}

/// Global L2 gradient clipping matching `torch.nn.utils.clip_grad_norm_`.
///
/// Returns the unclipped global L2 norm.
pub fn clip_grad_norm(grads: &mut [&mut [f32]], max_norm: f32) -> f32 {
    let mut sq_sum = 0.0f64;
    for g in grads.iter() {
        for &val in g.iter() {
            let vf = val as f64;
            sq_sum += vf * vf;
        }
    }
    let total_norm = sq_sum.sqrt();
    if max_norm >= 0.0 && max_norm.is_finite() && total_norm.is_finite() {
        let clip_coef = (max_norm as f64) / (total_norm + CLIP_EPS);
        if clip_coef < 1.0 {
            for g in grads.iter_mut() {
                for val in g.iter_mut() {
                    *val = ((*val as f64) * clip_coef) as f32;
                }
            }
        }
    }
    total_norm as f32
}

/// Decoupled AdamW step matching `torch.optim.AdamW(..., betas=(0.9, 0.95), eps=1e-8)`.
pub fn adamw_step(
    params: &mut [&mut [f32]],
    grads: &[&[f32]],
    state: &mut AdamWState,
    lr_mult: f32,
    base_lr: f32,
) {
    let n = params.len();
    assert_eq!(
        grads.len(),
        n,
        "adamw_step: grads.len() {} != {n}",
        grads.len()
    );
    assert_eq!(
        state.meta.len(),
        n,
        "adamw_step: state.meta.len() {} != {n}",
        state.meta.len()
    );
    assert_eq!(
        state.m.len(),
        n,
        "adamw_step: state.m.len() {} != {n}",
        state.m.len()
    );
    assert_eq!(
        state.v.len(),
        n,
        "adamw_step: state.v.len() {} != {n}",
        state.v.len()
    );
    assert_eq!(
        state.steps.len(),
        n,
        "adamw_step: state.steps.len() {} != {n}",
        state.steps.len()
    );

    let one_minus_b1 = 1.0 - ADAMW_BETA1;
    let one_minus_b2 = 1.0 - ADAMW_BETA2;
    let scheduled_base_lr = (base_lr as f64) * (lr_mult as f64);
    let mut max_step = state.step;

    for i in 0..n {
        let p = &mut params[i];
        let g = grads[i];
        let m_buf = &mut state.m[i];
        let v_buf = &mut state.v[i];
        assert_eq!(
            p.len(),
            g.len(),
            "adamw_step: param[{i}] len {} != grad len {}",
            p.len(),
            g.len()
        );
        assert_eq!(
            p.len(),
            m_buf.len(),
            "adamw_step: param[{i}] len {} != m len {}",
            p.len(),
            m_buf.len()
        );
        assert_eq!(
            p.len(),
            v_buf.len(),
            "adamw_step: param[{i}] len {} != v len {}",
            p.len(),
            v_buf.len()
        );

        state.steps[i] += 1;
        let step_i = state.steps[i];
        if step_i > max_step {
            max_step = step_i;
        }
        let t = step_i as f64;
        let bias_corr1 = 1.0 - ADAMW_BETA1.powf(t);
        let bias_corr2_sqrt = (1.0 - ADAMW_BETA2.powf(t)).sqrt();

        let meta = state.meta[i];
        let lr = scheduled_base_lr * (meta.lr_scale as f64);
        let wd = meta.weight_decay as f64;
        let decay_factor = 1.0 - lr * wd;
        let step_size = lr / bias_corr1;

        for j in 0..p.len() {
            let gj = g[j] as f64;
            let mj = ADAMW_BETA1 * (m_buf[j] as f64) + one_minus_b1 * gj;
            let vj = ADAMW_BETA2 * (v_buf[j] as f64) + one_minus_b2 * gj * gj;
            m_buf[j] = mj as f32;
            v_buf[j] = vj as f32;
            let denom = vj.sqrt() / bias_corr2_sqrt + ADAMW_EPS;
            p[j] = ((p[j] as f64) * decay_factor - step_size * (mj / denom)) as f32;
        }
    }
    state.step = max_step;
}
