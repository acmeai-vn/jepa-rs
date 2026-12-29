/// Linear-warmup + cosine-decay LR multiplier in `[min_lr_ratio, 1.0]`.
///
/// Mirrors `jepa_lab.train._utils.cosine_lr_multiplier`.
pub fn cosine_lr_multiplier(
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    min_lr_ratio: f32,
) -> f32 {
    if total_steps == 0 {
        return 1.0;
    }
    if warmup_steps > 0 && step <= warmup_steps {
        return (step as f64 / warmup_steps as f64) as f32;
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let progress = (step.saturating_sub(warmup_steps) as f64 / decay_steps as f64).clamp(0.0, 1.0);
    let min_r = min_lr_ratio as f64;
    (min_r + 0.5 * (1.0 - min_r) * (1.0 + (std::f64::consts::PI * progress).cos())) as f32
}

/// Warm-resume LR multiplier: linearly scales `cosine_lr_multiplier` from `0` after
/// `start_step` up to full scheduled LR at `start_step + rewarmup_steps`.
pub fn warm_resume_lr_multiplier(
    step: usize,
    start_step: usize,
    total_steps: usize,
    warmup_steps: usize,
    rewarmup_steps: usize,
    min_lr_ratio: f32,
) -> f32 {
    let base = cosine_lr_multiplier(step, total_steps, warmup_steps, min_lr_ratio);
    let ramp_end = start_step.saturating_add(rewarmup_steps);
    if rewarmup_steps > 0 && step > start_step && step <= ramp_end {
        let ramp = (step - start_step) as f32 / rewarmup_steps as f32;
        base * ramp
    } else {
        base
    }
}

/// Cosine EMA momentum schedule from `m_start` (at step 1) to `m_end` (at `total_steps`).
///
/// Mirrors `jepa_lab.train.phase2_jepa_sst._cosine_ema_momentum`.
pub fn cosine_ema_momentum(step: usize, total_steps: usize, m_start: f32, m_end: f32) -> f32 {
    if total_steps <= 1 {
        return m_end;
    }
    let progress = (step.saturating_sub(1) as f64 / (total_steps - 1) as f64).clamp(0.0, 1.0);
    let ms = m_start as f64;
    let me = m_end as f64;
    (me - 0.5 * (me - ms) * (1.0 + (std::f64::consts::PI * progress).cos())) as f32
}
