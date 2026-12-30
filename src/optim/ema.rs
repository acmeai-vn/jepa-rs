use std::collections::HashMap;

use crate::model::step_heads::is_v4_step_head_param;

/// Update shared backbone parameters of target via EMA, skipping rollout/predictor and V4 student-only heads.
///
/// Mirrors `jepa_lab.model.reasoner.JEPASSTHarness.update_ema`:
/// skips keys starting with `"latent_in_proj."`, `"predictor."`, or V4 student-only head prefixes.
pub fn ema_update_backbone(
    online_named: &[(&str, &[f32])],
    target_named: &mut [(&str, &mut [f32])],
    momentum: f32,
) {
    assert!(
        momentum.is_finite() && (0.0..=1.0).contains(&momentum),
        "ema_update_backbone: momentum must be in [0, 1], got {momentum}"
    );
    let online_map: HashMap<&str, &[f32]> = online_named.iter().copied().collect();
    let m = momentum as f64;
    let one_minus_m = 1.0 - m;

    for (name, tgt_param) in target_named.iter_mut() {
        if name.starts_with("latent_in_proj.")
            || name.starts_with("predictor.")
            || is_v4_step_head_param(name)
        {
            continue;
        }
        let Some(&src_param) = online_map.get(name) else {
            panic!("ema_update_backbone: missing matching parameter '{name}' on online reasoner");
        };
        assert_eq!(
            tgt_param.len(),
            src_param.len(),
            "ema_update_backbone: length mismatch for '{name}': target {} != online {}",
            tgt_param.len(),
            src_param.len()
        );
        for (t, &s) in tgt_param.iter_mut().zip(src_param.iter()) {
            *t = (m * (*t as f64) + one_minus_m * (s as f64)) as f32;
        }
    }
}
