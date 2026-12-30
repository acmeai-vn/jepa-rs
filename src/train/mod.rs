pub mod collapse;
#[cfg(feature = "cuda")]
pub mod cuda_trainer;
pub mod dual;
pub mod mono;
pub mod parity;
pub mod phase1;
pub mod phase2;
pub mod self_test;
pub mod weave_profile;

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use crate::error::{AppError, Result};
use crate::io::json::JsonValue;
use crate::io::memmap::MemmapShardDataset;
#[cfg(test)]
use crate::io::safetensors::{DType, TensorData};
use crate::model::step_heads::is_v4_step_head_param;
use crate::optim::adamw::ParamGroupMeta;
#[cfg(any(test, feature = "cuda"))]
use crate::optim::adamw::{AdamWState, adamw_step, clip_grad_norm};
use crate::rng::ChaCha20Rng;

#[cfg(test)]
pub(crate) const OPT_META_STEP_KEY: &str = "__meta__.step";
#[cfg(test)]
pub(crate) const OPT_META_STEPS_KEY: &str = "__meta__.steps";

pub(crate) struct CheckpointTimer {
    every_steps: usize,
    every_duration: Duration,
    last_save: Instant,
}

impl CheckpointTimer {
    pub(crate) fn new(every_steps: usize, every_minutes: usize) -> Self {
        Self {
            every_steps: every_steps.max(1),
            every_duration: Duration::from_secs((every_minutes.max(1) as u64).saturating_mul(60)),
            last_save: Instant::now(),
        }
    }

    pub(crate) fn should_save(&self, step: usize, total_steps: usize) -> bool {
        step >= total_steps
            || step % self.every_steps == 0
            || self.last_save.elapsed() >= self.every_duration
    }

    pub(crate) fn mark_saved(&mut self) {
        self.last_save = Instant::now();
    }
}

pub(crate) struct ShardCursor {
    order: Vec<usize>,
    pos: usize,
    rng: ChaCha20Rng,
}

impl ShardCursor {
    pub(crate) fn new(num_windows: usize, seed: u64) -> Result<Self> {
        if num_windows == 0 {
            return Err(AppError::InvalidInput(
                "memmap dataset must contain at least 1 window".to_string(),
            ));
        }
        let mut rng = ChaCha20Rng::new(seed);
        let mut order: Vec<usize> = (0..num_windows).collect();
        rng.shuffle(&mut order);
        Ok(Self { order, pos: 0, rng })
    }

    pub(crate) fn next_batch(
        &mut self,
        ds: &MemmapShardDataset,
        batch_size: usize,
    ) -> Result<Vec<u32>> {
        let ctx_len = ds.ctx_len();
        let mut batch = vec![0u32; batch_size * ctx_len];
        let mut y_scratch = vec![0u32; ctx_len];
        for bi in 0..batch_size {
            if self.pos >= self.order.len() {
                self.rng.shuffle(&mut self.order);
                self.pos = 0;
            }
            let win_idx = self.order[self.pos];
            self.pos += 1;
            let row_start = bi * ctx_len;
            ds.get_window(
                win_idx,
                &mut batch[row_start..row_start + ctx_len],
                &mut y_scratch,
            )?;
        }
        Ok(batch)
    }

    pub(crate) fn next_xy_batch(
        &mut self,
        ds: &MemmapShardDataset,
        batch_size: usize,
    ) -> Result<(Vec<u32>, Vec<i32>)> {
        let ctx_len = ds.ctx_len();
        let mut x_batch = vec![0u32; batch_size * ctx_len];
        let mut y_batch = vec![0i32; batch_size * ctx_len];
        let mut y_scratch = vec![0u32; ctx_len];
        for bi in 0..batch_size {
            if self.pos >= self.order.len() {
                self.rng.shuffle(&mut self.order);
                self.pos = 0;
            }
            let win_idx = self.order[self.pos];
            self.pos += 1;
            let row_start = bi * ctx_len;
            ds.get_window(
                win_idx,
                &mut x_batch[row_start..row_start + ctx_len],
                &mut y_scratch,
            )?;
            for (dst, &src) in y_batch[row_start..row_start + ctx_len]
                .iter_mut()
                .zip(y_scratch.iter())
            {
                *dst = src as i32;
            }
        }
        Ok((x_batch, y_batch))
    }
}

pub fn resolve_stage3a_freeze_steps(s3a_steps: usize, freeze_frac: f64) -> usize {
    if s3a_steps >= 4 && freeze_frac > 0.0 {
        (((s3a_steps as f64) * freeze_frac).round() as usize)
            .max(1)
            .min(s3a_steps)
    } else {
        0
    }
}

pub fn build_param_group_meta(
    named_shapes: &[(&str, &[usize])],
    weight_decay: f64,
    emb_lr_scale: f64,
    predictor_lr_scale: f64,
    cross_lr_scale: f64,
) -> Vec<ParamGroupMeta> {
    build_param_group_meta_with_base(
        named_shapes,
        weight_decay,
        1.0,
        emb_lr_scale,
        predictor_lr_scale,
        cross_lr_scale,
    )
}

pub fn build_param_group_meta_with_base(
    named_shapes: &[(&str, &[usize])],
    weight_decay: f64,
    base_lr_scale: f64,
    emb_lr_scale: f64,
    predictor_lr_scale: f64,
    cross_lr_scale: f64,
) -> Vec<ParamGroupMeta> {
    let wd = weight_decay as f32;
    named_shapes
        .iter()
        .map(|&(name, shape)| {
            let is_matrix = shape.len() >= 2;
            if name == "step_boundary_emb.weight" {
                ParamGroupMeta {
                    lr_scale: if predictor_lr_scale != 1.0 {
                        predictor_lr_scale as f32
                    } else {
                        base_lr_scale as f32
                    },
                    weight_decay: 0.0,
                }
            } else if name == "step_slot_emb.weight" {
                ParamGroupMeta {
                    lr_scale: if cross_lr_scale != 1.0 {
                        cross_lr_scale as f32
                    } else {
                        base_lr_scale as f32
                    },
                    weight_decay: 0.0,
                }
            } else if emb_lr_scale != 1.0 && name == "tok_emb.weight" {
                ParamGroupMeta {
                    lr_scale: emb_lr_scale as f32,
                    weight_decay: 0.0,
                }
            } else if predictor_lr_scale != 1.0
                && (name.starts_with("predictor.")
                    || name.starts_with("latent_in_proj.")
                    || name.starts_with("halting_head.")
                    || name.starts_with("inv_dynamics."))
            {
                ParamGroupMeta {
                    lr_scale: predictor_lr_scale as f32,
                    weight_decay: if is_matrix { wd } else { 0.0 },
                }
            } else if cross_lr_scale != 1.0 && is_latent_bridge_param(name) {
                ParamGroupMeta {
                    lr_scale: cross_lr_scale as f32,
                    weight_decay: if is_matrix { wd } else { 0.0 },
                }
            } else {
                ParamGroupMeta {
                    lr_scale: base_lr_scale as f32,
                    weight_decay: if is_matrix { wd } else { 0.0 },
                }
            }
        })
        .collect()
}

pub fn is_latent_bridge_param(name: &str) -> bool {
    name.starts_with("latent_encoder.")
        || name.contains(".cross_attn.")
        || name.contains(".cross_attn_norm.")
        || name == "step_slot_emb.weight"
}

pub fn validate_ema_key_sets(
    online_named: &[(&str, &[f32])],
    target_named: &[(&str, &[f32])],
) -> Result<()> {
    let online_map: BTreeMap<&str, usize> = online_named
        .iter()
        .filter(|&&(k, _)| !is_v4_step_head_param(k))
        .map(|&(k, v)| (k, v.len()))
        .collect();
    let target_map: BTreeMap<&str, usize> = target_named
        .iter()
        .filter(|&&(k, _)| !is_v4_step_head_param(k))
        .map(|&(k, v)| (k, v.len()))
        .collect();
    let online_keys: BTreeSet<&str> = online_map.keys().copied().collect();
    let target_keys: BTreeSet<&str> = target_map.keys().copied().collect();
    if online_keys != target_keys {
        return Err(AppError::Format(
            "EMA parameter key sets differ between online and target reasoners".to_string(),
        ));
    }
    for (name, tgt_len) in target_map {
        if let Some(&src_len) = online_map.get(name) {
            if src_len != tgt_len {
                return Err(AppError::ShapeMismatch {
                    name: name.to_string(),
                    expected: vec![src_len],
                    got: vec![tgt_len],
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn adamw_state_to_safetensors(
    state: &AdamWState,
    param_names: &[&str],
) -> Result<BTreeMap<String, TensorData>> {
    if state.m.len() != param_names.len()
        || state.v.len() != param_names.len()
        || state.steps.len() != param_names.len()
    {
        return Err(AppError::InvalidInput(format!(
            "optimizer state length mismatch: {} names vs {} m / {} v / {} steps buffers",
            param_names.len(),
            state.m.len(),
            state.v.len(),
            state.steps.len()
        )));
    }
    let mut out = BTreeMap::new();
    let step_i64 = i64::try_from(state.step)
        .map_err(|_| AppError::InvalidInput(format!("optimizer step overflow: {}", state.step)))?;
    out.insert(
        OPT_META_STEP_KEY.to_string(),
        TensorData {
            dtype: DType::I64,
            shape: vec![1],
            bytes: step_i64.to_le_bytes().to_vec(),
        },
    );
    let mut steps_bytes = Vec::with_capacity(state.steps.len() * 8);
    for &s in &state.steps {
        let s_i64 = i64::try_from(s).map_err(|_| {
            AppError::InvalidInput(format!("optimizer per-param step overflow: {s}"))
        })?;
        steps_bytes.extend_from_slice(&s_i64.to_le_bytes());
    }
    out.insert(
        OPT_META_STEPS_KEY.to_string(),
        TensorData {
            dtype: DType::I64,
            shape: vec![state.steps.len()],
            bytes: steps_bytes,
        },
    );
    for (i, &name) in param_names.iter().enumerate() {
        let m_key = format!("{name}.m");
        let v_key = format!("{name}.v");
        out.insert(
            m_key,
            TensorData::from_f32(vec![state.m[i].len()], &state.m[i], DType::F32)?,
        );
        out.insert(
            v_key,
            TensorData::from_f32(vec![state.v[i].len()], &state.v[i], DType::F32)?,
        );
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn load_adamw_state_from_safetensors(
    tensors: &BTreeMap<String, TensorData>,
    param_names: &[&str],
    meta: Vec<ParamGroupMeta>,
    expected_lens: &[usize],
) -> Result<AdamWState> {
    if param_names.len() != meta.len() || param_names.len() != expected_lens.len() {
        return Err(AppError::InvalidInput(
            "optimizer load metadata lengths do not match".to_string(),
        ));
    }
    let step_td = tensors.get(OPT_META_STEP_KEY).ok_or_else(|| {
        AppError::Format(format!(
            "optimizer.safetensors missing '{OPT_META_STEP_KEY}'"
        ))
    })?;
    let step = match step_td.dtype {
        DType::I64 if step_td.bytes.len() == 8 => {
            let arr: [u8; 8] = step_td.bytes[..8]
                .try_into()
                .map_err(|_| AppError::Format("invalid __meta__.step byte length".to_string()))?;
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

    let mut m = Vec::with_capacity(param_names.len());
    let mut v = Vec::with_capacity(param_names.len());
    for (i, &name) in param_names.iter().enumerate() {
        let m_key = format!("{name}.m");
        let v_key = format!("{name}.v");
        let m_vec = tensors
            .get(&m_key)
            .ok_or_else(|| AppError::Format(format!("optimizer.safetensors missing '{m_key}'")))?
            .to_f32_vec()?;
        let v_vec = tensors
            .get(&v_key)
            .ok_or_else(|| AppError::Format(format!("optimizer.safetensors missing '{v_key}'")))?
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
        m.push(m_vec);
        v.push(v_vec);
    }

    let steps = match tensors.get(OPT_META_STEPS_KEY) {
        Some(steps_td) => {
            if steps_td.dtype != DType::I64 || steps_td.bytes.len() != param_names.len() * 8 {
                return Err(AppError::Format(format!(
                    "unsupported dtype/size for '{OPT_META_STEPS_KEY}': {:?} ({} bytes, expected {} I64)",
                    steps_td.dtype,
                    steps_td.bytes.len(),
                    param_names.len()
                )));
            }
            if steps_td.shape != [param_names.len()] {
                return Err(AppError::ShapeMismatch {
                    name: OPT_META_STEPS_KEY.to_string(),
                    expected: vec![param_names.len()],
                    got: steps_td.shape.clone(),
                });
            }
            let mut parsed = Vec::with_capacity(param_names.len());
            for chunk in steps_td.bytes.chunks_exact(8) {
                let arr: [u8; 8] = chunk
                    .try_into()
                    .map_err(|_| AppError::Format("invalid __meta__.steps chunk".to_string()))?;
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
        None => vec![step; param_names.len()],
    };

    Ok(AdamWState {
        step,
        steps,
        meta,
        m,
        v,
    })
}

/// Clip and step only the subset of parameters marked `active[i] == true` without copying `m`/`v`.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn step_optimizer_masked(
    params: &mut [&mut [f32]],
    grads: &mut [&mut [f32]],
    active: &[bool],
    state: &mut AdamWState,
    lr_mult: f32,
    base_lr: f32,
    max_grad_norm: f32,
) -> Result<f32> {
    let n = params.len();
    if grads.len() != n || active.len() != n || state.meta.len() != n || state.steps.len() != n {
        return Err(AppError::InvalidInput(
            "step_optimizer_masked: slice lengths must match".to_string(),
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

    let all_active = active_indices.len() == n;
    if all_active {
        let norm = clip_grad_norm(grads, max_grad_norm);
        let grad_refs: Vec<&[f32]> = grads.iter().map(|g| &**g).collect();
        adamw_step(params, &grad_refs, state, lr_mult, base_lr);
        return Ok(norm);
    }

    // Move active slices/buffers temporarily into a compact sub-state (O(1) Vec pointer swap).
    let mut sub_steps = Vec::with_capacity(active_indices.len());
    let mut sub_meta = Vec::with_capacity(active_indices.len());
    let mut sub_m = Vec::with_capacity(active_indices.len());
    let mut sub_v = Vec::with_capacity(active_indices.len());
    let mut sub_grads: Vec<&mut [f32]> = Vec::with_capacity(active_indices.len());
    let mut sub_params: Vec<&mut [f32]> = Vec::with_capacity(active_indices.len());

    let mut p_slots: Vec<Option<&mut [f32]>> = params.iter_mut().map(|s| Some(&mut **s)).collect();
    let mut g_slots: Vec<Option<&mut [f32]>> = grads.iter_mut().map(|s| Some(&mut **s)).collect();

    for &i in &active_indices {
        sub_steps.push(state.steps[i]);
        sub_meta.push(state.meta[i]);
        sub_m.push(std::mem::take(&mut state.m[i]));
        sub_v.push(std::mem::take(&mut state.v[i]));
        if let Some(p) = p_slots[i].take() {
            sub_params.push(p);
        }
        if let Some(g) = g_slots[i].take() {
            sub_grads.push(g);
        }
    }

    let norm = clip_grad_norm(&mut sub_grads, max_grad_norm);
    let sub_grad_refs: Vec<&[f32]> = sub_grads.iter().map(|g| &**g).collect();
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
        &sub_grad_refs,
        &mut sub_state,
        lr_mult,
        base_lr,
    );

    for (&i, (st, (mb, vb))) in active_indices.iter().zip(
        sub_state
            .steps
            .into_iter()
            .zip(sub_state.m.into_iter().zip(sub_state.v)),
    ) {
        state.steps[i] = st;
        state.m[i] = mb;
        state.v[i] = vb;
    }
    state.step = state.steps.iter().copied().max().unwrap_or(0);

    Ok(norm)
}

pub(crate) fn scale_grads_inplace(grads: &mut [&mut [f32]], factor: f32) {
    if (factor - 1.0).abs() <= f32::EPSILON {
        return;
    }
    for g in grads.iter_mut() {
        for v in g.iter_mut() {
            *v *= factor;
        }
    }
}

pub(crate) fn insert_f64(map: &mut BTreeMap<String, JsonValue>, key: &str, val: f64) {
    if val.is_finite() {
        map.insert(key.to_string(), JsonValue::Number(val));
    } else {
        map.insert(key.to_string(), JsonValue::Null);
    }
}

pub(crate) fn insert_str(map: &mut BTreeMap<String, JsonValue>, key: &str, val: &str) {
    map.insert(key.to_string(), JsonValue::String(val.to_string()));
}

pub(crate) fn insert_usize(map: &mut BTreeMap<String, JsonValue>, key: &str, val: usize) {
    map.insert(key.to_string(), JsonValue::Number(val as f64));
}

pub(crate) fn should_log_step(step: usize, total_steps: usize, log_every: usize) -> bool {
    log_every > 0 && (step == 1 || step % log_every == 0 || step == total_steps)
}

pub(crate) fn parse_state_usize(state: &JsonValue, key: &str, default_val: usize) -> usize {
    match state.get(key) {
        Some(JsonValue::Number(n)) if n.is_finite() && *n >= 0.0 => n.round() as usize,
        _ => default_val,
    }
}

pub(crate) fn parse_state_f64(state: &JsonValue, key: &str, default_val: f64) -> f64 {
    match state.get(key) {
        Some(JsonValue::Number(n)) if n.is_finite() => *n,
        _ => default_val,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_masked_unfreeze_tracks_per_param_steps_and_safetensors_roundtrip() {
        let mut p_bridge = vec![1.0f32, -0.5];
        let mut p_frozen = vec![0.5f32, -1.0];
        let g_bridge = vec![0.2f32, -0.1];
        let g_frozen = vec![0.3f32, -0.2];
        let meta = vec![
            ParamGroupMeta {
                lr_scale: 1.0,
                weight_decay: 0.1,
            },
            ParamGroupMeta {
                lr_scale: 1.0,
                weight_decay: 0.1,
            },
        ];
        let mut state = AdamWState::new(&[p_bridge.as_slice(), p_frozen.as_slice()], meta.clone());
        let frozen_init = p_frozen.clone();

        // Simulate 3 Stage 3a warmup steps where only bridge param (index 0) is active.
        for _ in 0..3 {
            let mut gb = g_bridge.clone();
            let mut gf = g_frozen.clone();
            let mut params = [p_bridge.as_mut_slice(), p_frozen.as_mut_slice()];
            let mut grads = [gb.as_mut_slice(), gf.as_mut_slice()];
            step_optimizer_masked(
                &mut params,
                &mut grads,
                &[true, false],
                &mut state,
                1.0,
                1e-2,
                10.0,
            )
            .unwrap();
        }
        assert_eq!(state.step, 3);
        assert_eq!(state.steps, vec![3, 0]);
        assert_eq!(p_frozen, frozen_init);
        assert!(state.m[1].iter().all(|&v| v == 0.0));
        assert!(state.v[1].iter().all(|&v| v == 0.0));

        // Roundtrip optimizer state with __meta__.steps preserved.
        let names = ["bridge.weight", "backbone.weight"];
        let lens = [2usize, 2usize];
        let saved = adamw_state_to_safetensors(&state, &names).unwrap();
        assert!(saved.contains_key(OPT_META_STEP_KEY));
        assert!(saved.contains_key(OPT_META_STEPS_KEY));
        let mut reloaded =
            load_adamw_state_from_safetensors(&saved, &names, meta.clone(), &lens).unwrap();
        assert_eq!(reloaded.step, 3);
        assert_eq!(reloaded.steps, vec![3, 0]);

        // Legacy checkpoint without __meta__.steps falls back to vec![step; n].
        let mut legacy = saved;
        legacy.remove(OPT_META_STEPS_KEY);
        let legacy_loaded =
            load_adamw_state_from_safetensors(&legacy, &names, meta.clone(), &lens).unwrap();
        assert_eq!(legacy_loaded.step, 3);
        assert_eq!(legacy_loaded.steps, vec![3, 3]);

        // Unfreeze on step 4: frozen param must update using t = 1 (matching a fresh AdamWState).
        let mut ref_frozen = frozen_init.clone();
        let mut ref_state = AdamWState::new(&[ref_frozen.as_slice()], vec![meta[1]]);
        {
            let mut rf_p = [ref_frozen.as_mut_slice()];
            let rf_g = [g_frozen.as_slice()];
            adamw_step(&mut rf_p, &rf_g, &mut ref_state, 1.0, 1e-2);
        }
        {
            let mut gb = g_bridge.clone();
            let mut gf = g_frozen.clone();
            let mut params = [p_bridge.as_mut_slice(), p_frozen.as_mut_slice()];
            let mut grads = [gb.as_mut_slice(), gf.as_mut_slice()];
            step_optimizer_masked(
                &mut params,
                &mut grads,
                &[true, true],
                &mut reloaded,
                1.0,
                1e-2,
                10.0,
            )
            .unwrap();
        }
        assert_eq!(reloaded.step, 4);
        assert_eq!(reloaded.steps, vec![4, 1]);
        assert_eq!(p_frozen, ref_frozen);
    }
}
