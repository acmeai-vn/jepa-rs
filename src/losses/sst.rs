use crate::backend::Tensor;

const COSINE_EPS: f64 = 1e-8;

/// Scaled cosine Self-Supervised Training loss with optional per-row mask.
///
/// Mirrors `F.cosine_similarity(pred.float(), tgt.float(), dim=-1, eps=1e-8)`
/// and `loss = (k * (1.0 - cos)).mean()` over valid rows.
/// Returns `(loss, mean_cos, d_pred)`.
pub fn cosine_sst_fwd_bwd(
    pred: &Tensor,
    tgt: &Tensor,
    valid_mask: Option<&[bool]>,
    k: f32,
) -> (f32, f32, Tensor) {
    assert_eq!(
        pred.shape, tgt.shape,
        "cosine_sst_fwd_bwd: shape mismatch pred={:?} tgt={:?}",
        pred.shape, tgt.shape
    );
    let dim = match pred.shape.last().copied() {
        Some(d) if d > 0 => d,
        _ => {
            return (
                0.0,
                0.0,
                Tensor {
                    shape: pred.shape.clone(),
                    data: vec![0.0; pred.data.len()],
                },
            );
        }
    };
    let rows = pred.data.len() / dim;
    if let Some(mask) = valid_mask {
        assert_eq!(
            mask.len(),
            rows,
            "cosine_sst_fwd_bwd: valid_mask len {} != rows {rows}",
            mask.len()
        );
    }

    let valid_count = match valid_mask {
        Some(mask) => mask.iter().filter(|&&v| v).count(),
        None => rows,
    };
    let mut d_pred = vec![0.0f32; pred.data.len()];
    if valid_count == 0 {
        return (
            0.0,
            0.0,
            Tensor {
                shape: pred.shape.clone(),
                data: d_pred,
            },
        );
    }

    let k_f64 = k as f64;
    let inv_valid = 1.0 / (valid_count as f64);
    let scale = -k_f64 * inv_valid;
    let mut cos_sum = 0.0f64;

    for r in 0..rows {
        if let Some(mask) = valid_mask {
            if !mask[r] {
                continue;
            }
        }
        let off = r * dim;
        let x = &pred.data[off..off + dim];
        let y = &tgt.data[off..off + dim];

        let mut w12 = 0.0f64;
        let mut w1 = 0.0f64;
        let mut w2 = 0.0f64;
        for j in 0..dim {
            let xj = x[j] as f64;
            let yj = y[j] as f64;
            w12 += xj * yj;
            w1 += xj * xj;
            w2 += yj * yj;
        }

        let prod_sq = w1 * w2;
        let eps_sq = COSINE_EPS * COSINE_EPS;
        let grad_out = &mut d_pred[off..off + dim];
        if prod_sq > eps_sq {
            let denom = prod_sq.sqrt();
            let inv_denom = 1.0 / denom;
            let cos = w12 * inv_denom;
            cos_sum += cos;
            let cos_over_w1 = cos / w1;
            for j in 0..dim {
                let xj = x[j] as f64;
                let yj = y[j] as f64;
                grad_out[j] = (scale * (yj * inv_denom - xj * cos_over_w1)) as f32;
            }
        } else {
            let inv_eps = 1.0 / COSINE_EPS;
            let cos = w12 * inv_eps;
            cos_sum += cos;
            for j in 0..dim {
                let yj = y[j] as f64;
                grad_out[j] = (scale * yj * inv_eps) as f32;
            }
        }
    }

    let mean_cos = cos_sum * inv_valid;
    let loss = k_f64 * (1.0 - mean_cos);
    (
        loss as f32,
        mean_cos as f32,
        Tensor {
            shape: pred.shape.clone(),
            data: d_pred,
        },
    )
}

/// Phase 3b LoRA latent anchor loss: `mean(1.0 - cosine_similarity(latents, z_ref, dim=-1))`.
pub fn latent_anchor_fwd_bwd(latents: &Tensor, z_ref: &Tensor) -> (f32, Tensor) {
    let (loss, _mean_cos, d_latents) = cosine_sst_fwd_bwd(latents, z_ref, None, 1.0);
    (loss, d_latents)
}
