/// Numerically stable masked binary cross-entropy with logits.
///
/// Computes `max(x, 0) - x * y + log1p(exp(-abs(x)))` over active positions
/// (where `mask` is `None` or `mask[i] != 0`), scaled by `loss_scale / active_count`.
/// Returns `(weighted_mean_loss, d_logits)`. When `active_count == 0`, returns `(0.0, zeros)`.
pub fn bce_with_logits_masked_fwd_bwd(
    logits: &[f32],
    targets: &[f32],
    mask: Option<&[u8]>,
    loss_scale: f32,
) -> (f32, Vec<f32>) {
    assert_eq!(
        logits.len(),
        targets.len(),
        "bce_with_logits_masked_fwd_bwd: logits len {} != targets len {}",
        logits.len(),
        targets.len()
    );
    if let Some(m) = mask {
        assert_eq!(
            m.len(),
            logits.len(),
            "bce_with_logits_masked_fwd_bwd: mask len {} != logits len {}",
            m.len(),
            logits.len()
        );
    }

    let n = logits.len();
    let active_count = match mask {
        Some(m) => m.iter().filter(|&&v| v != 0).count(),
        None => n,
    };
    let mut d_logits = vec![0.0f32; n];
    if active_count == 0 {
        return (0.0, d_logits);
    }

    let scale = (loss_scale as f64) / (active_count as f64);
    let mut loss_sum = 0.0f64;

    for i in 0..n {
        if let Some(m) = mask {
            if m[i] == 0 {
                continue;
            }
        }
        let x = logits[i] as f64;
        let y = targets[i] as f64;
        loss_sum += x.max(0.0) - x * y + (-x.abs()).exp().ln_1p();
        let sig = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        };
        d_logits[i] = ((sig - y) * scale) as f32;
    }

    ((loss_sum * scale) as f32, d_logits)
}

/// Numerically stable masked softmax cross-entropy over small class heads.
///
/// Rows with `labels[r] == ignore_label` are skipped.
/// Returns `(weighted_mean_loss, valid_count, d_logits)`.
/// When `valid_count == 0` or `classes == 0`, returns `(0.0, 0, zeros)`.
pub fn small_ce_masked_fwd_bwd(
    logits: &[f32],
    labels: &[u16],
    rows: usize,
    classes: usize,
    ignore_label: u16,
    loss_scale: f32,
) -> (f32, usize, Vec<f32>) {
    assert_eq!(
        logits.len(),
        rows * classes,
        "small_ce_masked_fwd_bwd: logits len {} != {rows} * {classes}",
        logits.len()
    );
    assert_eq!(
        labels.len(),
        rows,
        "small_ce_masked_fwd_bwd: labels len {} != rows {rows}",
        labels.len()
    );

    let mut d_logits = vec![0.0f32; logits.len()];
    if rows == 0 || classes == 0 {
        return (0.0, 0, d_logits);
    }

    let valid_count = labels.iter().filter(|&&lbl| lbl != ignore_label).count();
    if valid_count == 0 {
        return (0.0, 0, d_logits);
    }

    let scale = (loss_scale as f64) / (valid_count as f64);
    let mut loss_sum = 0.0f64;

    for (r, &lbl) in labels.iter().enumerate() {
        if lbl == ignore_label {
            continue;
        }
        let target = lbl as usize;
        assert!(
            target < classes,
            "small_ce_masked_fwd_bwd: row {r} label {target} >= classes {classes}"
        );

        let off = r * classes;
        let row = &logits[off..off + classes];
        let mut row_max = f64::NEG_INFINITY;
        for &v in row {
            let vf = v as f64;
            if vf > row_max {
                row_max = vf;
            }
        }
        let mut sum_exp = 0.0f64;
        for &v in row {
            sum_exp += ((v as f64) - row_max).exp();
        }
        let lse = row_max + sum_exp.ln();
        loss_sum += lse - (row[target] as f64);

        for c in 0..classes {
            let prob = ((row[c] as f64) - lse).exp();
            let grad = if c == target { prob - 1.0 } else { prob };
            d_logits[off + c] = (grad * scale) as f32;
        }
    }

    ((loss_sum * scale) as f32, valid_count, d_logits)
}
