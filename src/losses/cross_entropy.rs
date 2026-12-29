pub const IGNORE_INDEX: i32 = -100;

/// Numerically stable chunked cross-entropy with optional label smoothing and `ignore_index = -100`.
///
/// Mirrors PyTorch `F.cross_entropy(logits, targets, ignore_index=-100, label_smoothing=s)`:
/// `loss_i = (1 - s) * (-log_softmax[y_i]) + s * mean_v(-log_softmax[v])`.
/// Returns `(mean_loss, valid_count, d_logits)`. When `valid_count == 0`, returns `(0.0, 0, zeros)`.
pub fn chunked_cross_entropy_fwd_bwd(
    logits: &[f32],
    targets: &[i32],
    vocab_size: usize,
    label_smoothing: f32,
    chunk_tokens: usize,
) -> (f32, usize, Vec<f32>) {
    let n_tokens = targets.len();
    assert_eq!(
        logits.len(),
        n_tokens * vocab_size,
        "chunked_cross_entropy_fwd_bwd: logits.len() {} != n_tokens ({n_tokens}) * vocab_size ({vocab_size})",
        logits.len()
    );
    assert!(
        label_smoothing.is_finite() && (0.0..=1.0).contains(&label_smoothing),
        "chunked_cross_entropy_fwd_bwd: label_smoothing must be in [0, 1], got {label_smoothing}"
    );

    let mut d_logits = vec![0.0f32; logits.len()];
    if n_tokens == 0 || vocab_size == 0 {
        return (0.0, 0, d_logits);
    }

    let mut valid_count = 0usize;
    for (t, &tgt) in targets.iter().enumerate() {
        if tgt == IGNORE_INDEX {
            continue;
        }
        assert!(
            tgt >= 0 && (tgt as usize) < vocab_size,
            "chunked_cross_entropy_fwd_bwd: target[{t}]={tgt} out of bounds for vocab_size={vocab_size}"
        );
        valid_count += 1;
    }
    if valid_count == 0 {
        return (0.0, 0, d_logits);
    }

    let chunk = chunk_tokens.max(1);
    let ls = label_smoothing as f64;
    let one_minus_ls = 1.0 - ls;
    let inv_v = 1.0 / (vocab_size as f64);
    let ls_over_v = ls * inv_v;
    let inv_valid = 1.0 / (valid_count as f64);

    let mut probs = vec![0.0f64; vocab_size];
    let mut loss_sum = 0.0f64;

    let mut start = 0usize;
    while start < n_tokens {
        let end = (start + chunk).min(n_tokens);
        for (t, &tgt) in targets.iter().enumerate().take(end).skip(start) {
            if tgt == IGNORE_INDEX {
                continue;
            }
            let y = tgt as usize;
            let off = t * vocab_size;
            let row = &logits[off..off + vocab_size];

            let mut max_val = f64::NEG_INFINITY;
            for &v in row {
                let vf = v as f64;
                if vf > max_val {
                    max_val = vf;
                }
            }

            let mut sum_exp = 0.0f64;
            let mut shifted_sum = 0.0f64;
            for (v, &val) in row.iter().enumerate() {
                let shifted = (val as f64) - max_val;
                shifted_sum += shifted;
                let e = shifted.exp();
                probs[v] = e;
                sum_exp += e;
            }

            let log_sum_exp = sum_exp.ln();
            let inv_sum_exp = 1.0 / sum_exp;
            let nll_target = log_sum_exp - ((row[y] as f64) - max_val);
            let smooth_nll = log_sum_exp - (shifted_sum * inv_v);
            loss_sum += one_minus_ls * nll_target + ls * smooth_nll;

            let grad_row = &mut d_logits[off..off + vocab_size];
            for v in 0..vocab_size {
                let pv = probs[v] * inv_sum_exp;
                let qv = if v == y {
                    one_minus_ls + ls_over_v
                } else {
                    ls_over_v
                };
                grad_row[v] = ((pv - qv) * inv_valid) as f32;
            }
        }
        start = end;
    }

    ((loss_sum * inv_valid) as f32, valid_count, d_logits)
}
