const DEFAULT_POOL_NORM_EPS: f64 = 1e-6;
const INFONCE_NORM_EPS: f64 = 1e-12;

/// Variable-length `F.adaptive_avg_pool1d` over padded `[B, max_len, D]`, followed by
/// per-chunk L2 normalization (`eps = 1e-6`, matching `ModelConfig.norm_eps`).
///
/// Bin boundaries match PyTorch exactly:
/// `start = (k * L) / M`, `end = ((k + 1) * L + M - 1) / M`.
/// Padded tokens at indices `>= ans_lens[b]` are never read.
pub fn adaptive_avg_pool1d_varlen_fwd(
    z_ans: &[f32],
    ans_lens: &[usize],
    m_steps: usize,
    dim: usize,
) -> Vec<f32> {
    let b = ans_lens.len();
    if b == 0 || m_steps == 0 || dim == 0 {
        return Vec::new();
    }
    let stride = b * dim;
    assert_eq!(
        z_ans.len() % stride,
        0,
        "adaptive_avg_pool1d_varlen_fwd: z_ans.len() {} not divisible by B*D ({stride})",
        z_ans.len()
    );
    let max_len = z_ans.len() / stride;

    let mut out = vec![0.0f32; b * m_steps * dim];
    let mut chunk = vec![0.0f64; dim];

    for (bi, &seq_len) in ans_lens.iter().enumerate() {
        assert!(
            seq_len <= max_len,
            "adaptive_avg_pool1d_varlen_fwd: ans_lens[{bi}]={seq_len} > max_len={max_len}"
        );
        if seq_len == 0 {
            continue;
        }
        let batch_in_off = bi * max_len * dim;
        let batch_out_off = bi * m_steps * dim;
        for k in 0..m_steps {
            let start = (k * seq_len) / m_steps;
            let end = ((k + 1) * seq_len).div_ceil(m_steps).min(seq_len);
            let count = end - start;
            if count == 0 {
                continue;
            }
            chunk.fill(0.0);
            for t in start..end {
                let row_off = batch_in_off + t * dim;
                for j in 0..dim {
                    chunk[j] += z_ans[row_off + j] as f64;
                }
            }
            let inv_count = 1.0 / (count as f64);
            let mut sq_sum = 0.0f64;
            for v in &mut chunk {
                *v *= inv_count;
                sq_sum += *v * *v;
            }
            let inv_norm = 1.0 / sq_sum.sqrt().max(DEFAULT_POOL_NORM_EPS);
            let out_off = batch_out_off + k * dim;
            for j in 0..dim {
                out[out_off + j] = (chunk[j] * inv_norm) as f32;
            }
        }
    }

    out
}

/// Symmetric-target InfoNCE loss over mean-pooled L2-normalized latent sequences `[B, M, D]`.
///
/// Mirrors `jepa_lab.model.reasoner.JEPASSTHarness.compute_answer_align_loss`:
/// - `q_emb = normalize(mean_m(p_rollout), eps=1e-12)`
/// - `a_emb = normalize(mean_m(z_chunks), eps=1e-12)`
/// - `logits = (q_emb @ a_emb^T) / temp`
/// - `loss = cross_entropy(logits, arange(B))`
///
/// Returns `(0.0, zeros)` when `b < 2`.
pub fn infonce_fwd_bwd(
    p_rollout: &[f32],
    z_chunks: &[f32],
    b: usize,
    m: usize,
    d: usize,
    temp: f32,
) -> (f32, Vec<f32>) {
    let total = b * m * d;
    assert_eq!(
        p_rollout.len(),
        total,
        "infonce_fwd_bwd: p_rollout.len() {} != b*m*d ({total})",
        p_rollout.len()
    );
    assert_eq!(
        z_chunks.len(),
        total,
        "infonce_fwd_bwd: z_chunks.len() {} != b*m*d ({total})",
        z_chunks.len()
    );
    if b < 2 || m == 0 || d == 0 {
        return (0.0, vec![0.0; total]);
    }
    assert!(
        temp.is_finite() && temp > 0.0,
        "infonce_fwd_bwd: temp must be finite and > 0, got {temp}"
    );

    let inv_m = 1.0 / (m as f64);
    let mut q_emb = vec![0.0f64; b * d];
    let mut q_norms = vec![0.0f64; b];
    let mut a_emb = vec![0.0f64; b * d];

    for (i, q_norm_slot) in q_norms.iter_mut().enumerate().take(b) {
        let out_off = i * d;
        for s in 0..m {
            let in_off = (i * m + s) * d;
            for j in 0..d {
                q_emb[out_off + j] += p_rollout[in_off + j] as f64;
                a_emb[out_off + j] += z_chunks[in_off + j] as f64;
            }
        }
        let mut q_sq = 0.0f64;
        let mut a_sq = 0.0f64;
        for j in 0..d {
            let qv = q_emb[out_off + j] * inv_m;
            let av = a_emb[out_off + j] * inv_m;
            q_emb[out_off + j] = qv;
            a_emb[out_off + j] = av;
            q_sq += qv * qv;
            a_sq += av * av;
        }
        let qn = q_sq.sqrt();
        let an = a_sq.sqrt();
        *q_norm_slot = qn;
        let inv_qn = 1.0 / qn.max(INFONCE_NORM_EPS);
        let inv_an = 1.0 / an.max(INFONCE_NORM_EPS);
        for j in 0..d {
            q_emb[out_off + j] *= inv_qn;
            a_emb[out_off + j] *= inv_an;
        }
    }

    let inv_temp = 1.0 / (temp as f64);
    let inv_b = 1.0 / (b as f64);
    let mut logits = vec![0.0f64; b];
    let mut probs = vec![0.0f64; b];
    let mut d_qemb = vec![0.0f64; d];
    let mut d_p_rollout = vec![0.0f32; total];
    let mut loss_sum = 0.0f64;

    for i in 0..b {
        let q_row = &q_emb[i * d..(i + 1) * d];
        let mut max_logit = f64::NEG_INFINITY;
        for c in 0..b {
            let a_row = &a_emb[c * d..(c + 1) * d];
            let mut dot = 0.0f64;
            for j in 0..d {
                dot += q_row[j] * a_row[j];
            }
            let lc = dot * inv_temp;
            logits[c] = lc;
            if lc > max_logit {
                max_logit = lc;
            }
        }

        let mut sum_exp = 0.0f64;
        for c in 0..b {
            let e = (logits[c] - max_logit).exp();
            probs[c] = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp;
        for p in &mut probs {
            *p *= inv_sum;
        }
        loss_sum += -(logits[i] - max_logit - sum_exp.ln());

        // d_qemb[i] = (1 / temp) * sum_c d_logits[i, c] * a_emb[c]
        d_qemb.fill(0.0);
        for c in 0..b {
            let target = if c == i { 1.0 } else { 0.0 };
            let d_logit = inv_b * (probs[c] - target) * inv_temp;
            let a_row = &a_emb[c * d..(c + 1) * d];
            for j in 0..d {
                d_qemb[j] += d_logit * a_row[j];
            }
        }

        // Backprop through L2 normalize and mean over M.
        let qn = q_norms[i];
        let (inv_scale, dot_gq) = if qn > INFONCE_NORM_EPS {
            let mut dg = 0.0f64;
            for j in 0..d {
                dg += d_qemb[j] * q_row[j];
            }
            (inv_m / qn, dg)
        } else {
            (inv_m / INFONCE_NORM_EPS, 0.0)
        };
        for j in 0..d {
            let g_j = ((d_qemb[j] - dot_gq * q_row[j]) * inv_scale) as f32;
            for s in 0..m {
                d_p_rollout[(i * m + s) * d + j] = g_j;
            }
        }
    }

    ((loss_sum * inv_b) as f32, d_p_rollout)
}
