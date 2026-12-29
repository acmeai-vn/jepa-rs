use crate::backend::{Backend, checked_numel};
use crate::error::{AppError, Result};
use crate::rng::ChaCha20Rng;

/// Pure-Rust FP32 reference backend with f64 accumulation for reductions/softmax/norms.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

#[inline]
fn check_len(name: &str, got: usize, expected: usize) -> Result<()> {
    if got != expected {
        return Err(AppError::ShapeMismatch {
            name: name.to_string(),
            expected: vec![expected],
            got: vec![got],
        });
    }
    Ok(())
}

#[inline]
fn check_eps(name: &str, eps: f32) -> Result<()> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(AppError::InvalidInput(format!(
            "{name}: eps must be finite and > 0, got {eps}"
        )));
    }
    Ok(())
}

#[inline]
fn check_dropout_p(name: &str, p: f32) -> Result<()> {
    if !p.is_finite() || !(0.0..1.0).contains(&p) {
        return Err(AppError::InvalidInput(format!(
            "{name}: dropout probability p must be in [0, 1), got {p}"
        )));
    }
    Ok(())
}

#[inline]
fn silu_and_sigmoid(g: f64) -> (f64, f64) {
    let s = if g >= 0.0 {
        1.0 / (1.0 + (-g).exp())
    } else {
        let e = g.exp();
        e / (1.0 + e)
    };
    (g * s, s)
}

#[allow(clippy::too_many_arguments)]
fn rope_inplace_impl(
    x: &mut [f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    pos_offsets: &[usize],
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
    inverse: bool,
) -> Result<()> {
    if hd == 0 || hd % 2 != 0 {
        return Err(AppError::InvalidInput(format!(
            "rope_inplace: head_dim must be positive and even, got {hd}"
        )));
    }
    let x_len = checked_numel(&[b, h, t, hd])?;
    check_len("rope_inplace.x", x.len(), x_len)?;
    check_len("rope_inplace.pos_offsets", pos_offsets.len(), b)?;
    check_len("rope_inplace.sin_tab", sin_tab.len(), cos_tab.len())?;
    if cos_tab.len() % hd != 0 {
        return Err(AppError::InvalidInput(format!(
            "rope_inplace: cos_tab length {} is not divisible by head_dim {hd}",
            cos_tab.len()
        )));
    }
    let max_len = cos_tab.len() / hd;
    for (bi, &off) in pos_offsets.iter().enumerate() {
        let end = off.checked_add(t).ok_or_else(|| {
            AppError::InvalidInput(format!("rope_inplace: position overflow for batch {bi}"))
        })?;
        if end > max_len {
            return Err(AppError::InvalidInput(format!(
                "rope_inplace: batch {bi} requires pos up to {end}, table max_len is {max_len}"
            )));
        }
    }

    let half = hd / 2;
    for (bi, &off) in pos_offsets.iter().enumerate() {
        for hi in 0..h {
            for ti in 0..t {
                let pos = off + ti;
                let tab_off = pos * hd;
                let base = ((bi * h + hi) * t + ti) * hd;
                for i in 0..half {
                    let x1 = x[base + i];
                    let x2 = x[base + half + i];
                    let c = cos_tab[tab_off + i];
                    let s_raw = sin_tab[tab_off + i];
                    let s = if inverse { -s_raw } else { s_raw };
                    x[base + i] = x1 * c - x2 * s;
                    x[base + half + i] = x2 * c + x1 * s;
                }
            }
        }
    }
    Ok(())
}

fn validate_valid_lens(name: &str, valid_lens: Option<&[usize]>, b: usize, t: usize) -> Result<()> {
    if let Some(vl) = valid_lens {
        check_len(name, vl.len(), b)?;
        for (bi, &len) in vl.iter().enumerate() {
            if len > t {
                return Err(AppError::InvalidInput(format!(
                    "{name}: valid_lens[{bi}]={len} exceeds sequence length t={t}"
                )));
            }
        }
    }
    Ok(())
}

impl Backend for CpuBackend {
    fn gemm_fwd(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<()> {
        let a_len = checked_numel(&[m, k])?;
        let b_len = checked_numel(&[k, n])?;
        let out_len = checked_numel(&[m, n])?;
        check_len("gemm_fwd.a", a.len(), a_len)?;
        check_len("gemm_fwd.b", b.len(), b_len)?;
        check_len("gemm_fwd.out", out.len(), out_len)?;

        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    let av = if trans_a { a[p * m + i] } else { a[i * k + p] };
                    let bv = if trans_b { b[j * k + p] } else { b[p * n + j] };
                    acc += av as f64 * bv as f64;
                }
                out[i * n + j] = acc as f32;
            }
        }
        Ok(())
    }

    fn embedding_fwd(&self, w: &[f32], ids: &[u32], dim: usize, out: &mut [f32]) -> Result<()> {
        if dim == 0 {
            return Err(AppError::InvalidInput(
                "embedding_fwd: dim must be > 0".to_string(),
            ));
        }
        if w.len() % dim != 0 {
            return Err(AppError::InvalidInput(format!(
                "embedding_fwd: weight len {} is not divisible by dim {dim}",
                w.len()
            )));
        }
        let vocab_size = w.len() / dim;
        let out_len = checked_numel(&[ids.len(), dim])?;
        check_len("embedding_fwd.out", out.len(), out_len)?;

        for (t, &id) in ids.iter().enumerate() {
            let idx = id as usize;
            if idx >= vocab_size {
                return Err(AppError::InvalidInput(format!(
                    "embedding_fwd: token id {idx} out of range for vocab_size {vocab_size}"
                )));
            }
            let src = idx * dim;
            let dst = t * dim;
            out[dst..dst + dim].copy_from_slice(&w[src..src + dim]);
        }
        Ok(())
    }

    fn embedding_bwd(&self, d_out: &[f32], ids: &[u32], dim: usize, d_w: &mut [f32]) -> Result<()> {
        if dim == 0 {
            return Err(AppError::InvalidInput(
                "embedding_bwd: dim must be > 0".to_string(),
            ));
        }
        if d_w.len() % dim != 0 {
            return Err(AppError::InvalidInput(format!(
                "embedding_bwd: d_w len {} is not divisible by dim {dim}",
                d_w.len()
            )));
        }
        let vocab_size = d_w.len() / dim;
        let d_out_len = checked_numel(&[ids.len(), dim])?;
        check_len("embedding_bwd.d_out", d_out.len(), d_out_len)?;

        for (t, &id) in ids.iter().enumerate() {
            let idx = id as usize;
            if idx >= vocab_size {
                return Err(AppError::InvalidInput(format!(
                    "embedding_bwd: token id {idx} out of range for vocab_size {vocab_size}"
                )));
            }
            let src = t * dim;
            let dst = idx * dim;
            for j in 0..dim {
                d_w[dst + j] += d_out[src + j];
            }
        }
        Ok(())
    }

    fn rmsnorm_fwd(
        &self,
        x: &[f32],
        w: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut [f32],
        inv_rms: &mut [f32],
    ) -> Result<()> {
        if rows > 0 && dim == 0 {
            return Err(AppError::InvalidInput(
                "rmsnorm_fwd: dim must be > 0 when rows > 0".to_string(),
            ));
        }
        check_eps("rmsnorm_fwd", eps)?;
        let n = checked_numel(&[rows, dim])?;
        check_len("rmsnorm_fwd.x", x.len(), n)?;
        check_len("rmsnorm_fwd.w", w.len(), dim)?;
        check_len("rmsnorm_fwd.out", out.len(), n)?;
        check_len("rmsnorm_fwd.inv_rms", inv_rms.len(), rows)?;

        let eps_f64 = eps as f64;
        for (r, inv_slot) in inv_rms.iter_mut().enumerate().take(rows) {
            let off = r * dim;
            let mut sum_sq = 0.0f64;
            for j in 0..dim {
                let v = x[off + j] as f64;
                sum_sq += v * v;
            }
            let inv = 1.0 / (sum_sq / dim as f64 + eps_f64).sqrt();
            *inv_slot = inv as f32;
            for j in 0..dim {
                out[off + j] = (x[off + j] as f64 * inv * w[j] as f64) as f32;
            }
        }
        Ok(())
    }

    fn rmsnorm_bwd(
        &self,
        d_out: &[f32],
        x: &[f32],
        w: &[f32],
        inv_rms: &[f32],
        rows: usize,
        dim: usize,
        d_x: &mut [f32],
        d_w: &mut [f32],
    ) -> Result<()> {
        if rows > 0 && dim == 0 {
            return Err(AppError::InvalidInput(
                "rmsnorm_bwd: dim must be > 0 when rows > 0".to_string(),
            ));
        }
        let n = checked_numel(&[rows, dim])?;
        check_len("rmsnorm_bwd.d_out", d_out.len(), n)?;
        check_len("rmsnorm_bwd.x", x.len(), n)?;
        check_len("rmsnorm_bwd.w", w.len(), dim)?;
        check_len("rmsnorm_bwd.inv_rms", inv_rms.len(), rows)?;
        check_len("rmsnorm_bwd.d_x", d_x.len(), n)?;
        check_len("rmsnorm_bwd.d_w", d_w.len(), dim)?;

        let mut dw_acc = vec![0.0f64; dim];
        for (r, &inv_val) in inv_rms.iter().enumerate().take(rows) {
            let off = r * dim;
            let inv = inv_val as f64;
            let mut mean_g_xhat = 0.0f64;
            for j in 0..dim {
                let x_hat = x[off + j] as f64 * inv;
                let dy = d_out[off + j] as f64;
                dw_acc[j] += dy * x_hat;
                mean_g_xhat += dy * w[j] as f64 * x_hat;
            }
            mean_g_xhat /= dim as f64;
            for j in 0..dim {
                let x_hat = x[off + j] as f64 * inv;
                let g = d_out[off + j] as f64 * w[j] as f64;
                d_x[off + j] = (inv * (g - x_hat * mean_g_xhat)) as f32;
            }
        }
        for j in 0..dim {
            d_w[j] += dw_acc[j] as f32;
        }
        Ok(())
    }

    fn l2_norm_fwd(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut [f32],
        norm: &mut [f32],
    ) -> Result<()> {
        if rows > 0 && dim == 0 {
            return Err(AppError::InvalidInput(
                "l2_norm_fwd: dim must be > 0 when rows > 0".to_string(),
            ));
        }
        check_eps("l2_norm_fwd", eps)?;
        let n = checked_numel(&[rows, dim])?;
        check_len("l2_norm_fwd.x", x.len(), n)?;
        check_len("l2_norm_fwd.out", out.len(), n)?;
        check_len("l2_norm_fwd.norm", norm.len(), rows)?;

        let eps_f64 = eps as f64;
        for (r, norm_slot) in norm.iter_mut().enumerate().take(rows) {
            let off = r * dim;
            let mut sum_sq = 0.0f64;
            for j in 0..dim {
                let v = x[off + j] as f64;
                sum_sq += v * v;
            }
            let r_norm = sum_sq.sqrt();
            *norm_slot = r_norm as f32;
            let denom = r_norm + eps_f64;
            for j in 0..dim {
                out[off + j] = (x[off + j] as f64 / denom) as f32;
            }
        }
        Ok(())
    }

    fn l2_norm_bwd(
        &self,
        d_out: &[f32],
        x: &[f32],
        norm: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        d_x: &mut [f32],
    ) -> Result<()> {
        if rows > 0 && dim == 0 {
            return Err(AppError::InvalidInput(
                "l2_norm_bwd: dim must be > 0 when rows > 0".to_string(),
            ));
        }
        check_eps("l2_norm_bwd", eps)?;
        let n = checked_numel(&[rows, dim])?;
        check_len("l2_norm_bwd.d_out", d_out.len(), n)?;
        check_len("l2_norm_bwd.x", x.len(), n)?;
        check_len("l2_norm_bwd.norm", norm.len(), rows)?;
        check_len("l2_norm_bwd.d_x", d_x.len(), n)?;

        let eps_f64 = eps as f64;
        for (r, &norm_val) in norm.iter().enumerate().take(rows) {
            let off = r * dim;
            let r_norm = norm_val as f64;
            if r_norm == 0.0 {
                for j in 0..dim {
                    d_x[off + j] = (d_out[off + j] as f64 / eps_f64) as f32;
                }
                continue;
            }
            let denom = r_norm + eps_f64;
            let mut dot_y = 0.0f64;
            for j in 0..dim {
                let y = x[off + j] as f64 / denom;
                dot_y += d_out[off + j] as f64 * y;
            }
            for j in 0..dim {
                let unit_dir = x[off + j] as f64 / r_norm;
                d_x[off + j] = ((d_out[off + j] as f64 - dot_y * unit_dir) / denom) as f32;
            }
        }
        Ok(())
    }

    fn hybridnorm_fwd(
        &self,
        x: &[f32],
        w: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut [f32],
        rms_out: &mut [f32],
        inv_rms: &mut [f32],
        l2_norm: &mut [f32],
    ) -> Result<()> {
        self.rmsnorm_fwd(x, w, rows, dim, eps, rms_out, inv_rms)?;
        self.l2_norm_fwd(rms_out, rows, dim, eps, out, l2_norm)
    }

    fn hybridnorm_bwd(
        &self,
        d_out: &[f32],
        x: &[f32],
        w: &[f32],
        rms_out: &[f32],
        inv_rms: &[f32],
        l2_norm: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        d_x: &mut [f32],
        d_w: &mut [f32],
    ) -> Result<()> {
        let n = checked_numel(&[rows, dim])?;
        let mut d_rms = vec![0.0f32; n];
        self.l2_norm_bwd(d_out, rms_out, l2_norm, rows, dim, eps, &mut d_rms)?;
        self.rmsnorm_bwd(&d_rms, x, w, inv_rms, rows, dim, d_x, d_w)
    }

    fn rope_inplace_fwd(
        &self,
        x: &mut [f32],
        cos_tab: &[f32],
        sin_tab: &[f32],
        pos_offsets: &[usize],
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
    ) -> Result<()> {
        rope_inplace_impl(x, cos_tab, sin_tab, pos_offsets, b, t, h, hd, false)
    }

    fn rope_inplace_bwd(
        &self,
        x: &mut [f32],
        cos_tab: &[f32],
        sin_tab: &[f32],
        pos_offsets: &[usize],
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
    ) -> Result<()> {
        rope_inplace_impl(x, cos_tab, sin_tab, pos_offsets, b, t, h, hd, true)
    }

    fn swiglu_fwd(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
        check_len("swiglu_fwd.up", up.len(), gate.len())?;
        check_len("swiglu_fwd.out", out.len(), gate.len())?;
        for i in 0..gate.len() {
            let (silu, _) = silu_and_sigmoid(gate[i] as f64);
            out[i] = (silu * up[i] as f64) as f32;
        }
        Ok(())
    }

    fn swiglu_bwd(
        &self,
        d_out: &[f32],
        gate: &[f32],
        up: &[f32],
        d_gate: &mut [f32],
        d_up: &mut [f32],
    ) -> Result<()> {
        let n = gate.len();
        check_len("swiglu_bwd.d_out", d_out.len(), n)?;
        check_len("swiglu_bwd.up", up.len(), n)?;
        check_len("swiglu_bwd.d_gate", d_gate.len(), n)?;
        check_len("swiglu_bwd.d_up", d_up.len(), n)?;
        for i in 0..n {
            let g = gate[i] as f64;
            let u = up[i] as f64;
            let dy = d_out[i] as f64;
            let (silu, s) = silu_and_sigmoid(g);
            let silu_prime = s * (1.0 + g * (1.0 - s));
            d_gate[i] = (dy * u * silu_prime) as f32;
            d_up[i] = (dy * silu) as f32;
        }
        Ok(())
    }

    fn dropout_fwd(
        &self,
        x: &[f32],
        p: f32,
        mask_out: &mut [u8],
        out: &mut [f32],
        rng: &mut ChaCha20Rng,
    ) -> Result<()> {
        check_dropout_p("dropout_fwd", p)?;
        check_len("dropout_fwd.mask_out", mask_out.len(), x.len())?;
        check_len("dropout_fwd.out", out.len(), x.len())?;

        if p == 0.0 {
            mask_out.fill(1);
            out.copy_from_slice(x);
            return Ok(());
        }
        let scale = (1.0f64 / (1.0 - p as f64)) as f32;
        for i in 0..x.len() {
            let keep = rng.next_f32() >= p;
            mask_out[i] = u8::from(keep);
            out[i] = if keep { x[i] * scale } else { 0.0 };
        }
        Ok(())
    }

    fn dropout_bwd(&self, d_out: &[f32], mask: &[u8], p: f32, d_x: &mut [f32]) -> Result<()> {
        check_dropout_p("dropout_bwd", p)?;
        check_len("dropout_bwd.mask", mask.len(), d_out.len())?;
        check_len("dropout_bwd.d_x", d_x.len(), d_out.len())?;

        let scale = (1.0f64 / (1.0 - p as f64)) as f32;
        for i in 0..d_out.len() {
            d_x[i] = if mask[i] != 0 { d_out[i] * scale } else { 0.0 };
        }
        Ok(())
    }

    fn attn_prefill_fwd(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        is_causal: bool,
        valid_lens: Option<&[usize]>,
        cache_cap: usize,
        mut k_cache: Option<&mut [f32]>,
        mut v_cache: Option<&mut [f32]>,
        out: &mut [f32],
        lse: &mut [f32],
    ) -> Result<()> {
        if hd == 0 {
            return Err(AppError::InvalidInput(
                "attn_prefill_fwd: head_dim must be > 0".to_string(),
            ));
        }
        let qkv_len = checked_numel(&[b, h, t, hd])?;
        let lse_len = checked_numel(&[b, h, t])?;
        check_len("attn_prefill_fwd.q", q.len(), qkv_len)?;
        check_len("attn_prefill_fwd.k", k.len(), qkv_len)?;
        check_len("attn_prefill_fwd.v", v.len(), qkv_len)?;
        check_len("attn_prefill_fwd.out", out.len(), qkv_len)?;
        check_len("attn_prefill_fwd.lse", lse.len(), lse_len)?;
        validate_valid_lens("attn_prefill_fwd.valid_lens", valid_lens, b, t)?;

        match (&mut k_cache, &mut v_cache) {
            (Some(kc), Some(vc)) => {
                if cache_cap < t {
                    return Err(AppError::InvalidInput(format!(
                        "attn_prefill_fwd: cache_cap {cache_cap} < t {t}"
                    )));
                }
                let cache_len = checked_numel(&[b, h, cache_cap, hd])?;
                check_len("attn_prefill_fwd.k_cache", kc.len(), cache_len)?;
                check_len("attn_prefill_fwd.v_cache", vc.len(), cache_len)?;
                for bi in 0..b {
                    let vlen = valid_lens.map_or(t, |vl| vl[bi]);
                    let valid_elems = vlen * hd;
                    let pad_elems = (t - vlen) * hd;
                    for hi in 0..h {
                        let src = (bi * h + hi) * t * hd;
                        let dst = (bi * h + hi) * cache_cap * hd;
                        kc[dst..dst + valid_elems].copy_from_slice(&k[src..src + valid_elems]);
                        vc[dst..dst + valid_elems].copy_from_slice(&v[src..src + valid_elems]);
                        if pad_elems > 0 {
                            kc[dst + valid_elems..dst + valid_elems + pad_elems].fill(0.0);
                            vc[dst + valid_elems..dst + valid_elems + pad_elems].fill(0.0);
                        }
                    }
                }
            }
            (None, None) => {}
            _ => {
                return Err(AppError::InvalidInput(
                    "attn_prefill_fwd: k_cache and v_cache must both be Some or both None"
                        .to_string(),
                ));
            }
        }

        let scale = 1.0 / (hd as f64).sqrt();
        let mut scores = vec![0.0f64; t];
        let mut probs = vec![0.0f64; t];

        for bi in 0..b {
            let vlen = valid_lens.map_or(t, |vl| vl[bi]);
            for hi in 0..h {
                let bh = bi * h + hi;
                let base = bh * t * hd;
                let lse_base = bh * t;
                for i in 0..t {
                    let q_off = base + i * hd;
                    if i >= vlen {
                        out[q_off..q_off + hd].fill(0.0);
                        lse[lse_base + i] = f32::NEG_INFINITY;
                        continue;
                    }
                    let key_end = if is_causal { i + 1 } else { vlen };
                    let mut m = f64::NEG_INFINITY;
                    for (j, score_slot) in scores.iter_mut().enumerate().take(key_end) {
                        let k_off = base + j * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                        }
                        let s = dot * scale;
                        *score_slot = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut denom = 0.0f64;
                    for j in 0..key_end {
                        let e = (scores[j] - m).exp();
                        probs[j] = e;
                        denom += e;
                    }
                    lse[lse_base + i] = (m + denom.ln()) as f32;
                    let inv_denom = 1.0 / denom;
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for j in 0..key_end {
                            acc += probs[j] * inv_denom * v[base + j * hd + d] as f64;
                        }
                        out[q_off + d] = acc as f32;
                    }
                }
            }
        }
        Ok(())
    }

    fn attn_prefill_bwd(
        &self,
        d_out: &[f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &[f32],
        lse: &[f32],
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        is_causal: bool,
        valid_lens: Option<&[usize]>,
        d_q: &mut [f32],
        d_k: &mut [f32],
        d_v: &mut [f32],
    ) -> Result<()> {
        if hd == 0 {
            return Err(AppError::InvalidInput(
                "attn_prefill_bwd: head_dim must be > 0".to_string(),
            ));
        }
        let qkv_len = checked_numel(&[b, h, t, hd])?;
        let lse_len = checked_numel(&[b, h, t])?;
        check_len("attn_prefill_bwd.d_out", d_out.len(), qkv_len)?;
        check_len("attn_prefill_bwd.q", q.len(), qkv_len)?;
        check_len("attn_prefill_bwd.k", k.len(), qkv_len)?;
        check_len("attn_prefill_bwd.v", v.len(), qkv_len)?;
        check_len("attn_prefill_bwd.out", out.len(), qkv_len)?;
        check_len("attn_prefill_bwd.lse", lse.len(), lse_len)?;
        check_len("attn_prefill_bwd.d_q", d_q.len(), qkv_len)?;
        check_len("attn_prefill_bwd.d_k", d_k.len(), qkv_len)?;
        check_len("attn_prefill_bwd.d_v", d_v.len(), qkv_len)?;
        validate_valid_lens("attn_prefill_bwd.valid_lens", valid_lens, b, t)?;

        let scale = 1.0 / (hd as f64).sqrt();
        let mut dq_row = vec![0.0f64; hd];
        let mut dk_acc = vec![0.0f64; t * hd];
        let mut dv_acc = vec![0.0f64; t * hd];

        for bi in 0..b {
            let vlen = valid_lens.map_or(t, |vl| vl[bi]);
            for hi in 0..h {
                let bh = bi * h + hi;
                let base = bh * t * hd;
                let lse_base = bh * t;
                dk_acc[..vlen * hd].fill(0.0);
                dv_acc[..vlen * hd].fill(0.0);

                for i in 0..t {
                    let q_off = base + i * hd;
                    if i >= vlen {
                        d_q[q_off..q_off + hd].fill(0.0);
                        continue;
                    }
                    let key_end = if is_causal { i + 1 } else { vlen };
                    let lse_i = lse[lse_base + i] as f64;
                    let mut d_i = 0.0f64;
                    for d in 0..hd {
                        d_i += d_out[q_off + d] as f64 * out[q_off + d] as f64;
                    }
                    dq_row.fill(0.0);

                    for j in 0..key_end {
                        let k_off = base + j * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                        }
                        let p_ij = (dot * scale - lse_i).exp();
                        let mut dp_ij = 0.0f64;
                        let jhd = j * hd;
                        for d in 0..hd {
                            let dy = d_out[q_off + d] as f64;
                            dv_acc[jhd + d] += p_ij * dy;
                            dp_ij += dy * v[k_off + d] as f64;
                        }
                        let ds_scaled = p_ij * (dp_ij - d_i) * scale;
                        for d in 0..hd {
                            dq_row[d] += ds_scaled * k[k_off + d] as f64;
                            dk_acc[jhd + d] += ds_scaled * q[q_off + d] as f64;
                        }
                    }

                    for d in 0..hd {
                        d_q[q_off + d] = dq_row[d] as f32;
                    }
                }

                for idx in 0..(vlen * hd) {
                    d_k[base + idx] += dk_acc[idx] as f32;
                    d_v[base + idx] += dv_acc[idx] as f32;
                }
            }
        }
        Ok(())
    }

    fn attn_step_fwd(
        &self,
        q_step: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        b: usize,
        cache_cap: usize,
        h: usize,
        hd: usize,
        pos_offsets: &[usize],
        out_step: &mut [f32],
        lse_step: &mut [f32],
    ) -> Result<()> {
        if hd == 0 {
            return Err(AppError::InvalidInput(
                "attn_step_fwd: head_dim must be > 0".to_string(),
            ));
        }
        let step_len = checked_numel(&[b, h, hd])?;
        let cache_len = checked_numel(&[b, h, cache_cap, hd])?;
        let lse_len = checked_numel(&[b, h])?;
        check_len("attn_step_fwd.q_step", q_step.len(), step_len)?;
        check_len("attn_step_fwd.k_cache", k_cache.len(), cache_len)?;
        check_len("attn_step_fwd.v_cache", v_cache.len(), cache_len)?;
        check_len("attn_step_fwd.pos_offsets", pos_offsets.len(), b)?;
        check_len("attn_step_fwd.out_step", out_step.len(), step_len)?;
        check_len("attn_step_fwd.lse_step", lse_step.len(), lse_len)?;
        for (bi, &pos) in pos_offsets.iter().enumerate() {
            if pos >= cache_cap {
                return Err(AppError::InvalidInput(format!(
                    "attn_step_fwd: pos_offsets[{bi}]={pos} >= cache_cap={cache_cap}"
                )));
            }
        }

        let scale = 1.0 / (hd as f64).sqrt();
        let mut scores = vec![0.0f64; cache_cap];
        let mut probs = vec![0.0f64; cache_cap];

        for (bi, &pos) in pos_offsets.iter().enumerate() {
            let key_end = pos + 1;
            for hi in 0..h {
                let bh = bi * h + hi;
                let q_off = bh * hd;
                let c_base = bh * cache_cap * hd;
                let mut m = f64::NEG_INFINITY;
                for (j, score_slot) in scores.iter_mut().enumerate().take(key_end) {
                    let k_off = c_base + j * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += q_step[q_off + d] as f64 * k_cache[k_off + d] as f64;
                    }
                    let s = dot * scale;
                    *score_slot = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut denom = 0.0f64;
                for j in 0..key_end {
                    let e = (scores[j] - m).exp();
                    probs[j] = e;
                    denom += e;
                }
                lse_step[bh] = (m + denom.ln()) as f32;
                let inv_denom = 1.0 / denom;
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for j in 0..key_end {
                        acc += probs[j] * inv_denom * v_cache[c_base + j * hd + d] as f64;
                    }
                    out_step[q_off + d] = acc as f32;
                }
            }
        }
        Ok(())
    }

    fn attn_step_bwd(
        &self,
        d_out_step: &[f32],
        q_step: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        out_step: &[f32],
        lse_step: &[f32],
        b: usize,
        cache_cap: usize,
        h: usize,
        hd: usize,
        pos_offsets: &[usize],
        d_q_step: &mut [f32],
        d_k_cache: &mut [f32],
        d_v_cache: &mut [f32],
    ) -> Result<()> {
        if hd == 0 {
            return Err(AppError::InvalidInput(
                "attn_step_bwd: head_dim must be > 0".to_string(),
            ));
        }
        let step_len = checked_numel(&[b, h, hd])?;
        let cache_len = checked_numel(&[b, h, cache_cap, hd])?;
        let lse_len = checked_numel(&[b, h])?;
        check_len("attn_step_bwd.d_out_step", d_out_step.len(), step_len)?;
        check_len("attn_step_bwd.q_step", q_step.len(), step_len)?;
        check_len("attn_step_bwd.k_cache", k_cache.len(), cache_len)?;
        check_len("attn_step_bwd.v_cache", v_cache.len(), cache_len)?;
        check_len("attn_step_bwd.out_step", out_step.len(), step_len)?;
        check_len("attn_step_bwd.lse_step", lse_step.len(), lse_len)?;
        check_len("attn_step_bwd.pos_offsets", pos_offsets.len(), b)?;
        check_len("attn_step_bwd.d_q_step", d_q_step.len(), step_len)?;
        check_len("attn_step_bwd.d_k_cache", d_k_cache.len(), cache_len)?;
        check_len("attn_step_bwd.d_v_cache", d_v_cache.len(), cache_len)?;
        for (bi, &pos) in pos_offsets.iter().enumerate() {
            if pos >= cache_cap {
                return Err(AppError::InvalidInput(format!(
                    "attn_step_bwd: pos_offsets[{bi}]={pos} >= cache_cap={cache_cap}"
                )));
            }
        }

        let scale = 1.0 / (hd as f64).sqrt();
        let mut dq_row = vec![0.0f64; hd];

        for (bi, &pos) in pos_offsets.iter().enumerate() {
            let key_end = pos + 1;
            for hi in 0..h {
                let bh = bi * h + hi;
                let q_off = bh * hd;
                let c_base = bh * cache_cap * hd;
                let lse_i = lse_step[bh] as f64;
                let mut d_i = 0.0f64;
                for d in 0..hd {
                    d_i += d_out_step[q_off + d] as f64 * out_step[q_off + d] as f64;
                }
                dq_row.fill(0.0);

                for j in 0..key_end {
                    let k_off = c_base + j * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += q_step[q_off + d] as f64 * k_cache[k_off + d] as f64;
                    }
                    let p_ij = (dot * scale - lse_i).exp();
                    let mut dp_ij = 0.0f64;
                    for d in 0..hd {
                        let dy = d_out_step[q_off + d] as f64;
                        d_v_cache[k_off + d] += (p_ij * dy) as f32;
                        dp_ij += dy * v_cache[k_off + d] as f64;
                    }
                    let ds_scaled = p_ij * (dp_ij - d_i) * scale;
                    for d in 0..hd {
                        dq_row[d] += ds_scaled * k_cache[k_off + d] as f64;
                        d_k_cache[k_off + d] += (ds_scaled * q_step[q_off + d] as f64) as f32;
                    }
                }
                for d in 0..hd {
                    d_q_step[q_off + d] = dq_row[d] as f32;
                }
            }
        }
        Ok(())
    }

    fn cross_attn_fwd(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        out: &mut [f32],
        lse: &mut [f32],
    ) -> Result<()> {
        if hd == 0 {
            return Err(AppError::InvalidInput(
                "cross_attn_fwd: head_dim must be > 0".to_string(),
            ));
        }
        let q_len = checked_numel(&[b, h, t_q, hd])?;
        let kv_len = checked_numel(&[b, h, m_kv, hd])?;
        let lse_len = checked_numel(&[b, h, t_q])?;
        check_len("cross_attn_fwd.q", q.len(), q_len)?;
        check_len("cross_attn_fwd.k", k.len(), kv_len)?;
        check_len("cross_attn_fwd.v", v.len(), kv_len)?;
        check_len("cross_attn_fwd.out", out.len(), q_len)?;
        check_len("cross_attn_fwd.lse", lse.len(), lse_len)?;
        if b > 0 && h > 0 && t_q > 0 && m_kv == 0 {
            return Err(AppError::InvalidInput(
                "cross_attn_fwd: m_kv must be > 0 when q is non-empty".to_string(),
            ));
        }

        let scale = 1.0 / (hd as f64).sqrt();
        let mut scores = vec![0.0f64; m_kv];
        let mut probs = vec![0.0f64; m_kv];

        for bi in 0..b {
            for hi in 0..h {
                let bh = bi * h + hi;
                let q_base = bh * t_q * hd;
                let kv_base = bh * m_kv * hd;
                let lse_base = bh * t_q;
                for i in 0..t_q {
                    let q_off = q_base + i * hd;
                    let mut m = f64::NEG_INFINITY;
                    for (j, score_slot) in scores.iter_mut().enumerate().take(m_kv) {
                        let k_off = kv_base + j * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                        }
                        let s = dot * scale;
                        *score_slot = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut denom = 0.0f64;
                    for j in 0..m_kv {
                        let e = (scores[j] - m).exp();
                        probs[j] = e;
                        denom += e;
                    }
                    lse[lse_base + i] = (m + denom.ln()) as f32;
                    let inv_denom = 1.0 / denom;
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for j in 0..m_kv {
                            acc += probs[j] * inv_denom * v[kv_base + j * hd + d] as f64;
                        }
                        out[q_off + d] = acc as f32;
                    }
                }
            }
        }
        Ok(())
    }

    fn cross_attn_bwd(
        &self,
        d_out: &[f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &[f32],
        lse: &[f32],
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        d_q: &mut [f32],
        d_k: &mut [f32],
        d_v: &mut [f32],
    ) -> Result<()> {
        if hd == 0 {
            return Err(AppError::InvalidInput(
                "cross_attn_bwd: head_dim must be > 0".to_string(),
            ));
        }
        let q_len = checked_numel(&[b, h, t_q, hd])?;
        let kv_len = checked_numel(&[b, h, m_kv, hd])?;
        let lse_len = checked_numel(&[b, h, t_q])?;
        check_len("cross_attn_bwd.d_out", d_out.len(), q_len)?;
        check_len("cross_attn_bwd.q", q.len(), q_len)?;
        check_len("cross_attn_bwd.k", k.len(), kv_len)?;
        check_len("cross_attn_bwd.v", v.len(), kv_len)?;
        check_len("cross_attn_bwd.out", out.len(), q_len)?;
        check_len("cross_attn_bwd.lse", lse.len(), lse_len)?;
        check_len("cross_attn_bwd.d_q", d_q.len(), q_len)?;
        check_len("cross_attn_bwd.d_k", d_k.len(), kv_len)?;
        check_len("cross_attn_bwd.d_v", d_v.len(), kv_len)?;
        if b > 0 && h > 0 && t_q > 0 && m_kv == 0 {
            return Err(AppError::InvalidInput(
                "cross_attn_bwd: m_kv must be > 0 when q is non-empty".to_string(),
            ));
        }

        let scale = 1.0 / (hd as f64).sqrt();
        let mut dq_row = vec![0.0f64; hd];
        let mut dk_acc = vec![0.0f64; m_kv * hd];
        let mut dv_acc = vec![0.0f64; m_kv * hd];

        for bi in 0..b {
            for hi in 0..h {
                let bh = bi * h + hi;
                let q_base = bh * t_q * hd;
                let kv_base = bh * m_kv * hd;
                let lse_base = bh * t_q;
                dk_acc.fill(0.0);
                dv_acc.fill(0.0);

                for i in 0..t_q {
                    let q_off = q_base + i * hd;
                    let lse_i = lse[lse_base + i] as f64;
                    let mut d_i = 0.0f64;
                    for d in 0..hd {
                        d_i += d_out[q_off + d] as f64 * out[q_off + d] as f64;
                    }
                    dq_row.fill(0.0);

                    for j in 0..m_kv {
                        let k_off = kv_base + j * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                        }
                        let p_ij = (dot * scale - lse_i).exp();
                        let mut dp_ij = 0.0f64;
                        let jhd = j * hd;
                        for d in 0..hd {
                            let dy = d_out[q_off + d] as f64;
                            dv_acc[jhd + d] += p_ij * dy;
                            dp_ij += dy * v[k_off + d] as f64;
                        }
                        let ds_scaled = p_ij * (dp_ij - d_i) * scale;
                        for d in 0..hd {
                            dq_row[d] += ds_scaled * k[k_off + d] as f64;
                            dk_acc[jhd + d] += ds_scaled * q[q_off + d] as f64;
                        }
                    }

                    for d in 0..hd {
                        d_q[q_off + d] = dq_row[d] as f32;
                    }
                }

                for idx in 0..(m_kv * hd) {
                    d_k[kv_base + idx] += dk_acc[idx] as f32;
                    d_v[kv_base + idx] += dv_acc[idx] as f32;
                }
            }
        }
        Ok(())
    }
}
